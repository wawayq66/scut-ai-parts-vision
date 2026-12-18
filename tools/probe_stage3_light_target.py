"""Compare two enabled weak-light gains on archived development captures."""

from collections import Counter
from copy import copy
import csv
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.catalog import load_catalog
from src.imaging import imread_unicode
from src.stage3_bench import BenchFinal, load_profiles
from tools.evaluate_h1_head_width_dev import verify_frozen_files
from tools.trace_stage3_flicker import EXPECTED, PROFILES


ACCEPTANCE = ROOT / "runs/stage3_bench_acceptance"
TRACE = ROOT / "runs/stage3_flicker_trace/20261211T155336613900Z"
DEVELOPMENT = ROOT / "data/stage3/test"
ALL_STANDARD = dict.fromkeys(range(1, 6), 1)


def roi_stats(image, roi):
    x0, y0, x1, y1 = roi
    patch = image[y0:y1, x0:x1]
    return {"p90": float(np.percentile(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 90)),
            "clipped_percent": round(100 * float(np.any(patch == 255, axis=2).mean()), 3)}


def capture_rows(folder):
    with (folder / "capture_log.csv").open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def expected_truth(row):
    return [int(row["noncat_count"])] + [int(row[f"actual_{i}"]) for i in range(1, 6)]


def verify_normal_counts(bench, folder, step):
    checks = []
    for row in capture_rows(folder):
        frame = imread_unicode(folder / "images" / row["image_id"])
        result = bench.infer(frame, row["image_id"], ALL_STANDARD, laser_mm=(step, False))
        counts = Counter(d.class_id for d in result.detections)
        observed = [counts[c] for c in range(6)]
        truth = expected_truth(row)
        checks.append({"image_id": row["image_id"], "observed": observed, "actual": truth,
                       "counts_exact": observed == truth, "review": result.review_required})
    return checks


def measure_run(bench, image, name, step, target=None):
    original = bench.inspections[step]
    inspection = copy(original)
    if target is not None:
        inspection.target_p90 = target
    prepared, p90, gain = inspection.prepare(image)
    if gain <= 1:
        raise ValueError(f"Expected a weak source frame: {name}")

    def check_prepared(pixels):
        if not np.array_equal(pixels, prepared) or np.array_equal(pixels, image):
            raise AssertionError(f"Uncorrected input reached inspection: {name}")

    def predict(*args, **kwargs):
        check_prepared(kwargs["source"])
        return model_predict(*args, **kwargs)

    def measure(pixels, detection):
        check_prepared(pixels)
        return measure_screw(pixels, detection)

    model_predict = bench.model.predict
    measure_screw = inspection.check_screw
    with patch.dict(bench.inspections, {step: inspection}), patch.object(bench.model, "predict", side_effect=predict):
        with patch.object(inspection, "check_screw", side_effect=measure) as checked:
            result = bench.infer(image, name, ALL_STANDARD, laser_mm=(step, False))
    counts = Counter(d.class_id for d in result.detections)
    lengths = [m["dimensions_mm"] for m in result.measurements if "overall_length" in m["dimensions_mm"]]
    return {**roi_stats(prepared, original.roi), "raw_p90": p90, "gain": round(gain, 4),
            "counts": [counts[c] for c in range(6)], "length_checks": checked.call_count,
            "lengths": lengths, "review": result.review_required}


def main():
    cfg = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    bench = BenchFinal(load_catalog(), cfg, load_profiles(PROFILES))
    normal7 = DEVELOPMENT / "h2_l1_selected"
    weak7 = DEVELOPMENT / "h2_l2_paired"
    normal_paths = {5: sorted((TRACE / "normal").glob("[0-9][0-9].png")) + [
                    ACCEPTANCE / "normal_standard_five/20261211T151836583748Z_raw.png"],
                    7: sorted((normal7 / "images").glob("*.png"))}
    weak = {5: [(p, [3] + list(EXPECTED.values()), "fixed_six_parts")
                for p in sorted((TRACE / "weak").glob("[0-9][0-9].png"))] + [
                    (ACCEPTANCE / "weak_standard_five_retry/20261211T152032563948Z_raw.png",
                     [0, 1, 1, 1, 1, 1], "fixed_five_parts")],
            7: [(weak7 / "images" / row["image_id"], expected_truth(row), row["scene_id"])
                for row in capture_rows(weak7)]}
    evidence = {}
    for step, samples in weak.items():
        roi = bench.inspections[step].roi
        references = [roi_stats(imread_unicode(path), roi)["p90"] for path in normal_paths[step]]
        lo, hi = min(references), max(references)
        # The midpoint of the documented normal reference range lies away from
        # either endpoint even when converting the enhanced result to uint8.
        target = (lo + hi) / 2
        rows = []
        for path, truth, scene in samples:
            frame = imread_unicode(path)
            current = measure_run(bench, frame, path.name, step)
            candidate = measure_run(bench, frame, path.name, step, target)
            rows.append({"image": str(path.relative_to(ROOT)), "scene": scene, "truth_counts": truth,
                         "current": current, "normal_target": candidate})
        info = {"normal_reference_p90": [lo, hi], "normal_reference_frames": len(references),
                "normal_reference_images": [str(p.relative_to(ROOT)) for p in normal_paths[step]],
                "candidate_target_p90": target, "weak_frames": len(rows),
                "weak_scenes": len({row["scene"] for row in rows}), "details": rows}
        for key in ("current", "normal_target"):
            stats = [row[key] for row in rows]
            info[key] = {
                "raw_p90": [min(s["raw_p90"] for s in stats), max(s["raw_p90"] for s in stats)],
                "prepared_p90": [min(s["p90"] for s in stats), max(s["p90"] for s in stats)],
                "frames_inside_normal_range": sum(lo <= s["p90"] <= hi for s in stats),
                "median_clipped_percent": median(s["clipped_percent"] for s in stats),
                "count_exact_frames": sum(row[key]["counts"] == row["truth_counts"] for row in rows),
                "length_checks_on_prepared_pixels": sum(s["length_checks"] for s in stats),
            }
        evidence[step] = info
        print(step, {k: v for k, v in info.items() if k not in ("details", "normal_reference_images")}, flush=True)
    out = ROOT / "runs/stage3_bench_verification/normal_light_target_probe.json"
    step7_normal = verify_normal_counts(bench, normal7, 7)
    print("Step 7 normal five-class counts:", sum(row["counts_exact"] for row in step7_normal), "/", len(step7_normal))
    out.write_text(json.dumps({"verified_official_frozen_files": verify_frozen_files(), "steps": evidence,
                               "step7_normal_count_check": step7_normal}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
