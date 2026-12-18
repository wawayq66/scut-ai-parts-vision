"""Replay the optional live candidate on non-official validation captures."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cases import load_expected_counts
from src.catalog import load_catalog
from src.decision import decide_label
from src.evalcore.evaluator import Box
from src.imaging import imread_unicode
from src.stage3_bench import BenchFinal, load_profiles
from src.stage3_reviewed import ReviewedBench, WASHER_UPPER_CUT_MM
from tools.evaluate_h1_head_width_dev import paired_boxes, read_csv, verify_frozen_files
from tools.live import draw
from tools.live_stage3_bench import mark_uncovered
from tools.trace_stage3_flicker import EXPECTED, PROFILES


OUT = ROOT / "runs/stage3_unified_demo"


def cases():
    base = ROOT / "data/stage3/test/h1_head_width_validation"
    annotations = base / "annotations"
    labels = defaultdict(list)
    for row in read_csv(annotations / "ground_truth_objects.csv"):
        if int(row["ignore"]) == 0:
            name = row["image_id"]
            coords = (float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            labels[name].append(Box(name, int(row["class_id"]), *coords))
    for name, expected in load_expected_counts(annotations / "expected_counts.json").items():
        light = "normal" if name.endswith("_L1.png") else "weak"
        yield "step5_head_width_validation", light, 5, base / "images" / name, expected, Counter(b.class_id for b in labels[name]), labels[name]

    closeout = ROOT / "runs/stage3_step3_closeout"
    truth = json.loads((closeout / "summary.json").read_bytes())["rows"]
    expected5 = dict.fromkeys(range(1, 6), 1)
    for row in truth:
        expected = expected5 if row["scene"] in {"s1891", "s1892"} else {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
        light = "normal" if row["light"] == "L1" else "weak"
        yield "step3_closeout", light, 3, ROOT / row["source"], expected, Counter(dict(enumerate(row["physical_truth"]))), None

    for folder, light in (("h2_l1_selected", "normal"), ("h2_l2_paired", "weak")):
        base = ROOT / "data/stage3/test" / folder
        for row in read_csv(base / "capture_log.csv"):
            expected = {i: int(row[f"expected_{i}"]) for i in range(1, 6)}
            actual = Counter({0: int(row["noncat_count"]), **{i: int(row[f"actual_{i}"]) for i in range(1, 6)}})
            yield "step7_selected", light, 7, base / "images" / row["image_id"], expected, actual, None

    trace = ROOT / "runs/stage3_flicker_trace/20261211T155336613900Z"
    for light in ("normal", "weak"):
        for path in sorted((trace / light).glob("[0-9][0-9].png")):
            yield "step5_fixed_pose", light, 5, path, EXPECTED, Counter({0: 3, **EXPECTED}), None


def result_stats(result, actual, expected):
    counts = Counter(d.class_id for d in result.detections)
    review = result.review_required
    return {"counts": [counts[i] for i in range(6)], "exact_counts": counts == actual,
            "verdict": "FAIL" if review else decide_label(counts, expected, counts[0]), "review": review,
            "uncovered_foreground": getattr(result, "uncovered_foreground", [])}


def box_tuple(detection):
    return (detection.xmin, detection.ymin, detection.xmax, detection.ymax)


def comparison_image(out, frame, first, last, expected, profile, method):
    panels = []
    x0, y0, x1, y1 = profile.roi
    left, top = x0-18, y0-22
    right, bottom = x1+18, y1+18
    for label, result in (("YOLO + length", first), (f"After {method}", last)):
        rendered = draw(frame, result, expected, 1, label, 0, result.message, 0, f"Step {profile.step}", profile.roi)
        mark_uncovered(rendered, getattr(result, "uncovered_foreground", []))
        view = rendered[top:bottom, left:right]
        sidebar = rendered[:view.shape[0], frame.shape[1]:]
        panels.append(np.hstack((view, sidebar)))
    gap = np.full((panels[0].shape[0], 4, 3), 80, dtype=np.uint8)
    ok, png = cv2.imencode(".png", np.hstack((panels[0], gap, panels[1])))
    if not ok:
        raise OSError(out)
    out.write_bytes(png.tobytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    catalog = load_catalog()
    profiles = load_profiles(PROFILES)
    basic = BenchFinal(catalog, config, profiles)
    reviewed = ReviewedBench(catalog, config, profiles)
    rows = []
    examples = {}
    for group, light, step, path, expected, actual, truth in cases():
        image = imread_unicode(path)
        if image is None:
            raise OSError(path)
        first = basic.infer(image, path.name, expected, laser_mm=(step, False))
        last = reviewed.infer(image, path.name, expected, laser_mm=(step, True))
        assert [box_tuple(d) for d in first.detections] == [box_tuple(d) for d in last.detections], path
        prepared, p90, gain = reviewed.inspections[step].prepare(image)
        assert (gain > 1) == (light == "weak") and np.array_equal(prepared, last.prepared_frame), path
        checks = {key: [obj[key] for obj in last.measurements if key in obj]
                  for key in ("head_width_check", "washer_outer_diameter_check")}
        assert len(checks["head_width_check"]) == sum(det.class_id in (2, 3) for det in first.detections)
        assert len(checks["washer_outer_diameter_check"]) == sum(det.class_id == 5 for det in first.detections)
        before, after = result_stats(first, actual, expected), result_stats(last, actual, expected)
        verdict = decide_label(actual, expected, actual[0])
        before["correct_verdict"] = before["verdict"] == verdict
        after["correct_verdict"] = after["verdict"] == verdict
        labels = {j: truth[i].class_id for i, (j, _) in paired_boxes(truth, first.detections, path.name).items()} if truth else {}
        changes = []
        for i, (old, new, audit) in enumerate(zip(first.detections, last.detections, last.measurements)):
            if old.class_id == new.class_id:
                continue
            method = "washer OD" if "washer_outer_diameter_check" in audit else "head width"
            changes.append({"from": old.class_id, "to": new.class_id, "truth": labels.get(i),
                            "method": method, "dimensions_mm": audit["dimensions_mm"], "box": box_tuple(new)})
            if method not in examples and after["exact_counts"] and not before["exact_counts"] and light == "normal":
                name = "washer_od_comparison.png" if method == "washer OD" else "head_width_comparison.png"
                comparison_image(OUT / name, prepared, first, last, expected, profiles[step], method)
                examples[method] = {"source": str(path.relative_to(ROOT)), "image": name}
        rows.append({"group": group, "light": light, "image": str(path.relative_to(ROOT)), "step": step,
                     "actual": [actual[i] for i in range(6)], "actual_verdict": verdict,
                     "raw_p90": p90, "gain": gain, "before": before, "after": after, "changes": changes,
                     "checks": checks})

    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['group']}_{row['light']}"].append(row)
    summary = {}
    for key, records in groups.items():
        changes = [c for r in records for c in r["changes"]]
        summary[key] = {"frames": len(records),
                        "counts_exact": {s: sum(r[s]["exact_counts"] for r in records) for s in ("before", "after")},
                        "verdict_correct": {s: sum(r[s]["correct_verdict"] for r in records) for s in ("before", "after")},
                        "false_pass": {s: sum(r["actual_verdict"] == "FAIL" and r[s]["verdict"] == "PASS" for r in records)
                                       for s in ("before", "after")},
                        "review_frames": {s: sum(r[s]["review"] for r in records) for s in ("before", "after")},
                        "changes_by_method": dict(Counter(c["method"] for c in changes)),
                        "checks_attempted": {kind: sum(len(r["checks"][kind]) for r in records) for kind in records[0]["checks"]},
                        "labeled_objects_corrected": sum(c["truth"] == c["to"] for c in changes),
                        "labeled_objects_harmed": sum(c["truth"] == c["from"] for c in changes)}
        print(key, summary[key], flush=True)
    evidence = {"official_files_verified": verify_frozen_files(), "detector_sha256": reviewed.backend.checksum,
                "washer_upper_cut_mm": WASHER_UPPER_CUT_MM, "groups": summary, "examples": examples, "cases": rows}
    (OUT / "comparison.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
