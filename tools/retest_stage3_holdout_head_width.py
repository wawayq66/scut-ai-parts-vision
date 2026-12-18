"""Replay frozen Position 5 images with two previously implemented head-width rules."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import counts_rows, finalize, hardware_info
from src.backends.h1_head_width_dev import HEAD_WIDTH_BANDS_MM, MIN_NORMAL_LIGHT_P90
from src.backends.yolo import YoloBackend
from src.cases import load_expected_counts
from src.catalog import load_catalog
from src.decision import decide_label
from src.evalcore.evaluator import Box, evaluate
from src.imaging import imread_unicode, list_images
from src.stage3_bench import BenchFinal, load_profiles
from src.stage3_reviewed import ReviewedBench
from src.writers import COUNTS_COLUMNS, IMAGES_COLUMNS, OBJECTS_COLUMNS, write_csv
from tools.evaluate_h1_head_width_dev import paired_boxes, read_csv, verify_frozen_files


ARMS = ("final", "gated_head_width", "reviewed_head_width", "recorded_demo")
HOLDOUT = ROOT / "data/stage3/test/h1_holdout"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def track_objects(images, ground_truth, lights):
    rows = []
    for image, labels in ground_truth.items():
        boxes = [Box(image, int(row["class_id"]), *(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")))
                 for row in labels]
        arms = images[image]
        matches = paired_boxes(boxes, arms["final"].detections, image)
        demo_matches = paired_boxes(boxes, arms["recorded_demo"].detections, image)
        for idx, row in enumerate(labels):
            true_class = int(row["class_id"])
            if true_class not in HEAD_WIDTH_BANDS_MM:
                continue
            match = matches.get(idx)
            tracked = {"image_id": image, "light": lights[image], "object_id": row["object_id"],
                       "truth_class": true_class, "iou": match[1] if match else None}
            for arm, result in arms.items():
                arm_match = demo_matches.get(idx) if arm == "recorded_demo" else match
                det = result.detections[arm_match[0]] if arm_match else None
                tracked[f"{arm}_class"] = det.class_id if det else None
                if arm != "final":
                    check = result.measurements[arm_match[0]].get("head_width_check", {}) if arm_match else {}
                    tracked[f"{arm}_basis"] = check.get("note", "Not applied")
            rows.append(tracked)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    checked = verify_frozen_files()
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    bench = ReviewedBench(load_catalog(), config, load_profiles())
    demo_config = deepcopy(config)
    demo_config["inference"]["uncovered_min_area_mm2"] = 18.0
    demo = ReviewedBench(load_catalog(), demo_config,
                         load_profiles(ROOT / "calib/stage3_bench_field/height_profiles.json"))
    inspection = bench.inspections[5]
    assert inspection is bench.backend.h1
    capability = bench.backend.capability

    annotations = HOLDOUT / "annotations"
    expected = load_expected_counts(annotations / "expected_counts.json")
    sources = list_images(HOLDOUT / "images")
    if len(sources) != 48 or {path.name for path in sources} != set(expected):
        raise ValueError("Expected exactly the 48 frozen images and their order vectors")
    out = args.output_dir
    out.mkdir(parents=True)
    image_results = {}
    frame_info = []
    for path in sources:
        frame = imread_unicode(path)
        if frame is None:
            raise OSError(f"Cannot read {path}")
        prepared, p90, gain = inspection.prepare(frame)
        raw = YoloBackend.infer(bench.backend, prepared, path.name, expected[path.name])
        frozen = inspection.apply(prepared, raw, p90, gain)
        gated = BenchFinal.finish(bench, deepcopy(frozen), frame, prepared, p90, 5, True)
        reviewed = deepcopy(frozen)
        for index, detection in enumerate(reviewed.detections):
            if detection.class_id in HEAD_WIDTH_BANDS_MM:
                bench.check_head_width(reviewed, index, prepared, 5)
        complete = demo.infer(frame, path.name, expected[path.name], laser_mm=(5, True))
        image_results[path.name] = dict(zip(ARMS, (frozen, gated, reviewed, complete)))
        frame_info.append({"image_id": path.name, "raw_roi_p90": p90, "gain": gain,
                           "gated_rule_active": p90 >= MIN_NORMAL_LIGHT_P90})

    truth = {}
    for row in read_csv(annotations / "ground_truth_objects.csv"):
        if row["ignore"] == "0":
            truth.setdefault(row["image_id"], []).append(row)
    capture = {r["image_id"]: r for r in read_csv(HOLDOUT / "capture_log.csv")}
    lights = {image: row["light"] for image, row in capture.items()}
    verified_counts = {image: Counter(int(r["class_id"]) for r in rows)
                       for image, rows in truth.items()}
    tracker = track_objects(image_results, truth, lights)
    with (out / "short_screw_object_trace.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=tracker[0])
        writer.writeheader()
        writer.writerows(tracker)
    save_json(out / "frames.json", frame_info)

    summary = {"input_hashes_verified": checked, "analysis": {}}
    for arm in ARMS:
        dest = out / arm
        dest.mkdir()
        images, objects, counts, measured = [], [], [], []
        for image, variants in image_results.items():
            result = variants[arm]
            image_row, object_rows = finalize(result, expected[image], capability, arm, image)
            images.append(image_row)
            objects.extend(object_rows)
            counts.extend(counts_rows(image, result.detections, expected[image]))
            measured.append({"image_id": image, "review": result.review_required,
                             "objects": result.measurements,
                             "uncovered_foreground": getattr(result, "uncovered_foreground", [])})
        for name, cols, rows in (("images", IMAGES_COLUMNS, images), ("objects", OBJECTS_COLUMNS, objects),
                                 ("counts", COUNTS_COLUMNS, counts)):
            write_csv(dest / f"{name}.csv", cols, rows)
        save_json(dest / "measurements.json", measured)
        candidate = demo if arm == "recorded_demo" else bench
        geometry = candidate.inspections[5]
        save_json(dest / "run_config.json", {
            "model_id": arm, "capability": capability, "expected_counts": expected,
            "detector": candidate.backend.describe(), "hardware": hardware_info(),
            "uses_frozen_geometry": arm != "recorded_demo", "position": 5, "roi": geometry.roi,
            "calibration_sha256": geometry.calibration_sha, "washer_and_foreground_checks": arm == "recorded_demo",
            "uncovered_min_area_mm2": 18.0 if arm == "recorded_demo" else None,
            "head_width_rule": {"final": "off", "gated_head_width": "raw image, gated on ROI P90 >= 200",
                                "reviewed_head_width": "detector-prepared frame, local pixel margin",
                                "recorded_demo": "same reviewed rule with the recorded field profile and safeguards"}[arm],
        })
        evaluated = evaluate(dest, annotations, expected_counts=expected)
        save_json(dest / "evaluation.json", evaluated)
        scored = []
        for prediction in images:
            image = prediction["image_id"]
            actual = verified_counts.get(image, Counter())
            observed = Counter(det.class_id for det in image_results[image][arm].detections)
            scored.append({"image_id": image, "light": lights[image],
                           "truth_label": decide_label(actual, expected[image], actual[0]),
                           "predicted_label": prediction["predicted_label"],
                           "exact_five_class_counts": all(actual[i] == observed[i] for i in range(1, 6))})
        write_csv(dest / "per_image.csv", list(scored[0]), scored)
        per_condition = {}
        for light in ("L1", "L2", "all"):
            subset = [r for r in tracker if light in (r["light"], "all")]
            original_errors = [r for r in subset if r["truth_class"] == 3 and r["final_class"] == 2]
            scope = set(lights) if light == "all" else {i for i, label in lights.items() if label == light}
            scenes = {capture[i]["scene_id"] for i in scope}
            outcomes = [r for r in scored if r["image_id"] in scope]
            result = {
                "images": len(scope), "scenes": len(scenes), "baseline_m4_to_m5": len(original_errors),
                "baseline_m4_to_m5_corrected": sum(r[f"{arm}_class"] == 3 for r in original_errors),
                "new_short_screw_errors": sum(r["final_class"] == r["truth_class"] and
                                              r[f"{arm}_class"] != r["truth_class"] for r in subset),
                "m4_to_m5_remaining": sum(r["truth_class"] == 3 and r[f"{arm}_class"] == 2 for r in subset),
                "review_frames": sum(r["review"] and r["image_id"] in scope for r in measured),
                "exact_five_class_counts": sum(r["exact_five_class_counts"] for r in outcomes),
                "correct_image_decisions": sum(r["truth_label"] == r["predicted_label"] for r in outcomes),
                "false_passes": sum(r["truth_label"] == "FAIL" and r["predicted_label"] == "PASS" for r in outcomes),
            }
            per_condition[light] = result
        summary["analysis"][arm] = per_condition

    archived = ROOT / "runs/stage3_h1_holdout_official/final"
    summary["frozen_prediction_csv_exact_match"] = {
        name: (out / "final" / name).read_bytes() == (archived / name).read_bytes()
        for name in ("images.csv", "objects.csv", "counts.csv")}
    assert all(summary["frozen_prediction_csv_exact_match"].values()), summary
    assert summary["analysis"]["final"]["all"]["baseline_m4_to_m5"] == 24
    save_json(out / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
