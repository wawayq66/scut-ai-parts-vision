#!/usr/bin/env python
"""End-to-end smoke test for the prediction CLI, decision rule and evaluator.

Run from the repository root:  python tests/smoke_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evalcore.evaluator import Box, evaluate, iou, match_image  # noqa: E402


def write_image(path: Path, width=320, height=240):
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(path.suffix, image)
    assert ok
    buf.tofile(str(path))


def test_matching():
    a = Box("i", 1, 10, 10, 50, 50, score=0.9)
    b = Box("i", 1, 12, 12, 52, 52, score=0.4)
    assert iou(a, a) == 1.0
    assert 0.7 < iou(a, b) < 1.0

    gt = Box("i", 1, 10, 10, 50, 50, object_id=1)
    preds = [Box("i", 1, 11, 11, 51, 51, score=0.9), Box("i", 1, 200, 200, 240, 240, score=0.8)]
    matches, fps, fns, discarded = match_image(preds, [gt])
    assert len(matches) == 1 and len(fps) == 1 and len(fns) == 0 and not discarded

    # wrong class -> not matched
    matches, fps, fns, _ = match_image([Box("i", 2, 10, 10, 50, 50, 0.9)], [gt])
    assert len(matches) == 0 and len(fps) == 1 and len(fns) == 1

    # prediction on an ignored region is discarded, neither TP nor FP
    ignored = Box("i", 0, 10, 10, 50, 50, object_id=2, ignore=True)
    matches, fps, fns, discarded = match_image([Box("i", 0, 10, 10, 50, 50, 0.9)], [ignored])
    assert not matches and not fps and not fns and len(discarded) == 1
    print("[ok] matching rules")


def test_end_to_end(tmp: Path):
    images = tmp / "images"
    images.mkdir()
    for name in ("s001_v1_L1.png", "s002_v1_L1.png", "s003_v1_L1.png"):
        write_image(images / name)

    # s001: empty scene, expected 0      -> GT PASS, stub PASS  (TN)
    # s002: one screw, expected 1        -> GT PASS, stub FAIL  (FP; missed detection)
    # s003: empty scene, expected 1      -> GT FAIL, stub FAIL  (TP)
    counts = [
        {"image_id": "s001_v1_L1.png", "expected_counts": {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0}},
        {"image_id": "s002_v1_L1.png", "expected_counts": {"1": 1, "2": 0, "3": 0, "4": 0, "5": 0}},
        {"image_id": "s003_v1_L1.png", "expected_counts": {"1": 1, "2": 0, "3": 0, "4": 0, "5": 0}},
    ]
    counts_path = tmp / "expected_counts.json"
    counts_path.write_text(json.dumps(counts), encoding="utf-8")

    out = tmp / "runs" / "stub"
    subprocess.run(
        [sys.executable, str(ROOT / "predict.py"),
         "--input_dir", str(images), "--model", "stub",
         "--output_dir", str(out), "--counts_file", str(counts_path)],
        check=True, cwd=ROOT,
    )

    import csv

    with open(out / "images.csv", encoding="utf-8") as fh:
        rows = {r["image_id"]: r for r in csv.DictReader(fh)}
    assert rows["s001_v1_L1.png"]["predicted_label"] == "PASS"
    assert rows["s002_v1_L1.png"]["predicted_label"] == "FAIL"
    assert rows["s003_v1_L1.png"]["predicted_label"] == "FAIL"
    assert rows["s002_v1_L1.png"]["prediction_score"] == ""
    assert rows["s002_v1_L1.png"]["score_type"] == "null"
    assert rows["s002_v1_L1.png"]["non_catalogue_count"] == "0"

    with open(out / "counts.csv", encoding="utf-8") as fh:
        count_rows = list(csv.DictReader(fh))
    assert len(count_rows) == 18  # 3 images x 6 classes (0-5)
    assert any(r["class_id"] == "0" and r["expected_count"] == "0" for r in count_rows)

    # ground truth: empty scenes, consistent with the stub predictions
    gt = tmp / "gt"
    gt.mkdir()
    with open(gt / "ground_truth_images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "scene_id", "split", "width", "height", "annotation_status",
                    "count_1", "count_2", "count_3", "count_4", "count_5",
                    "non_catalogue_count", "image_label"])
        w.writerow(["s001_v1_L1.png", "s001", "test", 320, 240, "ok", 0, 0, 0, 0, 0, 0, "PASS"])
        w.writerow(["s002_v1_L1.png", "s002", "test", 320, 240, "ok", 1, 0, 0, 0, 0, 0, "PASS"])
        w.writerow(["s003_v1_L1.png", "s003", "test", 320, 240, "ok", 0, 0, 0, 0, 0, 0, "FAIL"])
    with open(gt / "ground_truth_objects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax", "ignore"])
        w.writerow(["s002_v1_L1.png", 1, 1, 10, 10, 80, 40, 0])

    result = evaluate(out, gt, expected_counts={
        "s001_v1_L1.png": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
        "s002_v1_L1.png": {1: 1, 2: 0, 3: 0, 4: 0, 5: 0},
        "s003_v1_L1.png": {1: 1, 2: 0, 3: 0, 4: 0, 5: 0},
    })
    assert result["summary"]["n_evaluable_images"] == 3
    assert result["image_level"]["tp"] == 1
    assert result["image_level"]["fp"] == 1
    assert result["image_level"]["tn"] == 1
    assert result["detection"]["1"]["fn"] == 1  # stub misses the screw
    assert result["image_level"]["stored_label_mismatches"] == []
    assert result["summary"]["count_stored_vs_derived_mismatches"] == []
    print("[ok] end-to-end predict + evaluate")


def main():
    test_matching()
    with tempfile.TemporaryDirectory() as td:
        test_end_to_end(Path(td))
    print("all smoke tests passed")


if __name__ == "__main__":
    main()
