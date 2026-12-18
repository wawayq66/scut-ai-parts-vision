"""Compare both H1 variants on the normal-light short-screw development batch."""

from __future__ import annotations

import csv
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backends.final import FinalBackend
from src.backends.h1_head_width_dev import H1HeadWidthDevBackend
from src.catalog import load_catalog
from src.evalcore.evaluator import Box, iou


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_frozen_files():
    holdout = ROOT / "data/stage3/test/h1_holdout"
    freeze = json.loads((holdout / "freeze_manifest.json").read_text(encoding="utf-8"))
    reviewed = json.loads((holdout / "annotations/review_audit.json").read_text(encoding="utf-8"))
    annotations = ROOT / "data/xany/stage3_h1_holdout/images"
    checks = {ROOT / file: digest for file, digest in freeze["sha256"].items()}
    for name, row in reviewed["files"].items():
        checks[holdout / "images" / name] = row["image_sha256"]
        checks[(annotations / name).with_suffix(".json")] = row["annotation_sha256"]
    for path, expected in checks.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input differs from its verified hash: {path}")
    return len(checks)


def paired_boxes(expected_boxes, detections, name):
    predicted = [Box(name, d.class_id, d.xmin, d.ymin, d.xmax, d.ymax) for d in detections]
    if not predicted:
        return {}
    overlap = np.asarray([[iou(box, det) for det in predicted] for box in expected_boxes])
    # Pair by location before evaluating either label. A label change cannot
    # alter which physical specimen is scored.
    costs = np.where(overlap >= 0.50, 1 + overlap * 0.001, 0)
    ii, jj = linear_sum_assignment(-costs)
    return {i: (j, round(float(overlap[i, j]), 3)) for i, j in zip(ii, jj)
            if overlap[i, j] >= 0.50}


def main():
    base = ROOT / "data/stage3/dev/h1_short_screw"
    out = ROOT / "runs/stage3_h1_head_width_dev"
    frozen_count = verify_frozen_files()
    audited_crops = json.loads((base / "qc/contour_measurements.json").read_text(encoding="utf-8"))
    crop_by_image = {r["image_id"]: r for r in audited_crops}
    labels = {}
    for row in read_csv(base / "qc/screw_measurements.csv"):
        name = row["image_id"]
        cid = {"M4x10": 3, "M5x10": 2}[row["label"]]
        coords = crop_by_image[name]["objects"][int(row["contour_index"])]["box"]
        labels.setdefault(name, []).append(Box(name, cid, *coords))
    if len(labels) != 24 or Counter(box.class_id for boxes in labels.values() for box in boxes) != {2: 18, 3: 18}:
        raise ValueError("The verified development batch must contain 24 images and 18 screws per class")

    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_text(encoding="utf-8"))
    backend = H1HeadWidthDevBackend(load_catalog(), config)
    img_rows, object_rows, measurement_rows = [], [], []
    for name, truth in sorted(labels.items()):
        path = base / "images" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != crop_by_image[name]["sha256"]:
            raise ValueError(f"Development image changed after crop review: {name}")
        frame = cv2.imread(str(path))
        if frame is None:
            raise OSError(f"Cannot decode {path}")
        before = FinalBackend.infer(backend, frame, name, {})
        after = backend.apply_head_width(frame, deepcopy(before))
        before_boxes, after_boxes = before.detections, after.detections
        assert len(before_boxes) == len(after_boxes)
        mapping = paired_boxes(truth, before_boxes, name)
        ids = [box.class_id for box in truth]
        before_ids, after_ids = ([d.class_id for d in boxes] for boxes in (before_boxes, after_boxes))
        img_rows.append(dict(image_id=name, scene=crop_by_image[name]["scene"],
                             group=crop_by_image[name]["group"], actual=ids, before=before_ids, after=after_ids,
                             total_exact=len(ids) == len(after_ids), before_exact=Counter(ids) == Counter(before_ids),
                             after_exact=Counter(ids) == Counter(after_ids), review=after.review_required))
        for index, target in enumerate(truth):
            matched = mapping.get(index)
            j, overlap = matched if matched is not None else (None, None)
            first = before_ids[j] if j is not None else None
            last = after_ids[j] if j is not None else None
            audit = after.measurements[j] if j is not None else {}
            head = audit.get("head_width_check", {})
            object_rows.append(dict(image_id=name, group=crop_by_image[name]["group"],
                                    true_class=target.class_id, before=first, after=last, iou=overlap,
                                    review=bool(audit.get("review")), head_width_mm=head.get("median_mm"),
                                    spread_mm=head.get("spread_mm"), samples_mm=head.get("samples_mm"),
                                    note=head.get("note", "")))
        for j in range(len(after_boxes)):
            if j not in {match[0] for match in mapping.values()}:
                object_rows.append(dict(image_id=name, group=crop_by_image[name]["group"], true_class=None,
                                        before=before_ids[j], after=after_ids[j], iou=None,
                                        review=after.measurements[j]["review"], head_width_mm=None,
                                        spread_mm=None, samples_mm=None, note="Unmatched prediction"))
        measurement_rows.append(dict(image_id=name, objects=after.measurements))

    by_class = {}
    for cid in (2, 3):
        rows = [r for r in object_rows if r["true_class"] == cid]
        by_class[cid] = dict(observations=len(rows), before_correct=sum(r["before"] == cid for r in rows),
                             after_correct=sum(r["after"] == cid for r in rows),
                             corrected=sum(r["before"] != cid and r["after"] == cid for r in rows),
                             harmed=sum(r["before"] == cid and r["after"] != cid for r in rows),
                             reviews=sum(r["review"] for r in rows))
    summary = dict(samples=len(img_rows), scenes=len({r["scene"] for r in img_rows}),
                   object_results=by_class, before_exact=sum(r["before_exact"] for r in img_rows),
                   after_exact=sum(r["after_exact"] for r in img_rows),
                   after_exact_without_review=sum(r["after_exact"] and not r["review"] for r in img_rows),
                   review_images=sum(r["review"] for r in img_rows),
                   unmatched_predictions=sum(r["true_class"] is None for r in object_rows),
                   frozen_files_verified=verify_frozen_files(), version=backend.describe(),
                   scope="Normal-light development comparison. The data were used to examine head-width separation.")
    assert frozen_count == summary["frozen_files_verified"]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_image.csv", img_rows)
    write_csv(out / "per_screw.csv", object_rows)
    (out / "measurements.json").write_text(json.dumps(measurement_rows, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "version"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
