"""Measure projected screw head width and overall length on the H0 bench.

This offline tool uses reviewed screw boxes and the H0 ArUco homography.
Its results are for caliper comparisons, with no pass/fail decision.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.imaging import imread_unicode
from src.metric_calibration import Plane
from src.part_measurement import measure_edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True, help="CSV with image_id, class_id, object_id and pixel box")
    parser.add_argument("--capture-manifest", type=Path, help="capture log identifying any non-catalogue screw variant")
    parser.add_argument("--single-only", action="store_true", help="measure only single-part captures")
    parser.add_argument("--calibration", type=Path, default=Path("calib/card_session_20261210/step_03_aruco_plane_reprint.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    sample = {"matrix": calibration["homography_px_to_mm"], "zone": calibration["fit_region_hull_px"]}
    plane = Plane(tuple(calibration["image_size"]), sample, sample, 0)
    if args.single_only and args.capture_manifest is None:
        parser.error("--single-only requires --capture-manifest")
    capture_rows = {}
    if args.capture_manifest:
        with args.capture_manifest.open(newline="", encoding="utf-8-sig") as stream:
            capture_rows = {row["image_id"]: row for row in csv.DictReader(stream)}

    data = []
    with args.objects.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["image_id"]
            capture = capture_rows.get(name, {})
            class_id = int(row["class_id"])
            variant = capture.get("noncat_parts", "") if class_id == 0 else ""
            known_extra_screw = class_id == 0 and capture.get("noncat_count") == "1" and bool(
                re.fullmatch(r"M\d+(?:\.\d+)?x\d+(?:\.\d+)?", variant, re.IGNORECASE)
            )
            if row.get("ignore") == "1" or (class_id not in (1, 2, 3) and not known_extra_screw):
                continue
            if args.single_only and capture.get("group") not in {"SINGLE", "NONCAT_SINGLE"}:
                continue
            image = imread_unicode(args.images / name)
            if image is None or tuple(image.shape[1::-1]) != plane.image_size:
                raise ValueError(f"Image does not match H0 calibration: {name}")
            box = tuple(float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
            result = measure_edges(image, box, plane)
            data.append(dict(image_id=name, object_id=row["object_id"], class_id=class_id, variant=variant,
                             status=result.status, note=result.note, dimensions=result.dimensions))

    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Projected measurements for {sum(row['status'] == 'ok' for row in data)}/{len(data)} screw boxes")


if __name__ == "__main__":
    main()
