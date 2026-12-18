"""Batch entry point for the independent multi-height development candidate."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import counts_rows, finalize, hardware_info
from src.cases import load_expected_counts
from src.catalog import load_catalog
from src.imaging import imread_unicode, list_images
from src.stage3_bench import BenchFinal, PROFILES_PATH, load_profiles
from src.writers import COUNTS_COLUMNS, IMAGES_COLUMNS, OBJECTS_COLUMNS, write_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--counts_file", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(3,5,7), required=True)
    parser.add_argument("--height-profiles", type=Path, default=PROFILES_PATH)
    parser.add_argument("--head-width", action="store_true")
    args = parser.parse_args(argv)
    if args.head_width and args.step != 5:
        parser.error("Head-width verification is still limited to step 5")
    images = list_images(args.input_dir)
    expected = load_expected_counts(args.counts_file)
    if not images or {path.name for path in images} != set(expected):
        parser.error("Image filenames must match the expected-count entries")
    profiles = load_profiles(args.height_profiles)
    profile = profiles[args.step]
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    candidate = BenchFinal(load_catalog(), config, profiles)
    model_id = "stage3_bench_head_width" if args.head_width else "stage3_bench"
    capability = candidate.backend.capability
    image_rows, object_rows, count_rows, measurements = [], [], [], []
    for path in images:
        frame = imread_unicode(path)
        if frame is None:
            raise OSError(f"Cannot decode {path}")
        desired = expected[path.name]
        result = candidate.infer(frame, path.name, desired, laser_mm=(args.step,args.head_width))
        row, objects = finalize(result, desired, capability, model_id, path.name)
        image_rows.append(row)
        object_rows.extend(objects)
        count_rows.extend(counts_rows(path.name, result.detections, desired))
        measurements.append({"image_id": path.name, "message": result.message,
                             "review_required": result.review_required,
                             "objects": result.measurements})
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "images.csv", IMAGES_COLUMNS, image_rows)
    write_csv(out / "objects.csv", OBJECTS_COLUMNS, object_rows)
    write_csv(out / "counts.csv", COUNTS_COLUMNS, count_rows)
    (out / "measurements.json").write_text(json.dumps(measurements,indent=2)+"\n",encoding="utf-8")
    description = candidate.backend.describe()
    (out / "run_config.json").write_text(json.dumps({
        "model_id": model_id, "base_detector": description, "capability": capability,
        "height_profile": {"step": profile.step, "height_setting": profile.name,
                           "roi_xyxy_px": profile.roi, "sha256": profile.calibration_sha256},
        "head_width_requested": args.head_width, "hardware": hardware_info(),
        "expected_counts": expected, "status_counts": Counter(r["status"] for r in image_rows),
    },indent=2)+"\n",encoding="utf-8")
    print(f"[ok] {len(images)} images -> {out}",flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
