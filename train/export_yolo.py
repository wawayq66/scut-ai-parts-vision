#!/usr/bin/env python
"""Convert the annotation CSVs into a YOLO detection dataset.

Ground truth lives in one CSV so that the evaluator, the annotation tool and
the trainer all read the same numbers. Ultralytics needs one `.txt` per image
plus an `images/` layout, so this is the single conversion point — build the
dataset from here, never by hand.

Ignored objects are dropped rather than trained on: they exist to suppress
false positives at evaluation time, not to teach the model a class.

    python train/export_yolo.py --gt data/annotations --images data/images \
        --out data/yolo

Produces
--------
    data/yolo/images/{train,val,test}/<image>
    data/yolo/labels/{train,val,test}/<stem>.txt
    data/yolo/data.yaml
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def index_images(directory: Path) -> dict[str, Path]:
    return {p.name: p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", default="data/annotations")
    p.add_argument("--images", default="data/images")
    p.add_argument("--out", default="data/yolo")
    p.add_argument("--catalog", default="configs/class_catalog.yaml")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    args = p.parse_args(argv)

    from src.catalog import load_catalog

    catalog = load_catalog(args.catalog)
    by_id = catalog["_classes_by_id"]
    names = [by_id[cid]["class_name"] for cid in sorted(by_id)]

    gt = Path(args.gt)
    img_dir = Path(args.images)
    out = Path(args.out)

    with open(gt / "ground_truth_images.csv", newline="", encoding="utf-8") as fh:
        img_rows = list(csv.DictReader(fh))
    with open(gt / "ground_truth_objects.csv", newline="", encoding="utf-8") as fh:
        obj_rows = list(csv.DictReader(fh))

    by_image: dict[str, list[dict]] = {}
    for r in obj_rows:
        if str(r.get("ignore", "0")).strip().lower() in {"1", "true", "yes", "y"}:
            continue
        by_image.setdefault(r["image_id"], []).append(r)

    available = index_images(img_dir)
    wanted = {s.strip().lower() for s in args.splits.split(",") if s.strip()}

    per_split = Counter()
    missing_images, missing_split, bad_rows = [], [], 0
    for split in sorted(wanted):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for row in img_rows:
        split = str(row.get("split", "")).strip().lower()
        if split not in wanted:
            missing_split.append(row["image_id"])
            continue
        iid = row["image_id"]
        src = available.get(iid)
        if src is None:
            missing_images.append(iid)
            continue

        width, height = float(row["width"]), float(row["height"])
        lines = []
        for obj in by_image.get(iid, []):
            x0, y0 = float(obj["xmin"]), float(obj["ymin"])
            x1, y1 = float(obj["xmax"]), float(obj["ymax"])
            x0, x1 = max(0.0, min(x0, x1)), min(width, max(x0, x1))
            y0, y1 = max(0.0, min(y0, y1)), min(height, max(y0, y1))
            w, h = x1 - x0, y1 - y0
            if w <= 1 or h <= 1:
                bad_rows += 1
                continue
            cx, cy = (x0 + x1) / 2.0 / width, (y0 + y1) / 2.0 / height
            lines.append(f"{int(obj['class_id'])} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")

        dst = out / "images" / split / iid
        if dst.exists():
            dst.unlink()
        if args.link:
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)

        label_path = out / "labels" / split / (Path(iid).stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        per_split[split] += 1

    yaml_path = out / "data.yaml"
    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print(f"images: {dict(per_split)}")
    print(f"classes: {names}")
    print(f"data.yaml -> {yaml_path}")
    if missing_images:
        print(f"WARNING: {len(missing_images)} listed images not found under {img_dir}: "
              f"{missing_images[:5]}")
    if missing_split:
        print(f"NOTE: {len(missing_split)} images had no split and were skipped")
    if bad_rows:
        print(f"WARNING: {bad_rows} degenerate boxes dropped")
    if not per_split.get("val"):
        print("WARNING: no validation images — set a val split before training")
    return 0 if per_split.get("train") and not missing_images else 1


if __name__ == "__main__":
    sys.exit(main())
