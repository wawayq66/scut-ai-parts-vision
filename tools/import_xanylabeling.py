#!/usr/bin/env python
"""Import X-AnyLabeling YOLO-txt annotations into the evaluator's CSV schema.

The annotator's tool and the evaluator disagree about what an annotation is.
X-AnyLabeling writes one ``.txt`` per image with normalised ``class cx cy w h``
lines and a ``classes.txt`` of names; the evaluator wants absolute pixel boxes in
``ground_truth_objects.csv`` plus an ``ground_truth_images.csv`` that lists every
image -- empty scenes included -- with the counts derived from those boxes.

Doing that conversion by hand is where label errors come from, so it happens
once, here, and everything downstream reads the CSV.

    python tools/import_xanylabeling.py \
        --labels data/xany/labels \
        --images data/raw/20261118/images \
        --classes data/xany/classes.txt \
        --plan data/scene_plan.csv \
        --out data/annotations

``classes.txt`` maps label indices to names. Names are matched to the catalogue
case-insensitively, and a name of ``ignore`` marks the object as ignored rather
than as ``non_catalogue``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TARGET_IDS = (1, 2, 3, 4, 5)

# Names accepted for each class ID. X-AnyLabeling users type these by hand, so
# accept the obvious spellings rather than failing on a hyphen.
NAME_TO_ID = {
    "non_catalogue": 0, "noncatalogue": 0, "non-catalogue": 0, "noncat": 0,
    "long_screw": 1, "longscrew": 1, "long-screw": 1,
    "thick_screw": 2, "thickscrew": 2, "thick-screw": 2,
    "thin_screw": 3, "thinscrew": 3, "thin-screw": 3,
    "hex_nut": 4, "hexnut": 4, "hex-nut": 4, "nut": 4,
    "flat_washer": 5, "flatwasher": 5, "flat-washer": 5, "washer": 5,
}
IGNORE_NAMES = {"ignore", "ignored", "skip"}


def read_image(path: Path):
    """cv2.imread fails on non-ASCII paths on Windows; decode from bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def norm(name: str) -> str:
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


def load_classes(path: Path | None, labels_dir: Path) -> list[str]:
    if path and path.exists():
        names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        return [n for n in names if n]
    guess = labels_dir / "classes.txt"
    if guess.exists():
        return [ln.strip() for ln in guess.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raise SystemExit("classes.txt not found; pass --classes or place it beside the labels")


def index_images(images_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(p.stem, p)
    return index


def scene_of(stem: str) -> str:
    m = re.match(r"^(s\d+)", stem, re.IGNORECASE)
    return m.group(1).lower() if m else stem


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True, help="directory of YOLO .txt files")
    p.add_argument("--images", required=True, help="directory of images (searched recursively)")
    p.add_argument("--classes", default=None, help="classes.txt from the export")
    p.add_argument("--plan", default=None, help="scene_plan.csv, for split and expected counts")
    p.add_argument("--out", required=True, help="annotation directory to write the CSVs into")
    p.add_argument("--expected-counts", default=None,
                   help="scene-level expected_counts json; enables image_label derivation")
    p.add_argument("--status", default="ok", choices=["ok", "partial", "undetermined"])
    p.add_argument("--format", default="auto", choices=["auto", "yolo", "json"],
                   help="annotation format; auto detects .json in the label directory")
    p.add_argument("--reviewed", type=Path, help="one manually reviewed image filename per line; strict Stage 3 import")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    labels_dir = Path(args.labels)
    images_dir = Path(args.images)
    if not labels_dir.is_dir():
        raise SystemExit(f"no such label directory: {labels_dir}")

    json_mode = args.format == "json" or (
        args.format == "auto" and any(labels_dir.glob("*.json")))
    names = [] if json_mode else load_classes(Path(args.classes) if args.classes else None, labels_dir)
    idx_to_id: dict[int, int] = {}
    idx_ignore: set[int] = set()
    for i, name in enumerate(names):
        key = norm(name)
        if key in IGNORE_NAMES:
            idx_ignore.add(i)
        elif key in NAME_TO_ID:
            idx_to_id[i] = NAME_TO_ID[key]
        else:
            raise SystemExit(f"classes.txt entry {i} = {name!r} is not a catalogue class; "
                             f"expected one of {sorted(set(NAME_TO_ID))} or 'ignore'")
    print("class map: " + ", ".join(f"{i}:{names[i]}->{NAME_TO_ID[norm(names[i])]}"
                                    for i in range(len(names)) if i in idx_to_id))

    plan = {}
    if args.plan:
        with open(args.plan, newline="", encoding="utf-8") as fh:
            plan = {r["scene_id"]: r for r in csv.DictReader(fh)}

    expected = {}
    if args.expected_counts:
        for row in json.loads(Path(args.expected_counts).read_text(encoding="utf-8")):
            expected[row["image_id"]] = row["expected_counts"]

    images = index_images(images_dir)
    if not images:
        raise SystemExit(f"no images found under {images_dir}")

    # X-AnyLabeling saves one JSON per image next to the picture and only writes
    # YOLO .txt on an explicit export. Read whichever is present: the JSON holds
    # pixel coordinates already, so nothing has to be re-exported by hand.
    if args.reviewed and (not json_mode or not plan or args.status != "ok"):
        p.error("--reviewed requires JSON, a scene plan and status ok")
    reviewed = None
    if args.reviewed:
        reviewed = set(args.reviewed.read_text(encoding="utf-8-sig").splitlines())
        reviewed = {line.strip() for line in reviewed if line.strip()}
        missing = reviewed - {p.name for p in images.values()}
        if missing:
            raise SystemExit(f"reviewed filenames missing from image directory: {sorted(missing)}")
        images = {stem: path for stem, path in images.items() if path.name in reviewed}
        if not images:
            raise SystemExit("No manually reviewed images.")
    print(f"reading {'JSON' if json_mode else 'YOLO txt'} annotations from {labels_dir}")

    objects, image_rows, notes = [], [], []
    problems = []
    seen_labels = set()

    for stem in sorted(images):
        img_path = images[stem]
        label_path = labels_dir / (f"{stem}.json" if json_mode else f"{stem}.txt")
        seen_labels.add(stem)
        if reviewed is not None and not label_path.is_file():
            problems.append(f"{stem}: reviewed image has no annotation JSON")
            continue

        img = read_image(img_path)
        if img is None:
            problems.append(f"{stem}: image unreadable")
            continue
        height, width = img.shape[:2]

        counts = {c: 0 for c in (0,) + TARGET_IDS}
        variants, descriptions = [], {}

        if json_mode:
            boxes = []
            if label_path.exists():
                doc = json.loads(label_path.read_text(encoding="utf-8"))
                if reviewed is not None and (doc.get("imagePath") != img_path.name
                        or (doc.get("imageWidth"), doc.get("imageHeight")) != (width, height)
                        or not isinstance(doc.get("shapes"), list)):
                    problems.append(f"{stem}: JSON image name, dimensions or shapes do not match")
                    continue
                for shape in doc.get("shapes", []):
                    pts = shape.get("points") or []
                    if not pts or (reviewed is not None and (shape.get("shape_type") != "rectangle"
                            or len(pts) not in (2, 4) or shape.get("difficult"))):
                        problems.append(f"{stem}: invalid reviewed shape {shape.get('label')!r}")
                        continue
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    boxes.append((str(shape.get("label", "")).strip(),
                                  min(xs), min(ys), max(xs), max(ys)))
                    descriptions[len(boxes)] = str(shape.get("description") or "").strip()
            converted = []
            for n, (label, x0, y0, x1, y1) in enumerate(boxes, start=1):
                converted.append((n, label, x0, y0, x1, y1))
        else:
            lines = []
            if label_path.exists():
                lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            converted = []
            for n, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) < 5:
                    problems.append(f"{stem}: line {n} has {len(parts)} fields, expected 5")
                    continue
                try:
                    idx = int(float(parts[0]))
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                except ValueError:
                    problems.append(f"{stem}: line {n} is not numeric: {line!r}")
                    continue
                if idx in idx_ignore:
                    converted.append((n, None, 0, 0, 0, 0))
                    continue
                if idx not in idx_to_id:
                    problems.append(f"{stem}: line {n} uses class index {idx} not in classes.txt")
                    continue
                label = names[idx]
                converted.append((n, label,
                                  (cx - bw / 2.0) * width, (cy - bh / 2.0) * height,
                                  (cx + bw / 2.0) * width, (cy + bh / 2.0) * height))

        for n, label, x0, y0, x1, y1 in converted:
            if label is None:
                objects.append(dict(image_id=img_path.name, object_id=n, class_id=0,
                                    xmin=0, ymin=0, xmax=0, ymax=0, ignore=1))
                continue
            key = norm(label)
            if key in IGNORE_NAMES:
                if reviewed is not None:
                    problems.append(f"{stem}: excluded shape; retake required for planned known compositions")
                objects.append(dict(image_id=img_path.name, object_id=n, class_id=0,
                                    xmin=0, ymin=0, xmax=0, ymax=0, ignore=1))
                continue
            if key not in NAME_TO_ID:
                problems.append(f"{stem}: label {label!r} is not a catalogue class")
                continue
            cid = NAME_TO_ID[key]
            x0 = max(0.0, min(x0, width - 1))
            x1 = max(0.0, min(x1, width - 1))
            y0 = max(0.0, min(y0, height - 1))
            y1 = max(0.0, min(y1, height - 1))
            if x1 - x0 < 1 or y1 - y0 < 1:
                problems.append(f"{stem}: object {n} collapses to zero area after clamping")
                continue
            objects.append(dict(image_id=img_path.name, object_id=n, class_id=cid,
                                xmin=round(x0, 2), ymin=round(y0, 2),
                                xmax=round(x1, 2), ymax=round(y1, 2), ignore=0))
            counts[cid] += 1
            if cid == 0 and reviewed is not None:
                variant = descriptions.get(n, "")
                variants.append(variant)
                notes.append(dict(image_id=img_path.name, object_id=n,
                                  kind="non_catalogue_variant", value=variant, note=""))

        scene = scene_of(stem)
        planned = plan.get(scene, {})
        split = planned.get("split", "")
        if reviewed is not None:
            if split not in {"train", "val", "test"}:
                problems.append(f"{stem}: no matching scene in plan")
            else:
                wanted = {c: int(planned[f"actual_{c}"]) for c in TARGET_IDS}
                wanted[0] = int(planned["noncat_count"])
                if wanted != counts:
                    problems.append(f"{stem}: reviewed {counts}, physically planned {wanted}")
                planned_variants = [part for part in planned["noncat_parts"].split(";") if part]
                if Counter(variants) != Counter(planned_variants):
                    problems.append(f"{stem}: class 0 descriptions {variants}; expected {planned_variants}")
        exp = expected.get(img_path.name) or expected.get(scene)
        if exp is None and reviewed is not None and planned:
            exp = {str(c): int(planned[f"expected_{c}"]) for c in TARGET_IDS}
        label = ""
        if exp:
            ok = counts[0] == 0 and all(counts[c] == int(exp.get(str(c), 0)) for c in TARGET_IDS)
            label = "PASS" if ok else "FAIL"

        image_rows.append(dict(
            image_id=img_path.name, scene_id=scene, split=split,
            width=width, height=height, annotation_status=args.status,
            **{f"count_{c}": counts[c] for c in TARGET_IDS},
            non_catalogue_count=counts[0], image_label=label,
        ))

    stray = sorted({f.stem for f in labels_dir.glob("*.txt")} - seen_labels - {"classes"})
    for stem in stray:
        problems.append(f"{stem}.txt has no matching image")

    if reviewed is not None and problems:
        raise SystemExit("Review checks failed:\n" + "\n".join(problems))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ground_truth_objects.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax", "ignore"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(objects)
    with open(out / "ground_truth_images.csv", "w", newline="", encoding="utf-8") as fh:
        fields = (["image_id", "scene_id", "split", "width", "height", "annotation_status"]
                  + [f"count_{c}" for c in TARGET_IDS]
                  + ["non_catalogue_count", "image_label"])
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(image_rows)
    if reviewed is not None:
        with (out / "notes.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["image_id", "object_id", "kind", "value", "note"])
            w.writeheader()
            w.writerows(notes)

    per_class = defaultdict(int)
    for o in objects:
        if not int(o["ignore"]):
            per_class[o["class_id"]] += 1
    print(f"\n{len(image_rows)} image(s), {len(objects)} object(s) -> {out}")
    print("instances per class: " + ", ".join(f"{k}={per_class.get(k, 0)}" for k in (0,) + TARGET_IDS))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for m in problems[:25]:
            print("  " + m)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
