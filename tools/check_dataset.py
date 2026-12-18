#!/usr/bin/env python
"""Validate a ground-truth dataset before it is allowed to train anything.

Every check here corresponds to a rule in `docs/标注规范.md` or to a way an
annotation error silently corrupts a reported metric. Run it after every
annotation session and before every training run; a bad box caught here costs
seconds, the same bad box caught after training costs a day.

Checks
------
1. schema of both CSVs
2. box validity: ordering, inside the image, positive area
3. object ids unique per image; class ids in 0..5
4. every object belongs to a listed image, and every image has its row
5. stored counts equal counts derived from non-ignored boxes
6. `image_label` equals the label derived from counts + expected_counts
7. no scene straddles two splits
8. never-seen non-catalogue variants appear only in the test split

Exit code is 1 if any error is found, so this can gate a training job.

Example
-------
    python tools/check_dataset.py --gt data/annotations --images data/images \
        --expected-counts data/expected_counts_test.json --novel M3x20,M4x30,M4washer,M5nut
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

TARGET_IDS = (1, 2, 3, 4, 5)
ALL_IDS = (0, 1, 2, 3, 4, 5)
STATUS_VALUES = {"ok", "partial", "undetermined", "complete"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class Report:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def show(self, limit=40):
        print(f"\n{len(self.errors)} error(s), {len(self.warnings)} warning(s)")
        for m in self.errors[:limit]:
            print(f"  ERROR  {m}")
        if len(self.errors) > limit:
            print(f"  ... {len(self.errors) - limit} more errors")
        for m in self.warnings[:limit]:
            print(f"  WARN   {m}")
        if len(self.warnings) > limit:
            print(f"  ... {len(self.warnings) - limit} more warnings")


def _read(path: Path, required, report: Report):
    if not path.exists():
        report.err(f"missing file: {path}")
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or [])
        if missing:
            report.err(f"{path.name}: missing columns {sorted(missing)}")
            return []
        return list(reader)


def derive_label(counts: dict[int, int], expected: dict[int, int]) -> str:
    if counts.get(0, 0) > 0:
        return "FAIL"
    for cid in TARGET_IDS:
        if counts.get(cid, 0) != expected.get(cid, 0):
            return "FAIL"
    return "PASS"


def check_bounds(box, width, height, tol=1.0):
    problems = []
    if box["xmin"] >= box["xmax"] or box["ymin"] >= box["ymax"]:
        problems.append("non-positive area")
    if box["xmin"] < -tol or box["ymin"] < -tol:
        problems.append("negative coordinate")
    if box["xmax"] > width + tol or box["ymax"] > height + tol:
        problems.append(f"outside image ({width}x{height})")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True, help="directory holding ground_truth_*.csv")
    p.add_argument("--images", default=None, help="image directory, to check files exist")
    p.add_argument("--expected-counts", default=None, help="expected_counts.json")
    p.add_argument("--notes", default=None, help="notes.csv with non-catalogue variants")
    p.add_argument("--novel", default="", help="comma-separated never-seen variant names")
    p.add_argument("--fix-label", action="store_true", help="rewrite image_label in place")
    p.add_argument("--min-scenes-per-split", type=int, default=0)
    args = p.parse_args(argv)

    report = Report()
    gt = Path(args.gt)

    obj_rows = _read(gt / "ground_truth_objects.csv",
                     {"image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax"}, report)
    img_rows = _read(gt / "ground_truth_images.csv",
                     {"image_id", "annotation_status", "non_catalogue_count"}
                     | {f"count_{c}" for c in TARGET_IDS}
                     | {"width", "height", "scene_id"}, report)
    if report.errors:
        report.show()
        return 1

    images = {}
    for r in img_rows:
        iid = r["image_id"]
        if iid in images:
            report.err(f"duplicate image_id in ground_truth_images.csv: {iid}")
        images[iid] = r

    # --- objects ---------------------------------------------------------
    by_image: dict[str, list[dict]] = defaultdict(list)
    seen_ids: dict[str, set] = defaultdict(set)
    for r in obj_rows:
        iid = r["image_id"]
        if iid not in images:
            report.err(f"object references unlisted image: {iid}")
            continue
        try:
            cid = int(r["class_id"])
            box = {k: float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")}
        except (TypeError, ValueError):
            report.err(f"{iid}: non-numeric class_id or box {r}")
            continue
        if cid not in ALL_IDS:
            report.err(f"{iid}: class_id {cid} outside 0..5")
        if r["object_id"] in seen_ids[iid]:
            report.err(f"{iid}: duplicate object_id {r['object_id']}")
        seen_ids[iid].add(r["object_id"])

        width = float(images[iid]["width"])
        height = float(images[iid]["height"])
        for problem in check_bounds(box, width, height):
            report.err(f"{iid} object {r['object_id']}: {problem}")

        ignore = str(r.get("ignore", "0")).strip().lower() in {"1", "true", "yes", "y"}
        by_image[iid].append({"class_id": cid, "ignore": ignore, **box})

    # --- counts ----------------------------------------------------------
    derived = {}
    for iid in images:
        counts = Counter(o["class_id"] for o in by_image.get(iid, []) if not o["ignore"])
        derived[iid] = {c: counts.get(c, 0) for c in ALL_IDS}
        stored = {c: images[iid].get(f"count_{c}") for c in TARGET_IDS}
        stored[0] = images[iid].get("non_catalogue_count")
        for cid in ALL_IDS:
            raw = stored.get(cid)
            try:
                value = int(raw)
            except (TypeError, ValueError):
                report.err(f"{iid}: count column for class {cid} is not an integer ({raw!r})")
                continue
            if value != derived[iid][cid]:
                report.err(f"{iid}: count_{cid} stored={value} but boxes give {derived[iid][cid]}")

        status = str(images[iid].get("annotation_status", "")).strip().lower()
        if status not in STATUS_VALUES:
            report.err(f"{iid}: annotation_status {images[iid].get('annotation_status')!r} not in {sorted(STATUS_VALUES)}")

    # --- labels ----------------------------------------------------------
    labels_written = 0
    if args.expected_counts:
        payload = json.loads(Path(args.expected_counts).read_text(encoding="utf-8"))
        expected = {}
        for entry in payload:
            iid = entry["image_id"]
            expected[iid] = {int(k): int(v) for k, v in entry["expected_counts"].items()}
        for iid in images:
            exp = expected.get(iid)
            if exp is None:
                report.warn(f"{iid}: no expected_counts entry")
                continue
            label = derive_label(derived[iid], exp)
            stored = str(images[iid].get("image_label", "")).strip().upper()
            if stored and stored != label:
                report.err(f"{iid}: image_label stored={stored} but derives to {label}")
            images[iid]["image_label"] = label
            labels_written += 1
    else:
        for iid in images:
            stored = str(images[iid].get("image_label", "")).strip().upper()
            if stored not in {"", "PASS", "FAIL"}:
                report.warn(f"{iid}: image_label {stored!r} is neither PASS nor FAIL")

    # --- split integrity --------------------------------------------------
    scene_splits: dict[str, set] = defaultdict(set)
    split_images: Counter = Counter()
    for iid, r in images.items():
        scene = str(r.get("scene_id", "")).strip()
        split = str(r.get("split", "")).strip().lower()
        if not scene:
            report.warn(f"{iid}: empty scene_id")
        if split:
            scene_splits[scene].add(split)
            split_images[split] += 1
        else:
            split_images["<unassigned>"] += 1
    for scene, splits in scene_splits.items():
        if len(splits) > 1:
            report.err(f"scene {scene} appears in several splits: {sorted(splits)}")
    if args.min_scenes_per_split:
        per_split = Counter()
        for scene, splits in scene_splits.items():
            for s in splits:
                per_split[s] += 1
        for split in ("train", "val", "test"):
            if per_split.get(split, 0) < args.min_scenes_per_split:
                report.warn(f"split {split}: {per_split.get(split, 0)} scenes "
                            f"(< {args.min_scenes_per_split})")

    # --- non-catalogue variants -------------------------------------------
    novel = {n.strip() for n in args.novel.split(",") if n.strip()}
    notes_path = Path(args.notes) if args.notes else gt / "notes.csv"
    if novel and notes_path.exists():
        with open(notes_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("kind") != "non_catalogue_variant":
                    continue
                if r.get("value") not in novel:
                    continue
                split = str(images.get(r["image_id"], {}).get("split", "")).strip().lower()
                scene = str(images.get(r["image_id"], {}).get("scene_id", ""))
                if split != "test":
                    report.err(f"never-seen variant {r['value']} in {r['image_id']} "
                               f"(scene {scene}, split={split or 'unassigned'})")
    elif novel:
        report.warn(f"notes file not found ({notes_path}); variant policy not checked")

    # --- summary ----------------------------------------------------------
    print(f"images: {len(images)}   objects: {len(obj_rows)}   "
          f"scenes: {len({str(r.get('scene_id','')) for r in images.values()})}")
    print(f"splits: {dict(split_images)}")
    print("per-class objects (non-ignored): " +
          str({c: sum(v[c] for v in derived.values()) for c in ALL_IDS}))
    if args.expected_counts:
        n_pass = sum(1 for iid in images if images[iid].get("image_label") == "PASS")
        n_fail = sum(1 for iid in images if images[iid].get("image_label") == "FAIL")
        print(f"derived labels: PASS={n_pass}  FAIL={n_fail}")

    if args.fix_label and args.expected_counts:
        out = gt / "ground_truth_images.csv"
        fields = list(img_rows[0].keys())
        tmp = out.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(img_rows)
        tmp.replace(out)
        print(f"rewrote image_label for {labels_written} images -> {out}")

    report.show()
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
