#!/usr/bin/env python
"""Expand scene-level expected counts into the per-image file `predict.py` needs.

Counts are a property of the physical scene: every view and lighting variant of
`s017` is asked the same question. But the batch interface keys on the image
file name, so the frozen scene-level numbers have to be projected onto the
images that actually exist.

    python tools/make_counts.py --plan data/scene_plan.csv \
        --images data/raw/20261113/images --split test \
        --out data/expected_counts_test.json

The scene-level source of truth stays `data/expected_counts_*.json`; this file
is derived and can be regenerated at any time without touching annotations.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SCENE_RE = re.compile(r"^(s\d+)")
CLASSES = (1, 2, 3, 4, 5)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="data/scene_plan.csv")
    p.add_argument("--images", required=True, nargs="+", help="one or more image directories")
    p.add_argument("--split", default=None, help="only emit scenes in this split")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(args.plan, newline="", encoding="utf-8") as fh:
        plan = {row["scene_id"]: row for row in csv.DictReader(fh)}

    rows, unknown, skipped = [], [], 0
    for directory in args.images:
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            m = SCENE_RE.match(path.name)
            scene = m.group(1) if m else None
            row = plan.get(scene)
            if row is None:
                unknown.append(path.name)
                continue
            if args.split and row["split"] != args.split:
                skipped += 1
                continue
            rows.append({
                "image_id": path.name,
                "expected_counts": {str(c): int(row[f"expected_{c}"]) for c in CLASSES},
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{len(rows)} image(s) -> {out}")
    if skipped:
        print(f"skipped {skipped} image(s) outside split={args.split}")
    if unknown:
        print(f"WARNING: {len(unknown)} file(s) without a scene in the plan: {unknown[:5]}")
    if not rows:
        print("WARNING: no images matched; check the directory and the s{NNN}_ prefix")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
