#!/usr/bin/env python
"""Split one capture session's scene into two by moving a tail to a new scene id.

Forgetting to press `n` between two arrangements is the easiest mistake to make
at the rig. The images themselves are fine; only their scene prefix is wrong.
Renaming them is safe as long as it happens before annotation, because nothing
downstream has read the names yet.

    # everything from s001 v33 onward actually belongs to a new scene
    python tools/renumber_scene.py --session data/raw/20261118 \
        --from-scene s001 --from-view 33 --to-scene s002

Views of the moved tail are renumbered consecutively from v1 so the file names
stay canonical.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NAME_RE = re.compile(r"^(s\d+)_v(\d+)_(.+)$")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, help="session directory holding images/ and shots.csv")
    p.add_argument("--from-scene", required=True, help="scene the tail currently sits in, e.g. s001")
    p.add_argument("--from-view", type=int, required=True, help="first view to move, e.g. 33")
    p.add_argument("--to-scene", required=True, help="new scene id that does not exist yet, e.g. s002")
    p.add_argument("--dry-run", action="store_true", help="print the plan without renaming")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    session = Path(args.session)
    img_dir = session / "images"
    if not img_dir.is_dir():
        raise SystemExit(f"no images directory: {img_dir}")

    src = args.from_scene.lower()
    if Path(args.to_scene).stem.lower() == src:
        raise SystemExit("--to-scene must differ from --from-scene")
    if any(n.name.lower().startswith(args.to_scene.lower() + "_") for n in img_dir.iterdir()):
        raise SystemExit(f"{args.to_scene} already has images; pick an unused scene id")

    moving = []
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        m = NAME_RE.match(f.stem)
        if not m:
            continue
        scene, view, light = m.group(1).lower(), int(m.group(2)), m.group(3)
        if scene == src and view >= args.from_view:
            moving.append((view, light, f))

    if not moving:
        raise SystemExit(f"nothing matched {src} with view >= {args.from_view}")

    moving.sort(key=lambda t: (t[0], t[1]))
    mapping = {}
    for i, (view, light, f) in enumerate(moving, start=1):
        new_name = f"{args.to_scene}_v{i}_{light}{f.suffix}"
        mapping[f.name] = new_name
        print(f"{f.name:24s} -> {new_name}")
        if not args.dry_run:
            f.rename(img_dir / new_name)

    log_path = session / "shots.csv"
    if log_path.exists() and not args.dry_run:
        with open(log_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
            fields = list(rows[0].keys()) if rows else []
        for r in rows:
            if r["image_id"] in mapping:
                r["image_id"] = mapping[r["image_id"]]
                r["scene_id"] = args.to_scene
                r["view"] = re.match(r"^s\d+_v(\d+)_", r["image_id"]).group(1)
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nshots.csv 已同步（{len(mapping)} 行）")

    print(f"\n{'[dry-run] ' if args.dry_run else ''}移动 {len(mapping)} 张 -> {args.to_scene}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
