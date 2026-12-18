#!/usr/bin/env python
"""Guided live capture.

The failure mode this tool exists to prevent: 80 scenes shot, then discovering
the naming does not match the plan, the exposure drifted, or a part slid out of
frame. So it does three things the camera vendor software does not:

1. names every frame from the shot list, never by hand;
2. shows the scene's required composition while you place the parts;
3. runs the segmentation check on the captured frame and shouts if the number
   of parts on the table does not match the plan.

Images are written as PNG (lossless). JPEG ringing around a 1 mm edge is the
same order as the tolerance we are trying to measure.

    python tools/capture.py --plan data/scene_plan.csv --scene s001 \
        --out data/raw/20261113

    python tools/capture.py --plan data/scene_plan.csv --scene s001 \
        --out data/raw/20261113 --auto      # take every planned view, no keys

Keys while previewing
---------------------
    SPACE   capture the current view
    Tab     cycle which planned view is armed
    c       recheck the latest file without recapturing
    q       quit
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

CLASSES = (1, 2, 3, 4, 5)
LOG_FIELDS = ["image_id", "scene_id", "split", "group", "view", "light", "captured_utc",
              "width", "height", "bg_level", "bg_std", "saturated_pct",
              "proposed_objects", "expected_objects", "qc", "note"]


class FakeSource:
    """Headless stand-in so the capture plumbing can be tested without a camera."""

    def __init__(self, n_parts: int = 8):
        self.n = n_parts

    def read(self):
        img = np.full((1024, 1280, 3), 232, np.uint8)
        if not self.n:
            return True, img
        cols = 5
        cell_w, cell_h = 200, 160
        for k in range(self.n):
            r, c = divmod(k, cols)
            cx = 140 + c * cell_w
            cy = 160 + r * cell_h
            cv2.rectangle(img, (cx - 55, cy - 28), (cx + 55, cy + 28), (90, 90, 90), -1)
        return True, img

    def release(self):
        pass

    @property
    def description(self):
        return {"kind": "fake"}


def load_plan(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["scene_id"]: row for row in csv.DictReader(fh)}


def expected_objects(row: dict) -> int:
    return sum(int(row[f"actual_{c}"]) for c in CLASSES) + int(row.get("noncat_count", 0) or 0)


def composition(row: dict) -> str:
    parts = " ".join(f"{c}:{row[f'actual_{c}']}" for c in CLASSES)
    extra = row.get("noncat_parts") or "-"
    return f"{parts}  非目录:{extra}"


def check_frame(frame: np.ndarray, px_per_mm: float, flat: bool = True) -> dict:
    """Background statistics plus a proposal count, as an immediate sanity check."""
    from propose import boxes, drop_border, segment, split_touching

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 90))
    mask_region = gray > 128
    stats = {
        "bg_level": round(bg, 1),
        "bg_std": round(float(gray[mask_region].std()) if mask_region.any() else 0.0, 2),
        "saturated_pct": round(float((gray >= 254).mean() * 100.0), 2),
    }
    mask, _ = split_touching(segment(gray, flat=flat))
    found = boxes(mask, 15.0 * px_per_mm**2, 1500.0 * px_per_mm**2)
    found = drop_border(found, gray.shape, 4.0 * px_per_mm)
    stats["proposed_objects"] = len(found)
    return stats


def judge(stats: dict, expected: int, flat: bool = True) -> list[str]:
    problems = []
    # With flat-field correction the absolute level no longer has to reach
    # 220-240: only enough signal to estimate the board has to be there.
    dark_gate = 120.0 if flat else 215.0
    if stats["bg_level"] < dark_gate:
        problems.append(f"背景偏暗 {stats['bg_level']}（平场校正下限 {dark_gate:.0f}，目标 220-240）")
    if stats["bg_level"] > 248:
        problems.append(f"背景接近削顶 {stats['bg_level']}（目标 220-240）")
    if stats["saturated_pct"] > 0.2:
        problems.append(f"{stats['saturated_pct']}% 像素饱和，高光会吃掉边缘")
    if stats["proposed_objects"] != expected:
        problems.append(f"台面检出 {stats['proposed_objects']} 个，计划 {expected} 个")
    return problems


def append_csv(path: Path, fields, row: dict):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def write_scenes_csv(log_path: Path, scenes_path: Path):
    """Collapse the per-image log into one row per scene."""
    if not log_path.exists():
        return
    with open(log_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    scenes: dict[str, dict] = {}
    for r in rows:
        s = scenes.setdefault(r["scene_id"], dict(
            scene_id=r["scene_id"], date=r["captured_utc"][:10], layout="",
            parts=r.get("note", ""), camera_height=200, tilt=0, light="", notes=""))
        s["light"] = (s["light"] + "+" + r["light"]).strip("+")
    scenes_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["scene_id", "date", "layout", "parts", "camera_height", "tilt", "light", "notes"]
    with open(scenes_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(scenes.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="data/scene_plan.csv")
    p.add_argument("--scene", required=True, help="scene_id from the plan, e.g. s001")
    p.add_argument("--out", required=True, help="session directory, e.g. data/raw/20261113")
    p.add_argument("--kind", default="auto", choices=["auto", "genicam", "cv"])
    p.add_argument("--index", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--px-per-mm", type=float, default=6.25)
    p.add_argument("--exposure-us", type=float, default=8000.0,
                   help="fixed exposure; freeze it once and keep it for the whole session")
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--laser-mm", type=float, help="save the actual laser reading to laser_mm.json")
    p.add_argument("--auto", action="store_true", help="capture every planned view without keys")
    p.add_argument("--fake", action="store_true", help="use a synthetic frame source (plumbing test)")
    p.add_argument("--scale", type=float, default=0.72)
    p.add_argument("--flat-field", action="store_true", default=True,
                   help="compensate a smooth lighting gradient before segmenting")
    p.add_argument("--no-flat-field", dest="flat_field", action="store_false")
    args = p.parse_args(argv)
    if args.laser_mm is not None and (not np.isfinite(args.laser_mm) or args.laser_mm <= 0):
        p.error("--laser-mm must be a positive finite number")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    plan = load_plan(Path(args.plan))
    if args.scene not in plan:
        raise SystemExit(f"scene {args.scene} not in {args.plan}")
    row = plan[args.scene]
    if row.get("rig_setting") and args.laser_mm is None:
        p.error(f"{args.scene} requires the actual laser reading for {row['rig_setting']}")
    expected = expected_objects(row)
    views = [v for v in (row.get("views") or "L1").split("+") if v]

    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    log_path = out / "capture_log.csv"
    heights_path = out / "laser_mm.json"
    heights = json.loads(heights_path.read_text(encoding="utf-8")) if heights_path.exists() else {}

    if args.fake:
        source = FakeSource(expected)
    else:
        from src.camera import open_camera

        source = open_camera(kind=args.kind, index=args.index,
                             exposure_us=args.exposure_us, gain_db=args.gain_db)
    print(f"source: {source.description}")

    print(f"\n场景 {args.scene}  [{row['split']}/{row['group']}]  {row['purpose']}")
    print(f"台面应有：{composition(row)}")
    print(f"计划计数：{ {c: row[f'expected_{c}'] for c in CLASSES} }   "
          f"非目录 {row.get('noncat_count')}   gold={row['gold_label']}")
    print(f"需要的视图：{views}\n")
    if row.get("rig_setting"):
        print(f"台架档位：{row['rig_setting']}  激光读数：{args.laser_mm:g} mm")
        print(f"摆放要求：{row['note']}")

    armed = 0
    written: list[dict] = []
    window = "capture"
    if not args.auto:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                print("[warn] dropped frame")
                continue
            h, w = frame.shape[:2]

            if args.auto:
                choose = True
            else:
                view = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                head = (f"{args.scene}  view {views[armed]}  {w}x{h}")
                comp = composition(row)
                tip = "SPACE capture   Tab switch view   q quit"
                for i, text in enumerate((head, comp, tip)):
                    y = 22 + i * 20
                    cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, view)
                key = cv2.waitKey(20) & 0xFF
                if key == ord("q"):
                    break
                if key == 9:
                    armed = (armed + 1) % len(views)
                    continue
                choose = key == 32
                if not choose:
                    continue

            light = views[armed]
            image_id = f"{args.scene}_v{armed + 1}_{light}.png"
            path = img_dir / image_id
            cv2.imencode(".png", frame)[1].tofile(path)
            if args.laser_mm is not None:
                heights[image_id] = args.laser_mm
                tmp_heights = heights_path.with_suffix(".tmp")
                tmp_heights.write_text(json.dumps(heights, indent=2), encoding="utf-8")
                tmp_heights.replace(heights_path)

            stats = check_frame(frame, args.px_per_mm, flat=args.flat_field)
            problems = judge(stats, expected, flat=args.flat_field)
            record = dict(
                image_id=image_id, scene_id=args.scene, split=row["split"], group=row["group"],
                view=armed + 1, light=light,
                captured_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                width=w, height=h, **stats,
                expected_objects=expected,
                qc="ok" if not problems else ";".join(problems),
                note=composition(row),
            )
            append_csv(log_path, LOG_FIELDS, record)
            written.append(record)

            status = "OK" if not problems else "PROBLEM"
            print(f"[{status}] {image_id}  bg={stats['bg_level']} "
                  f"sat={stats['saturated_pct']}%  objects={stats['proposed_objects']}/{expected}")
            for problem in problems:
                print(f"         - {problem}")

            if args.auto:
                armed += 1
                if armed >= len(views):
                    break
            else:
                armed = min(armed + 1, len(views) - 1)
                if armed == len(views) - 1 and written and views[-1] == written[-1]["light"]:
                    break
    finally:
        source.release()
        if not args.auto:
            cv2.destroyAllWindows()

    bad = [r for r in written if r["qc"] != "ok"]
    print(f"\n{len(written)} image(s) -> {img_dir}")
    print(f"log -> {log_path}")
    if bad:
        print(f"WARNING: {len(bad)} image(s) failed QC — fix before annotating")
        for r in bad:
            print(f"  {r['image_id']}: {r['qc']}")
    write_scenes_csv(log_path, out / "scenes.csv")
    print(f"scenes -> {out / 'scenes.csv'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
