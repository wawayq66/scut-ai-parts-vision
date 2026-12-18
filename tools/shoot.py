#!/usr/bin/env python
"""Minimal capture window for shooting a dataset by hand.

`tools/capture.py` drives the planned 80-scene shot list and runs segmentation
QC on every frame. This does neither: it just names files correctly and keeps
the scene counter straight, which is the part a person gets wrong at 3 a.m.
Annotation happens later in X-AnyLabeling, so nothing here inspects the image.

Naming is what matters. Every frame of one physical arrangement shares a scene
prefix, because the split is made per scene -- if the files cannot be grouped,
the test set cannot be kept clean.

    <scene>_v<view>_<light>.<ext>      e.g. s014_v2_L1.png

    python tools/shoot.py --out data/raw/20261118 --scene 1

Keys
----
    SPACE   capture (view number advances)
    n       next scene
    b       previous scene (does not delete anything)
    l       cycle lighting tag L1 -> L3 -> GLARE
    u       delete the last shot of this scene and step back
    q / ESC quit
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera import open_camera  # noqa: E402

WINDOW = "shoot"
LIGHTS = ["L1", "L3", "GLARE"]


def overlay(frame: np.ndarray, scene: int, view: int, light: str, total: int,
            last: str) -> np.ndarray:
    img = frame.copy()
    h = img.shape[0]
    lines = [
        f"scene s{scene:03d}   next view v{view}   light {light}   total {total}",
        "SPACE capture | n next scene | b back | l light | u undo | q quit",
    ]
    if last:
        lines.append(f"last: {last}")
    for i, text in enumerate(lines):
        y = 28 + i * 26
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, h - 6), (img.shape[1], h - 1), (0, 200, 255), -1)
    return img


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="session directory, e.g. data/raw/20261118")
    p.add_argument("--scene", type=int, default=1, help="starting scene number")
    p.add_argument("--kind", default="auto", choices=["auto", "genicam", "cv"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--exposure-us", type=float, default=24000.0)
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--ext", default="png", choices=["png", "jpg", "bmp"])
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    img_dir = Path(args.out) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.out) / "shots.csv"
    new_log = (not log_path.exists()) or log_path.stat().st_size == 0
    log = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["image_id", "scene_id", "view", "light", "captured_at"])

    source = open_camera(args.kind, index=args.index,
                         exposure_us=args.exposure_us, gain_db=args.gain_db)
    print(f"source: {source.description}")
    print(f"保存到 {img_dir}")

    scene, view, light_i, total, last = args.scene, 1, 0, 0, ""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    # On Windows a window created in the background does not take the
    # keyboard focus, so waitKey never sees a key. Move it to the front
    # once at startup; the user still has to click it if focus moved away.
    cv2.moveWindow(WINDOW, 60, 60)
    cv2.setWindowTitle(WINDOW, "shoot - scene s%03d - SPACE=capture  n=next  q=quit" % scene)
    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                print("[warn] dropped frame")
                continue
            cv2.imshow(WINDOW, overlay(frame, scene, view, LIGHTS[light_i], total, last))
            raw = cv2.waitKey(1)
            if raw < 0:
                continue
            key = raw & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                name = f"s{scene:03d}_v{view}_{LIGHTS[light_i]}.{args.ext}"
                path = img_dir / name
                if path.exists():
                    print(f"[skip] {name} 已存在，先改 scene 或 view")
                    continue
                cv2.imwrite(str(path), frame)
                writer.writerow([name, f"s{scene:03d}", view, LIGHTS[light_i],
                                 time.strftime("%Y-%m-%d %H:%M:%S")])
                log.flush()
                total += 1
                view += 1
                last = name
                print(f"[ok] {name}   (本次共 {total} 张)")
            elif key == ord("n"):
                scene += 1
                view = 1
                print(f"--- scene s{scene:03d}")
            elif key == ord("b"):
                scene = max(1, scene - 1)
                view = 1
                print(f"--- scene s{scene:03d}")
            elif key == ord("l"):
                light_i = (light_i + 1) % len(LIGHTS)
                print(f"light -> {LIGHTS[light_i]}   (s{scene:03d} 的 view 号继续累加)")
            elif key == ord("u"):
                if last:
                    target = img_dir / last
                    if target.exists():
                        target.unlink()
                        print(f"[undo] 删除 {last}")
                    total = max(0, total - 1)
                    view = max(1, view - 1)
                    last = ""
    finally:
        log.close()
        source.release()
        cv2.destroyAllWindows()

    print(f"\n本次共拍 {total} 张，记录在 {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
