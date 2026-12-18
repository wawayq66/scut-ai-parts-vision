#!/usr/bin/env python
"""Render a printable ArUco marker for metric scale calibration.

The reference length in `tools/calibrate.py` is the outer edge of the marker's
black square -- not the paper edge, not the white quiet zone. So this script
renders the marker on an A4 page at a known DPI, then measures the black square
it just drew and reports how large that square will be if the page is printed at
100%. Print it, put calipers across the black square, and pass THAT number to
calibrate.py: paper and printer both scale by a fraction of a percent, and the
caliper reading is the only number that knows the truth.

    python tools/make_marker.py --id 23 --size-mm 100 --out calib/marker_100mm.png

Then:
    python tools/camera_check.py --kind genicam --frames 10 --save-sample \
        --out calib/marker_view.png
    python tools/calibrate.py --image calib/marker_view.png \
        --marker-size-mm <caliper reading> --out calib/H1_L1.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

A4_MM = (210.0, 297.0)


def render_marker(marker_id: int, size_mm: float, dpi: float, dictionary: str):
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    side_px = int(round(size_mm / 25.4 * dpi))
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_px, 1)
    return marker, side_px


def measure_drawn_square(marker: np.ndarray, dictionary: str) -> float | None:
    """Side of the black square actually drawn, in pixels.

    The detector needs a quiet zone wider than the one module the generator
    draws, so measure on a padded copy and shift the corners back.
    """
    pad = int(0.2 * max(marker.shape[:2]))
    padded = cv2.copyMakeBorder(marker, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=255)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
        cv2.aruco.DetectorParameters(),
    )
    corners, ids, _ = detector.detectMarkers(padded)
    if ids is None or not len(ids):
        return None
    quad = corners[0].reshape(4, 2).astype(np.float64) - pad
    return float(np.mean([
        np.linalg.norm(quad[0] - quad[1]),
        np.linalg.norm(quad[1] - quad[2]),
        np.linalg.norm(quad[2] - quad[3]),
        np.linalg.norm(quad[3] - quad[0]),
    ]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", type=int, default=23)
    p.add_argument("--size-mm", type=float, default=100.0,
                   help="target side of the black square on paper")
    p.add_argument("--dpi", type=float, default=300.0)
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--paper", default="a4", choices=["a4", "letter", "none"])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    marker, side_px = render_marker(args.id, args.size_mm, args.dpi, args.dictionary)
    drawn = measure_drawn_square(marker, args.dictionary)
    if drawn is None:
        raise SystemExit("the rendered marker could not be detected; try another id")

    if args.paper == "none":
        canvas = marker
    else:
        w_mm, h_mm = A4_MM if args.paper == "a4" else (215.9, 279.4)
        canvas = np.full((int(round(h_mm / 25.4 * args.dpi)),
                          int(round(w_mm / 25.4 * args.dpi))), 255, dtype=np.uint8)
        y = (canvas.shape[0] - marker.shape[0]) // 2
        x = (canvas.shape[1] - marker.shape[1]) // 2
        if y < 0 or x < 0:
            raise SystemExit("marker does not fit on the page; lower --size-mm")
        canvas[y:y + marker.shape[0], x:x + marker.shape[1]] = marker

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)

    square_mm = drawn / (args.dpi / 25.4)
    print(f"marker id {args.id}, {args.dictionary}")
    print(f"page   : {canvas.shape[1]} x {canvas.shape[0]} px @ {args.dpi:.0f} dpi")
    print(f"square : {drawn:.1f} px  ->  {square_mm:.2f} mm if printed at 100%")
    print(f"[ok] {out}")
    print()
    print("打印时务必选「实际大小 / 100%」，不要「适应页面」。")
    print(f"打印后用卡尺横跨黑色方块量一次，把读数（预期 ≈ {square_mm:.1f} mm）")
    print("传给 calibrate.py --marker-size-mm。纸和打印机都会有千分之几的缩放，")
    print("只有卡尺读数知道真值。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
