#!/usr/bin/env python
"""ArUco-based metric scale calibration.

Place a printed ArUco marker flat on the inspection surface (same plane as the
parts), then:

    python tools/calibrate.py --image calib/H1_L1.jpg --marker-size-mm 80 \
        --out calib/H1_L1.json

Outputs mm-per-pixel along both image axes (from the marker square) and a
homography that maps image pixels to millimetres on the inspection plane.
Re-run after ANY change of camera height, distance or tilt.

A known multi-marker board fits the plane on selected markers and checks the
remaining markers independently. Use the measured horizontal and vertical
print references when working from a physical print.

    python tools/calibrate.py --image calib/h0_board.png --step 3 \
        --board-layout calib/aruco_board_h0.json --printed-spans-mm 140 100 \
        --out calib/h0_aruco_plane.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path: str | Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def fit_board(corners, ids, layout, printed_spans=None):
    nominal = np.asarray(layout["span_reference_mm"], dtype=float)
    measured = nominal if printed_spans is None else np.asarray(printed_spans, dtype=float)
    if (layout.get("version") != 1 or nominal.shape != (2,) or measured.shape != (2,) or
            not np.isfinite([nominal, measured]).all() or np.any(nominal <= 0) or np.any(measured <= 0)):
        raise ValueError("Invalid board version or print reference lengths")
    scale = measured / nominal
    targets = {m["id"]: np.asarray(m["corners_mm"], dtype=float) * scale for m in layout["markers"]}
    fit_ids, check_ids = layout["fit_ids"], layout["check_ids"]
    if (len(fit_ids) < 4 or not check_ids or len(set(fit_ids + check_ids)) != len(fit_ids + check_ids) or
            any(i not in targets or not cv2.isContourConvex(targets[i].astype(np.float32))
                for i in fit_ids + check_ids)):
        raise ValueError("Invalid fit and check marker definitions")
    detected = {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}
    missing_fit = [i for i in fit_ids if i not in detected]
    if missing_fit:
        raise ValueError(f"Missing fit markers {missing_fit}; flatten and recenter the board")
    observed = np.concatenate([detected[i] for i in fit_ids])
    world = np.concatenate([targets[i] for i in fit_ids])
    matrix, _ = cv2.findHomography(observed, world, 0)
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError("Could not fit an image-to-plane homography")
    projected = cv2.perspectiveTransform(observed[:, None], matrix)[:, 0]
    errors = np.linalg.norm(projected - world, axis=1)
    checks = []
    for marker_id in check_ids:
        if marker_id not in detected:
            continue
        ideal = targets[marker_id]
        mapped = cv2.perspectiveTransform(detected[marker_id][:, None], matrix)[:, 0]
        measured_sides = np.linalg.norm(np.roll(mapped, -1, axis=0) - mapped, axis=1)
        target_sides = np.linalg.norm(np.roll(ideal, -1, axis=0) - ideal, axis=1)
        checks.append({
            "id": marker_id,
            "max_corner_error_mm": float(np.max(np.linalg.norm(mapped - ideal, axis=1))),
            "width_error_mm": float(np.mean((measured_sides - target_sides)[::2])),
            "height_error_mm": float(np.mean((measured_sides - target_sides)[1::2])),
        })
    result = {
        "homography_px_to_mm": matrix.tolist(),
        "fit_region_hull_px": cv2.convexHull(observed.astype(np.float32))[:, 0].tolist(),
        "fitted_corner_rms_mm": float(np.sqrt(np.mean(errors**2))),
        "fitted_corner_max_mm": float(errors.max()),
        "fit_ids": fit_ids,
        "check_markers": checks,
        "missing_check_ids": [i for i in check_ids if i not in detected],
        "printed_spans_mm": None if printed_spans is None else measured.tolist(),
    }
    # The printed board extends beyond the marker hull. Its outline gives a
    # larger, still planar coverage region for the ROI without extrapolating.
    board_mm = layout.get("board_mm")
    if board_mm is not None:
        width, height = np.asarray(board_mm, dtype=float)
        if (width > 0 and height > 0 and np.isfinite([width, height]).all()
                and np.linalg.matrix_rank(matrix) == 3):
            outline = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
            corners_px = cv2.perspectiveTransform(
                outline.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(matrix))
            result["coverage_region_px"] = corners_px[:, 0].tolist()
            result["coverage_region_mm"] = [[0, 0], [float(width), 0],
                                             [float(width), float(height)], [0, float(height)]]
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--marker-size-mm", type=float, help="single black square side (default: 80 mm)")
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--board-layout", type=Path, help="known multi-marker board layout JSON")
    p.add_argument("--printed-spans-mm", type=float, nargs=2, metavar=("HORIZONTAL", "VERTICAL"))
    p.add_argument("--step", type=int, help="mechanical height step for this calibration")
    p.add_argument("--out", required=True)
    p.add_argument("--height-mm", type=float, default=None)
    p.add_argument("--tilt-deg", type=float, default=0.0)
    p.add_argument("--light", default="L1")
    args = p.parse_args(argv)
    if args.step is not None and args.step < 1:
        p.error("--step must be positive")
    if args.board_layout and args.marker_size_mm is not None or args.printed_spans_mm and not args.board_layout:
        p.error("use --marker-size-mm with a single marker or --printed-spans-mm with --board-layout")
    layout = json.loads(args.board_layout.read_text(encoding="utf-8")) if args.board_layout else None
    dictionary = layout["dictionary"] if layout else args.dictionary

    image = imread_unicode(args.image)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    params = cv2.aruco.DetectorParameters()
    if layout:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) == 0:
        raise SystemExit("no ArUco marker found; check lighting, focus and marker size")

    if layout:
        try:
            validation = fit_board(corners, ids, layout, args.printed_spans_mm)
        except ValueError as exc:
            p.error(str(exc))
        result = {
            "method": "aruco_board_planar",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image": str(args.image),
            "image_size": list(image.shape[1::-1]),
            "board_layout": str(args.board_layout),
            "dictionary": dictionary,
            "conditions": {"step": args.step, "height_mm": args.height_mm, "tilt_deg": args.tilt_deg, "light": args.light},
            **validation,
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"fit RMS: {validation['fitted_corner_rms_mm']:.3f} mm")
        for check in validation["check_markers"]:
            print(f"check {check['id']}: corner max {check['max_corner_error_mm']:.3f} mm, "
                  f"width error {check['width_error_mm']:+.3f} mm, height error {check['height_error_mm']:+.3f} mm")
        if validation["missing_check_ids"]:
            print(f"[warn] missing check markers: {validation['missing_check_ids']}")
        if args.printed_spans_mm is None:
            print("[warn] used nominal print dimensions; measure both spans on paper for physical calibration")
        print(f"[ok] {out}")
        return 0

    # Use the largest detected marker.
    areas = [cv2.contourArea(c.reshape(-1, 2).astype(np.float32)) for c in corners]
    idx = int(np.argmax(areas))
    quad = corners[idx].reshape(4, 2).astype(np.float64)

    def side(a, b):
        return float(np.linalg.norm(quad[a] - quad[b]))

    top, right, bottom, left = side(0, 1), side(1, 2), side(2, 3), side(3, 0)
    width_px = (top + bottom) / 2.0
    height_px = (left + right) / 2.0
    size = 80.0 if args.marker_size_mm is None else args.marker_size_mm
    if not np.isfinite(size) or size <= 0:
        p.error("--marker-size-mm must be positive and finite")
    mm_per_px_x = size / width_px
    mm_per_px_y = size / height_px

    # Homography image -> millimetre plane (marker coordinates, origin at corner 0).
    dst = np.array(
        [[0, 0], [size, 0], [size, size], [0, size]],
        dtype=np.float64,
    )
    H, _ = cv2.findHomography(quad, dst)

    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image": str(args.image),
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "dictionary": args.dictionary,
        "marker_id": int(ids[idx][0]),
        "marker_size_mm": size,
        "marker_side_px": {"width": width_px, "height": height_px},
        "mm_per_px_x": mm_per_px_x,
        "mm_per_px_y": mm_per_px_y,
        "px_per_mm": (1.0 / mm_per_px_x + 1.0 / mm_per_px_y) / 2.0,
        "homography_px_to_mm": H.tolist(),
        "conditions": {
            "height_mm": args.height_mm,
            "tilt_deg": args.tilt_deg,
            "light": args.light,
        },
        "note": "Re-calibrate after any change of camera height, distance or tilt.",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"marker {int(ids[idx][0])}: {width_px:.1f} x {height_px:.1f} px")
    print(f"scale: {result['px_per_mm']:.2f} px/mm  ({mm_per_px_x:.4f} mm/px x)")
    print(f"[ok] {out}")
    if result["px_per_mm"] < 6.0:
        print("[warn] below the 6 px/mm design target: dimensions will be less reliable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
