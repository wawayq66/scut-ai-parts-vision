#!/usr/bin/env python
"""White-background instance proposals.

The inspection surface is a pure white matte board (target grey 220-240) and
every part is darker metal, so a threshold on the background level gives a
near-complete instance mask for free. This turns annotation from "draw every
box" into "confirm or fix the boxes", which is the difference between 200 and
40 images a day.

Output is a plain CSV of candidate boxes that `tools/annotate.py` loads and
lets a human confirm, adjust, delete or add to.

This is a *proposal* generator, not a detector: it knows nothing about the
class catalogue, and it deliberately over-proposes rather than under-proposes.

Example
-------
    python tools/propose.py --images data/images --out data/annotations/proposals.csv
    python tools/propose.py --images tmp_synth/images --out tmp_synth/proposals.csv \
        --px-per-mm 6.25 --save-mask tmp_synth/masks
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def flat_field(gray: np.ndarray, target: float = 230.0, scale: int = 8,
               ksize: int = 31) -> np.ndarray:
    """Divide out a smooth illumination model so a gradient background reads flat.

    A single lamp off to one side gives a linear falloff across the board. A
    global threshold then labels the dark half as parts. Estimating the board's
    own brightness with a morphological closing (kernel wider than the largest
    part, so parts are filled in) and dividing by it removes the gradient while
    leaving the parts' contrast relative to their own neighbourhood intact.

    Works on a downsampled copy: the closing kernel has to exceed the largest
    part, which would be slow at full resolution, and the illumination model is
    smooth by definition.
    """
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (max(1, w // scale), max(1, h // scale)),
                       interpolation=cv2.INTER_AREA)
    # The closing window is truncated at the frame edge, which biases the board
    # estimate there and leaves a bright/dark fringe that segments as a fake
    # part. Reflect-pad first, then crop the model back to the frame.
    pad = ksize
    padded = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    board = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, k)
    board = cv2.GaussianBlur(board, (0, 0), ksize / 4.0)
    board = board[pad:pad + small.shape[0], pad:pad + small.shape[1]]
    board = cv2.resize(board, (w, h), interpolation=cv2.INTER_LINEAR)
    board = np.maximum(board.astype(np.float32), 1.0)
    out = gray.astype(np.float32) / board * target
    return np.clip(out, 0, 255).astype(np.uint8)


def background_level(gray: np.ndarray) -> float:
    """Robust estimate of the background grey.

    Parts occupy a minority of the frame, so a high percentile lands on the
    board rather than on the parts.
    """
    return float(np.percentile(gray, 90))


def drop_border(found, shape, margin_px: float):
    """Discard candidates that touch the frame edge.

    Parts are always placed with a clear margin inside the inspection zone, so
    a box hugging the frame edge is a segmentation artefact -- typically the
    residue of vignetting or a clipped highlight that flat-field correction
    cannot recover.
    """
    h, w = shape[:2]
    keep = []
    for b in found:
        x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
        if x0 <= margin_px or y0 <= margin_px or x1 >= w - 1 - margin_px or y1 >= h - 1 - margin_px:
            continue
        keep.append(b)
    return keep


def segment(gray: np.ndarray, bg: float | None = None, drop: float = 30.0,
            flat: bool = False):
    """Return a binary mask of foreground (parts) on the bright background."""
    if flat:
        gray = flat_field(gray)
    if bg is None:
        bg = background_level(gray)
    threshold = max(bg - 90.0, bg * 0.80)  # never trust a board that is not bright
    threshold = min(threshold, bg - drop)
    mask = (gray < threshold).astype(np.uint8) * 255

    # Close specular holes and bridge thin gaps inside a single part.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask


def split_touching(mask: np.ndarray, min_split_area: float = 25000.0) -> tuple[np.ndarray, int]:
    """Split blobs that look like two merged parts.

    A long screw has a near-constant distance transform along its shank, so a
    global watershed over-splits it into several pieces. We only attempt a
    split when a blob's area is far larger than any single part could be, and
    we keep the original blob if the split does not produce sane children.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    next_id = 1
    splits = 0

    for i in range(1, n):
        x, y, w, h, area = stats[i]
        blob = (labels == i).astype(np.uint8)
        if area > min_split_area:
            dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
            peaks = (dist > 0.55 * float(dist.max())).astype(np.uint8)
            peaks = cv2.morphologyEx(peaks, cv2.MORPH_OPEN,
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            npk, _ = cv2.connectedComponents(peaks)
            if 1 < npk <= 4:
                markers = np.zeros(blob.shape, np.int32)
                _, mk = cv2.connectedComponents(peaks)
                markers[mk > 0] = mk[mk > 0]
                markers[blob == 0] = npk + 1
                bgr = cv2.cvtColor(blob * 255, cv2.COLOR_GRAY2BGR)
                cv2.watershed(bgr, markers)
                pieces = 0
                for k in range(1, npk):
                    piece = (markers == k).astype(np.uint8) & blob
                    if piece.sum() < 0.05 * area:
                        continue
                    out[piece == 1] = 255
                    next_id += 1
                    pieces += 1
                if pieces >= 2:
                    splits += 1
                    continue
        out[blob == 1] = 255
        next_id += 1
    return out, splits


def boxes(mask: np.ndarray, min_area_px: float, max_area_px: float):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_px or area > max_area_px:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 3 or h < 3:
            continue
        out.append((float(x), float(y), float(x + w), float(y + h), float(area)))
    out.sort(key=lambda b: (b[1], b[0]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="output proposals CSV")
    p.add_argument("--px-per-mm", type=float, default=None,
                   help="scale from calibration; enables physical area limits")
    p.add_argument("--min-area-mm2", type=float, default=15.0,
                   help="smallest real part is ~32 mm2 (M4 nut); below that is board texture")
    p.add_argument("--max-area-mm2", type=float, default=1500.0)
    p.add_argument("--save-mask", default=None, help="optional directory for debug masks")
    p.add_argument("--drop", type=float, default=30.0, help="grey drop below background that counts as a part")
    p.add_argument("--flat-field", action="store_true",
                   help="divide out a smooth illumination gradient before thresholding")
    p.add_argument("--border-margin-mm", type=float, default=4.0,
                   help="drop candidates touching the frame edge")
    args = p.parse_args(argv)

    src = Path(args.images)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f"no images in {src}")

    if args.px_per_mm:
        min_px = args.min_area_mm2 * args.px_per_mm**2
        max_px = args.max_area_mm2 * args.px_per_mm**2
    else:
        min_px, max_px = 80.0, 1e9

    if args.save_mask:
        (Path(args.save_mask)).mkdir(parents=True, exist_ok=True)

    rows = []
    total_splits = 0
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] unreadable: {f.name}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = segment(gray, drop=args.drop, flat=args.flat_field)
        mask, splits = split_touching(mask)
        total_splits += splits
        found = boxes(mask, min_px, max_px)
        if args.px_per_mm:
            found = drop_border(found, gray.shape, args.border_margin_mm * args.px_per_mm)
        for i, (x0, y0, x1, y1, _area) in enumerate(found, start=1):
            rows.append(dict(image_id=f.name, detection_id=i,
                             xmin=x0, ymin=y0, xmax=x1, ymax=y1, score=1.0))
        if args.save_mask:
            cv2.imwrite(str(Path(args.save_mask) / (f.stem + "_mask.png")), mask)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "detection_id", "xmin", "ymin", "xmax", "ymax", "score"])
        w.writeheader()
        w.writerows(rows)

    per_image = len(rows) / max(1, len(files))
    print(f"{len(files)} images -> {len(rows)} proposals ({per_image:.2f}/image)")
    if total_splits:
        print(f"watershed split applied to {total_splits} oversized blobs")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
