"""Segment each part with a large-kernel median background, then report the
part's true bounding box next to the current annotation box.

Large-kernel median absorbs soft drop shadows into the background, which is
what defeated the naive |I-bg| threshold used earlier.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

SRC = r"E:\ai\data\xany\stage3_h1_holdout\images"
KERNEL = 61
THRESH = 16


def label_component(mask, seed):
    """BFS from seed, 8-connected, returns list of (y, x)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    sy, sx = seed
    if not mask[sy, sx]:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return []
        d = (ys - sy) ** 2 + (xs - sx) ** 2
        sy, sx = ys[d.argmin()], xs[d.argmin()]
    stack = [(sy, sx)]
    seen[sy, sx] = True
    out = []
    while stack:
        y, x = stack.pop()
        out.append((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return out


def part_box(gray, x1, y1, x2, y2):
    pad = int(max(x2 - x1, y2 - y1) * 0.7) + 20
    h, w = gray.shape
    rx1, ry1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    rx2, ry2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    win = gray[ry1:ry2, rx1:rx2]
    bg_local = np.asarray(
        Image.fromarray(win).filter(ImageFilter.MedianFilter(KERNEL)),
        dtype=np.float32,
    )
    diff = np.abs(win - bg_local)
    mask = diff > THRESH
    seed = (int((y1 + y2) / 2) - ry1, int((x1 + x2) / 2) - rx1)
    comp = label_component(mask, seed)
    if len(comp) < 60:
        return None
    ys = np.array([p[0] for p in comp]) + ry1
    xs = np.array([p[1] for p in comp]) + rx1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), len(comp)


def main():
    targets = sys.argv[1:]
    report = []
    for name in sorted(os.listdir(SRC)):
        if not name.lower().endswith(".json"):
            continue
        base = os.path.splitext(name)[0]
        if targets and base not in targets:
            continue
        data = json.load(open(os.path.join(SRC, name), encoding="utf-8"))
        gray = np.asarray(
            Image.open(os.path.join(SRC, base + ".png")).convert("L"),
            dtype=np.float32,
        )
        for i, sh in enumerate(data.get("shapes", []), 1):
            pts = sh["points"]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            got = part_box(gray, x1, y1, x2, y2)
            if got is None:
                report.append((base, i, sh["label"], None))
                continue
            px1, py1, px2, py2, area = got
            report.append(
                (base, i, sh["label"],
                 (x1, y1, x2, y2, px1, py1, px2, py2, area))
            )

    print(f"{'file':<14}{'#':<3}{'label':<14}"
          f"{'annot w x h':>14}{'part w x h':>14}   dx1  dy1  dx2  dy2")
    bad = 0
    for base, i, label, g in report:
        if g is None:
            print(f"{base:<14}{i:<3}{label:<14}  (part not found)")
            continue
        x1, y1, x2, y2, px1, py1, px2, py2, area = g
        aw, ah = round(x2 - x1, 1), round(y2 - y1, 1)
        pw, ph = px2 - px1 + 1, py2 - py1 + 1
        dx1, dy1 = round(px1 - x1, 1), round(py1 - y1, 1)
        dx2, dy2 = round(px2 - x2, 1), round(py2 - y2, 1)
        flag = "  <<<" if max(abs(dx1), abs(dy1), abs(dx2), abs(dy2)) > 5 else ""
        if flag:
            bad += 1
        print(f"{base:<14}{i:<3}{label:<14}{aw:>7}x{ah:<6}{pw:>7}x{ph:<6}"
              f"{dx1:>5}{dy1:>5}{dx2:>5}{dy2:>5}{flag}")
    print(f"\nboxes={len(report)} off_by_more_than_5px={bad}")


if __name__ == "__main__":
    main()