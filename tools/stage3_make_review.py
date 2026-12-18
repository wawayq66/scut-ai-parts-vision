"""Build review artefacts for a labelme-style folder.

For every image it writes two files into <folder>/_review/:
  <name>_anno.png   full frame with every box outlined + indexed
  <name>_crops.png  horizontal strip of magnified per-box crops
It also prints a mechanical audit (bounds / tiny / duplicate / size outliers).
"""
import csv
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

SRC = sys.argv[1]
OUT = os.path.join(os.path.dirname(SRC.rstrip("\\/")), "_review")
os.makedirs(OUT, exist_ok=True)

FONT_PATH = r"C:\Windows\Fonts\arial.ttf"
try:
    FONT = ImageFont.truetype(FONT_PATH, 15)
    FONT_S = ImageFont.truetype(FONT_PATH, 12)
except OSError:
    FONT = FONT_S = ImageFont.load_default()

PALETTE = [
    (255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0),
    (255, 128, 0), (128, 0, 255), (0, 160, 255), (255, 0, 0),
]


def bbox_of(shape):
    xs = [p[0] for p in shape["points"]]
    ys = [p[1] for p in shape["points"]]
    return min(xs), min(ys), max(xs), max(ys)


def tag(draw, xy, text, color, font=FONT):
    x, y = xy
    box = draw.textbbox((x, y), text, font=font)
    draw.rectangle(
        [box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0)
    )
    draw.text((x, y), text, fill=color, font=font)


records = []
for name in sorted(os.listdir(SRC)):
    if not name.lower().endswith(".json"):
        continue
    base = os.path.splitext(name)[0]
    png = os.path.join(SRC, base + ".png")
    if not os.path.exists(png):
        print(f"MISSING IMAGE for {name}")
        continue
    with open(os.path.join(SRC, name), encoding="utf-8") as fh:
        data = json.load(fh)
    im = Image.open(png).convert("RGB")
    W, H = im.size

    anno = im.copy()
    d = ImageDraw.Draw(anno)
    boxes = []
    for i, sh in enumerate(data.get("shapes", []), 1):
        x1, y1, x2, y2 = bbox_of(sh)
        color = PALETTE[(i - 1) % len(PALETTE)]
        d.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag(d, (x1 + 2, max(0, y1 - 17)), f"{i} {sh['label']}", color, FONT_S)
        boxes.append((i, sh["label"], x1, y1, x2, y2))
        records.append({
            "img": base, "idx": i, "label": sh["label"],
            "w": round(x2 - x1, 1), "h": round(y2 - y1, 1),
            "x1": round(x1, 1), "y1": round(y1, 1),
            "x2": round(x2, 1), "y2": round(y2, 1),
        })
    anno.save(os.path.join(OUT, base + "_anno.png"))

    # per-box magnified crops
    tiles = []
    for i, label, x1, y1, x2, y2 in boxes:
        pad = max(18, int(0.28 * max(x2 - x1, y2 - y1)))
        cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        cx2, cy2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
        crop = im.crop((cx1, cy1, cx2, cy2))
        scale = max(2, min(5, int(260 / max(crop.width, crop.height) + 0.999)))
        crop = crop.resize(
            (crop.width * scale, crop.height * scale), Image.LANCZOS
        )
        tile = Image.new("RGB", (crop.width, crop.height + 20), (25, 25, 25))
        tile.paste(crop, (0, 20))
        td = ImageDraw.Draw(tile)
        td.text((3, 3), f"#{i} {label}", fill=(255, 255, 0), font=FONT_S)
        bx = (x1 - cx1) * scale
        by = (y1 - cy1) * scale + 20
        td.rectangle(
            [bx, by, (x2 - cx1) * scale, (y2 - cy1) * scale + 20],
            outline=(255, 0, 255), width=1,
        )
        tiles.append(tile)

    if tiles:
        gap = 8
        sheet = Image.new(
            "RGB",
            (sum(t.width for t in tiles) + gap * (len(tiles) - 1),
             max(t.height for t in tiles)),
            (25, 25, 25),
        )
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0))
            x += t.width + gap
        sheet.save(os.path.join(OUT, base + "_crops.png"))

with open(os.path.join(OUT, "boxes.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
    w.writeheader()
    w.writerows(records)

print(f"images={len({r['img'] for r in records})} boxes={len(records)} out={OUT}")

# ---------------- mechanical audit ----------------
by_img = {}
for r in records:
    by_img.setdefault(r["img"], []).append(r)

issues = []
for base, rs in by_img.items():
    W = H = None
    for r in rs:
        if r["w"] < 8 or r["h"] < 8:
            issues.append(f"{base}#{r['idx']} {r['label']} TINY {r['w']}x{r['h']}")
    for a in range(len(rs)):
        for b in range(a + 1, len(rs)):
            p, q = rs[a], rs[b]
            ix = max(0, min(p["x2"], q["x2"]) - max(p["x1"], q["x1"]))
            iy = max(0, min(p["y2"], q["y2"]) - max(p["y1"], q["y1"]))
            inter = ix * iy
            if inter <= 0:
                continue
            ua = (p["w"] * p["h"]) + (q["w"] * q["h"]) - inter
            iou = inter / ua if ua else 0
            if iou > 0.55:
                issues.append(
                    f"{base}#{p['idx']}/{q['idx']} OVERLAP iou={iou:.2f} "
                    f"{p['label']}/{q['label']}"
                )

import statistics
for label in {r["label"] for r in records}:
    ws = sorted(r["w"] for r in records if r["label"] == label)
    hs = sorted(r["h"] for r in records if r["label"] == label)
    if len(ws) < 5:
        continue
    mw, mh = statistics.median(ws), statistics.median(hs)
    for r in records:
        if r["label"] != label:
            continue
        if r["w"] > 2.0 * mw or r["h"] > 2.0 * mh:
            issues.append(
                f"{r['img']}#{r['idx']} {label} OVERSIZE {r['w']}x{r['h']} "
                f"(med {mw:.0f}x{mh:.0f})"
            )
        if r["w"] < 0.45 * mw and r["h"] < 0.45 * mh:
            issues.append(
                f"{r['img']}#{r['idx']} {label} UNDERSIZE {r['w']}x{r['h']} "
                f"(med {mw:.0f}x{mh:.0f})"
            )

print(f"mechanical_issues={len(issues)}")
for line in issues:
    print("  " + line)