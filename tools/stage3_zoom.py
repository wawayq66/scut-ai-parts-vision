"""Render one box at high magnification for precise edge inspection."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

SRC = (
    sys.argv[4]
    if len(sys.argv) > 4
    else r"E:\ai\data\xany\stage3_h1_holdout\images"
)
OUT = os.path.join(os.path.dirname(SRC.rstrip("\\/")), "_review")
FONT = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 14)

base = sys.argv[1]
idx = int(sys.argv[2])
scale = int(sys.argv[3]) if len(sys.argv) > 3 else 8

data = json.load(open(os.path.join(SRC, base + ".json"), encoding="utf-8"))
sh = data["shapes"][idx - 1]
xs = [p[0] for p in sh["points"]]
ys = [p[1] for p in sh["points"]]
x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

pad = max(12, int(0.35 * max(x2 - x1, y2 - y1)))
im = Image.open(os.path.join(SRC, base + ".png")).convert("RGB")
cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
cx2, cy2 = int(min(im.width, x2 + pad)), int(min(im.height, y2 + pad))
crop = im.crop((cx1, cy1, cx2, cy2))
crop = crop.resize((crop.width * scale, crop.height * scale), Image.NEAREST)

d = ImageDraw.Draw(crop)
bx1, by1 = (x1 - cx1) * scale, (y1 - cy1) * scale
bx2, by2 = (x2 - cx1) * scale, (y2 - cy1) * scale
d.rectangle([bx1, by1, bx2, by2], outline=(255, 0, 255), width=2)
d.text((3, 3), f"{base} #{idx} {sh['label']}  {x2-x1:.0f}x{y2-y1:.0f}px", fill=(255, 255, 0), font=FONT)

out = os.path.join(OUT, f"zoom_{base}_{idx}.png")
crop.save(out)
print(f"{out}  {crop.width}x{crop.height} scale={scale}")