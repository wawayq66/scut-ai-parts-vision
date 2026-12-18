"""Measure shank thickness (px) for screw boxes.

Fits the part mask, finds its principal axis, then measures the median
extent perpendicular to that axis. Comparing thin_screw vs thick_screw
inside one frame is the most direct test of an M4/M5 mix-up.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

SRC = r"E:\ai\data\xany\stage3_h1_holdout\images"
SCREWS = ("thin_screw", "thick_screw", "long_screw")

out = []
for name in sorted(os.listdir(SRC)):
    if not name.lower().endswith(".json"):
        continue
    base = os.path.splitext(name)[0]
    data = json.load(open(os.path.join(SRC, name), encoding="utf-8"))
    im = Image.open(os.path.join(SRC, base + ".png")).convert("L")

    for i, sh in enumerate(data.get("shapes", []), 1):
        label = sh["label"]
        if label not in SCREWS:
            continue
        xs = [p[0] for p in sh["points"]]
        ys = [p[1] for p in sh["points"]]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        pad = max(10, int(0.30 * max(x2 - x1, y2 - y1)))
        cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        cx2 = int(min(im.width, x2 + pad))
        cy2 = int(min(im.height, y2 + pad))
        crop = np.asarray(im.crop((cx1, cy1, cx2, cy2)), dtype=np.float32)

        bg = float(np.median(
            np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
        ))
        mask = ((crop < bg - 12) | (crop > bg + 38)).astype(np.uint8)
        # fill small holes / drop speckle
        m = Image.fromarray(mask * 255).filter(ImageFilter.MaxFilter(3))
        m = m.filter(ImageFilter.MinFilter(3))
        mask = (np.asarray(m) > 127)

        yy, xx = np.nonzero(mask)
        if len(xx) < 80:
            continue
        px = xx + cx1
        py = yy + cy1
        # principal axis of the mask in original image coordinates
        X = np.stack([px - px.mean(), py - py.mean()])
        cov = np.cov(X)
        vals, vecs = np.linalg.eigh(cov)
        d = vecs[:, np.argmax(vals)]
        n = np.array([-d[1], d[0]])

        t = px * d[0] + py * d[1]
        s = px * n[0] + py * n[1]

        lo, hi = np.percentile(t, 2), np.percentile(t, 98)
        # shank = central band, away from the head at one end
        sel = (t > lo + 0.25 * (hi - lo)) & (t < lo + 0.80 * (hi - lo))
        if sel.sum() < 60:
            sel = (t > lo) & (t < hi)
        bins = np.linspace(t[sel].min(), t[sel].max(), 14)
        idx = np.digitize(t[sel], bins)
        ss = s[sel]
        prof = []
        for b in range(1, len(bins)):
            v = ss[idx == b]
            if v.size >= 8:
                prof.append(np.percentile(v, 97) - np.percentile(v, 3))
        if not prof:
            continue
        out.append({
            "img": base, "idx": i, "label": label,
            "w": round(x2 - x1, 1), "h": round(y2 - y1, 1),
            "shank": round(float(np.median(prof)), 1),
        })

by_img = {}
for r in out:
    by_img.setdefault(r["img"], []).append(r)

print(f"measured={len(out)} screws\n")
print(f"{'image':<12} {'thin':>18} {'thick':>18} {'long':>16}  verdict")
for base in sorted(by_img):
    rs = by_img[base]
    t = [r for r in rs if r["label"] == "thin_screw"]
    k = [r for r in rs if r["label"] == "thick_screw"]
    l = [r for r in rs if r["label"] == "long_screw"]
    fmt = lambda a: ", ".join(f"#{r['idx']}:{r['shank']}" for r in a) or "-"
    verdict = ""
    if t and k:
        tm = min(r["shank"] for r in t)
        km = max(r["shank"] for r in k)
        ratio = tm / km if km else 0
        if ratio > 1.02:
            verdict = f"<<< thin({tm}) >= thick({km}) ratio={ratio:.2f}"
    print(f"{base:<12} {fmt(t):>18} {fmt(k):>18} {fmt(l):>16}  {verdict}")