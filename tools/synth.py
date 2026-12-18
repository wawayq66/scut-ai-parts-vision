#!/usr/bin/env python
"""Synthetic inspection scenes.

Generates white-matte-background tabletop scenes containing the five target
classes and the non-catalogue size variants, together with ground-truth CSVs
in exactly the schema the evaluator expects.

Purpose: the annotation, training and evaluation toolchain must be built and
verified before the physical rig and the real camera are available. This
generator produces data with *known* ground truth so that a bug in
`propose.py`, `annotate.py`, `export_yolo.py` or the evaluator shows up
immediately instead of silently corrupting a real dataset.

Do NOT train a submitted model on this data. It is a tooling test fixture.

Example
-------
    python tools/synth.py --out tmp_synth --scenes 12 --seed 0
    python tools/propose.py --images tmp_synth/images \
        --out tmp_synth/proposals.csv --px-per-mm 6.25
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np

IMG_W, IMG_H = 1280, 1024
DEFAULT_PX_PER_MM = 6.25

# Inspection zone (mm), centred on the image.
ZONE_W_MM, ZONE_H_MM = 180.0, 140.0

BG_LEVEL = 232.0
SS = 2  # supersampling factor for anti-aliased masks

# ---------------------------------------------------------------------------
# Part geometry (all dimensions in mm, measured on the visible extent)
# ---------------------------------------------------------------------------

TARGET_SPECS = {
    "screw": {
        1: dict(head_d=7.0, shank_d=4.0, length=25.0),
        2: dict(head_d=8.5, shank_d=5.0, length=10.0),
        3: dict(head_d=7.0, shank_d=4.0, length=10.0),
    },
    "nut": {4: dict(af=7.0, hole_d=3.6)},
    "washer": {5: dict(od=10.0, id_=5.3)},
}

CLASS_OF_KIND = {
    "screw_1": 1,
    "screw_2": 2,
    "screw_3": 3,
    "nut_4": 4,
    "washer_5": 5,
}

# Non-catalogue variants. `dev` variants may appear in train/val; `novel`
# variants must only ever appear in the held-out test set.
NONCAT_SPECS = {
    # name: (kind, spec, group)
    "M4x40": ("screw", dict(head_d=7.0, shank_d=4.0, length=40.0), "dev"),
    "M5x20": ("screw", dict(head_d=8.5, shank_d=5.0, length=20.0), "dev"),
    "M6nut": ("nut", dict(af=10.0, hole_d=5.0), "dev"),
    "M6washer": ("washer", dict(od=12.0, id_=6.4), "dev"),
    "M3x20": ("screw", dict(head_d=5.5, shank_d=3.0, length=20.0), "novel"),
    "M4x30": ("screw", dict(head_d=7.0, shank_d=4.0, length=30.0), "novel"),
    "M4washer": ("washer", dict(od=9.0, id_=4.3), "novel"),
    "M5nut": ("nut", dict(af=8.0, hole_d=4.5), "novel"),
}

PART_LIST = (
    [("screw", 1, TARGET_SPECS["screw"][1])]
    + [("screw", 2, TARGET_SPECS["screw"][2])]
    + [("screw", 3, TARGET_SPECS["screw"][3])]
    + [("nut", 4, TARGET_SPECS["nut"][4])]
    + [("washer", 5, TARGET_SPECS["washer"][5])]
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _mm_to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
    return (x_mm * DEFAULT_PX_PER_MM + IMG_W / 2.0, y_mm * DEFAULT_PX_PER_MM + IMG_H / 2.0)


def _circle(r: float, n: int = 48) -> list[tuple[float, float]]:
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def _polygon(kind: str, spec: dict) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Return (filled polygons, holes) in the part-local frame, axis along +x."""
    if kind == "screw":
        rh = spec["head_d"] / 2.0
        rs = spec["shank_d"] / 2.0
        half = spec["length"] / 2.0
        head_cx = -half + rh
        head = [(head_cx + x, y) for x, y in _circle(rh)]
        shank = [
            (head_cx, -rs),
            (half, -rs),
            (half, rs),
            (head_cx, rs),
        ]
        return [head, shank], []

    if kind == "nut":
        # Regular hexagon: across-flats = sqrt(3) * circumradius.
        r = spec["af"] / math.sqrt(3.0)
        outer = _circle(r, 6)
        hole = _circle(spec["hole_d"] / 2.0, 40)
        return [outer], [hole]

    if kind == "washer":
        outer = _circle(spec["od"] / 2.0, 56)
        hole = _circle(spec["id_"] / 2.0, 40)
        return [outer], [hole]

    raise ValueError(f"unknown kind {kind!r}")


def _extent(kind: str, spec: dict) -> tuple[float, float]:
    """Bounding extent (w, h) of the part in its local frame, in mm."""
    if kind == "screw":
        return spec["length"], spec["head_d"]
    if kind == "nut":
        return spec["af"], spec["af"] * 2.0 / math.sqrt(3.0)
    if kind == "washer":
        return spec["od"], spec["od"]
    raise ValueError(kind)


def _transform(pts, cx_mm, cy_mm, deg, scale=1.0):
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    out = []
    for x, y in pts:
        gx = cx_mm + c * x - s * y
        gy = cy_mm + s * x + c * y
        px, py = _mm_to_px(gx, gy)
        out.append((px * scale, py * scale))
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------


def _random_placement(rng: random.Random, extents, gap_mm=4.0):
    """Place `extents` (w, h) parts inside the inspection zone without overlap."""
    placed = []
    zone_w = ZONE_W_MM - 6.0
    zone_h = ZONE_H_MM - 6.0
    for w, h in extents:
        radius = 0.5 * math.hypot(w, h) + gap_mm
        ok = False
        for _ in range(400):
            cx = rng.uniform(-zone_w / 2.0 + w / 2.0, zone_w / 2.0 - w / 2.0)
            cy = rng.uniform(-zone_h / 2.0 + h / 2.0, zone_h / 2.0 - h / 2.0)
            if all(math.hypot(cx - px, cy - py) > radius + pr for px, py, pr in placed):
                placed.append((cx, cy, radius))
                ok = True
                break
        if not ok:
            raise RuntimeError("placement failed: too many parts for the zone")
    return placed


def build_scene(rng: random.Random, allow_novel: bool):
    """Return (items, meta) describing one scene.

    Each item is a dict with kind, class_id, spec, centre and rotation.
    """
    items = []
    counts = {cid: 0 for cid in range(1, 6)}
    for kind, cid, spec in PART_LIST:
        n = rng.randint(0, 2)
        for _ in range(n):
            items.append(dict(kind=kind, class_id=cid, spec=dict(spec), variant=None))
            counts[cid] += 1

    if rng.random() < 0.35:
        pool = [k for k, v in NONCAT_SPECS.items() if allow_novel or v[2] == "dev"]
        for _ in range(rng.randint(1, 2)):
            name = rng.choice(pool)
            kind, spec, group = NONCAT_SPECS[name]
            items.append(dict(kind=kind, class_id=0, spec=dict(spec), variant=name))
        if not counts[1] and rng.random() < 0.25:
            items = [it for it in items if it["class_id"] == 0]  # only non-catalogue

    if not items:
        return [], {"counts": counts, "noncat": 0}

    # Recount after the "only non-catalogue" filter above, otherwise the
    # reported expectation would include parts that were removed.
    counts = {cid: 0 for cid in range(1, 6)}
    for it in items:
        if it["class_id"] >= 1:
            counts[it["class_id"]] += 1

    extents = [_extent(it["kind"], it["spec"]) for it in items]
    # Rotate first so the placement radius reflects the true footprint.
    rots = [rng.uniform(0.0, 360.0) for _ in items]
    radii = []
    for (w, h), deg in zip(extents, rots):
        th = math.radians(deg)
        ww = abs(w * math.cos(th)) + abs(h * math.sin(th))
        hh = abs(w * math.sin(th)) + abs(h * math.cos(th))
        radii.append((ww, hh))

    placed = _random_placement(rng, radii)
    for it, (cx, cy, _), deg in zip(items, placed, rots):
        it["cx"], it["cy"], it["deg"] = cx, cy, deg
    return items, {"counts": counts, "noncat": sum(1 for it in items if it["class_id"] == 0)}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(items, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Return (bgr image, int32 label map) with label i = i-th item + 1."""
    nrng = np.random.default_rng(rng.randrange(2**31))
    hi = (IMG_H * SS, IMG_W * SS)
    label = np.zeros(hi, np.int32)

    for idx, it in enumerate(items, start=1):
        outer, holes = _polygon(it["kind"], it["spec"])
        for poly in outer:
            pts = _transform(poly, it["cx"], it["cy"], it["deg"], scale=SS)
            cv2.fillPoly(label, [pts.astype(np.int32)], idx)
        for poly in holes:
            pts = _transform(poly, it["cx"], it["cy"], it["deg"], scale=SS)
            cv2.fillPoly(label, [pts.astype(np.int32)], 0)

    label = cv2.resize(label, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)

    # Illumination: bright centre, slightly darker corners.
    ys, xs = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    nx = (xs - IMG_W / 2.0) / (IMG_W / 2.0)
    ny = (ys - IMG_H / 2.0) / (IMG_H / 2.0)
    vignette = 1.0 - 0.06 * (nx**2 + ny**2)

    canvas = np.full((IMG_H, IMG_W), BG_LEVEL, np.float32) * vignette

    for idx, it in enumerate(items, start=1):
        mask = (label == idx).astype(np.uint8)
        if not mask.any():
            continue
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dmax = float(dist.max())
        curve = dist / dmax if dmax > 0 else dist

        base = rng.uniform(78.0, 118.0)
        shade = base + 58.0 * curve
        canvas[mask == 1] = shade[mask == 1]

        # Occasional specular blob, to keep the proposal stage honest.
        if rng.random() < 0.45:
            ys_i, xs_i = np.nonzero(mask)
            k = rng.randrange(len(xs_i))
            sigma = rng.uniform(2.0, 5.0)
            r = int(4 * sigma) + 1
            x0, x1 = max(0, xs_i[k] - r), min(IMG_W, xs_i[k] + r + 1)
            y0, y1 = max(0, ys_i[k] - r), min(IMG_H, ys_i[k] + r + 1)
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            blob = np.exp(-(((gx - xs_i[k]) ** 2 + (gy - ys_i[k]) ** 2) / (2 * sigma**2)))
            patch = canvas[y0:y1, x0:x1]
            patch += rng.uniform(40.0, 90.0) * blob * (mask[y0:y1, x0:x1] == 1)
            canvas[y0:y1, x0:x1] = patch

    canvas += nrng.normal(0.0, 2.2, canvas.shape)
    canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), label


def boxes_from_label(label: np.ndarray, items) -> dict[int, tuple[int, int, int, int]]:
    out = {}
    for idx in range(1, len(items) + 1):
        mask = (label == idx).astype(np.uint8)
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        out[idx] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--scenes", type=int, default=12)
    p.add_argument("--views", type=int, default=1, help="views per scene (same physical layout)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--novel", action="store_true", help="allow never-seen non-catalogue variants (test split)")
    p.add_argument("--empty", type=int, default=1, help="number of guaranteed empty scenes")
    p.add_argument("--fail-ratio", type=float, default=0.5,
                   help="fraction of non-empty scenes whose expected_counts differ from observed")
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    out = Path(args.out)
    img_dir = out / "images"
    ann_dir = out / "annotations"
    for d in (img_dir, ann_dir, out / "scenes", out / "splits"):
        d.mkdir(parents=True, exist_ok=True)

    objects_rows, images_rows, notes_rows, scene_rows, expected = [], [], [], [], {}

    n = 0
    for scene_i in range(args.scenes):
        scene_id = f"s{scene_i:03d}"
        # Splits are assigned per scene, never per frame.
        if args.novel:
            scene_split = "test"
        else:
            scene_split = "val" if scene_i % 5 == 4 else "train"
        if scene_i < args.empty:
            items, meta = [], {"counts": {c: 0 for c in range(1, 6)}, "noncat": 0}
        else:
            items, meta = build_scene(rng, allow_novel=args.novel)

        is_pass = rng.random() >= args.fail_ratio
        target_counts = dict(meta["counts"])
        if not is_pass and any(target_counts.values()):
            cid = rng.choice([c for c, v in target_counts.items() if v > 0])
            target_counts[cid] += rng.choice([-1, 1])
            target_counts[cid] = max(0, target_counts[cid])
        else:
            is_pass = True
        # A non-catalogue part always forces FAIL by rule; the expectation stays
        # at the observed target counts so that the failure reason is isolated.
        expected_counts = {str(c): int(target_counts[c]) for c in range(1, 6)}

        for view in range(args.views):
            image_id = f"{scene_id}_v{view + 1}_L1.png"
            img, label = render(items, rng)
            cv2.imwrite(str(img_dir / image_id), img)

            boxes = boxes_from_label(label, items)
            for oid, (idx, it) in enumerate(
                ((i, it) for i, it in enumerate(items, start=1) if i in boxes), start=1
            ):
                x0, y0, x1, y1 = boxes[idx]
                objects_rows.append(
                    dict(image_id=image_id, object_id=oid, class_id=it["class_id"],
                         xmin=x0, ymin=y0, xmax=x1, ymax=y1, ignore=0)
                )
                if it["class_id"] == 0:
                    notes_rows.append(dict(image_id=image_id, object_id=oid,
                                           kind="non_catalogue_variant", value=it["variant"]))

            derived = {c: 0 for c in range(6)}
            for it in items:
                derived[it["class_id"]] = derived.get(it["class_id"], 0) + 1

            base_counts = {c: int(derived[c]) for c in range(1, 6)}
            fail = base_counts != {int(k): v for k, v in expected_counts.items()} or derived[0] > 0
            images_rows.append(
                dict(image_id=image_id, scene_id=scene_id,
                     split=scene_split,
                     width=IMG_W, height=IMG_H, annotation_status="ok",
                     **{f"count_{c}": base_counts[c] for c in range(1, 6)},
                     non_catalogue_count=int(derived[0]),
                     image_label="FAIL" if fail else "PASS")
            )
            expected[image_id] = expected_counts

        scene_rows.append(dict(scene_id=scene_id, date="synthetic", layout="random",
                               parts=str(meta["counts"]), camera_height=200, light="L1",
                               notes=f"noncat={meta['noncat']}"))
        n += 1

    def dump(path, rows, fields):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    dump(ann_dir / "ground_truth_objects.csv", objects_rows,
         ["image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax", "ignore"])
    dump(ann_dir / "ground_truth_images.csv", images_rows,
         ["image_id", "scene_id", "split", "width", "height", "annotation_status",
          "count_1", "count_2", "count_3", "count_4", "count_5",
          "non_catalogue_count", "image_label"])
    dump(ann_dir / "notes.csv", notes_rows, ["image_id", "object_id", "kind", "value"])
    dump(out / "scenes" / "scenes.csv", scene_rows,
         ["scene_id", "date", "layout", "parts", "camera_height", "light", "notes"])

    import json
    (out / "expected_counts.json").write_text(
        json.dumps([{"image_id": k, "expected_counts": v} for k, v in expected.items()],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"{n} scenes -> {img_dir}")
    print(f"{len(objects_rows)} objects, {len(images_rows)} images")
    print(f"expected_counts.json written to {out}")


if __name__ == "__main__":
    main()
