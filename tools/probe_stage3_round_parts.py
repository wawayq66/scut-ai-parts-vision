"""Measure washer exteriors and nut flats on reviewed development images."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.h1_inspection import H1Inspection
from src.imaging import imread_unicode
from src.round_part_edges import fit_outer_edge
from src.stage3_bench import inspection_for_profile, load_profiles
from tools.probe_stage3_light_target import TRACE
from tools.trace_stage3_flicker import PROFILES, boxes_in_cell, grid


PARTS = {"M4nut", "M6nut", "M5washer", "M6washer"}
BOX_KEYS = ("xmin", "ymin", "xmax", "ymax")
ANNOTATIONS = ROOT / "data/yolo/stage2_redo_h0_v2/followup_annotations"
IMAGES = ROOT / "data/raw/stage2_redo_h0/non_catalogue_followup/images"


def measure_exterior(frame, box, plane, washer):
    x0, y0, x1, y1 = box
    pad = max(8, round(max(x1-x0, y1-y0)*0.13))
    left, top = max(0, int(x0)-pad), max(0, int(y0)-pad)
    right, bottom = min(frame.shape[1], int(x1)+pad+1), min(frame.shape[0], int(y1)+pad+1)
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[0]
    level = min(otsu, np.percentile(gray, 85)-17)
    centre = ((x0+x1)*0.5-left, (y0+y1)*0.5-top)
    samples, shape = [], []
    for delta in (-8, 0, 8):
        mask = cv2.morphologyEx(np.uint8(gray <= level+delta)*255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        selected = [c for c in contours if cv2.contourArea(c) >= 30 and cv2.pointPolygonTest(c, centre, True) >= -4]
        if len(selected) != 1:
            return {"status": "review", "note": "no unique outline", "partial_samples_mm": samples}
        contour = selected[0]
        x, y, w, h = cv2.boundingRect(contour)
        pixels = contour[:, 0] + [left, top]
        if x == 0 or y == 0 or x+w == gray.shape[1] or y+h == gray.shape[0] or not plane.covers(pixels):
            return {"status": "review", "note": "outline outside measurement area", "partial_samples_mm": samples}
        outline = plane.points(pixels).astype(np.float32)
        if washer:
            axes = cv2.fitEllipse(outline)[1]
            if not min(axes) > 0:
                return {"status": "review", "note": "degenerate ellipse"}
            samples.append(float(np.mean(axes)))
            shape.append(min(axes)/max(axes))
        else:
            hull = cv2.convexHull(outline)
            perim = cv2.arcLength(hull, True)
            samples.append(float(min(cv2.minAreaRect(hull)[1])))
            shape.append(len(cv2.approxPolyDP(hull, .027*perim, True)))
    spread = max(samples)-min(samples)
    shape_ok = min(shape) >= .91 if washer else shape.count(6) >= 2
    note = "unstable size across thresholds" if spread > .35 else "unconfirmed shape" if not shape_ok else ""
    return {"status": "review" if note else "ok", "note": note, "samples_mm": [round(v, 3) for v in samples],
            "shape_checks": [round(v, 3) for v in shape], "estimate_mm": round(median(samples), 3),
            "spread_mm": round(spread, 3)}


def measure_both(frame, box, plane, washer):
    return {"threshold_outline": measure_exterior(frame, box, plane, washer),
            "radial_edge_fit": fit_outer_edge(frame, box, plane, washer)}


def annotations(name):
    with (ANNOTATIONS / name).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def washer_gate_replay(rows):
    # Learn one exploratory upper-size cut from the step-3 development boxes.
    reference = rows["step3_normal_reviewed"]
    standard, oversized = [[r["radial_edge_fit"]["estimate_mm"] for r in reference[name]
                            if r["radial_edge_fit"]["status"] == "ok"]
                           for name in ("M5washer", "M6washer")]
    if not standard or not oversized or max(standard) >= min(oversized):
        return {"status": "no separating cut in development sample"}
    cut = (max(standard) + min(oversized)) / 2
    replay = {}
    for condition in ("step5_normal_fixed_pose", "step5_weak_fixed_pose"):
        per_part = {}
        for variant, truth in (("M5washer", 5), ("M6washer", 0)):
            pairs = []
            for row in rows[condition][variant]:
                before, audit = row["class_id"], row["radial_edge_fit"]
                reject = before == 5 and audit["status"] == "ok" and audit["estimate_mm"] >= cut
                pairs.append((before, 0 if reject else before))
            per_part[variant] = {"frames": len(pairs), "correct_before": sum(b == truth for b, _ in pairs),
                                 "correct_after": sum(a == truth for _, a in pairs),
                                 "changed": sum(b != a for b, a in pairs)}
        replay[condition] = per_part
    return {"upper_cut_mm": cut, "note": "One fixed step-5 pose, never applied to official results", "results": replay}


def main():
    cfg = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())["measurement"]["h1"]
    template = H1Inspection(cfg)
    profiles = load_profiles(PROFILES)
    inspections = {step: inspection_for_profile(template, profiles[step]) for step in (3, 5)}
    rows = defaultdict(lambda: defaultdict(list))
    notes = {(r["image_id"], r["object_id"]): r["value"] for r in annotations("notes.csv")}
    for row in annotations("ground_truth_objects.csv"):
        name = row["image_id"]
        variant = notes.get((name, row["object_id"]), {"4": "M4nut", "5": "M5washer"}.get(row["class_id"]))
        if variant in PARTS:
            inspection = inspections[3]
            prepared, _, _ = inspection.prepare(imread_unicode(IMAGES / name))
            box = [float(row[key]) for key in BOX_KEYS]
            rows["step3_normal_reviewed"][variant].append({"frame": name, **measure_both(
                prepared, box, inspection.plane, variant.endswith("washer"))})

    inspection = inspections[5]
    cells = grid(inspection.roi)
    for light in ("normal", "weak"):
        series = json.loads((TRACE / light / "frames.json").read_bytes())
        for frame in series:
            name = f"{frame['frame']:02}.png"
            prepared, _, gain = inspection.prepare(imread_unicode(TRACE / light / name))
            assert (gain > 1) == (light == "weak")
            for i, variant in ((1, "M6nut"), (2, "M6washer"), (4, "M4nut"), (5, "M5washer")):
                boxes = boxes_in_cell(frame["final"], cells[i])
                if len(boxes) != 1:
                    reading = {method: {"status": "review", "note": "no unique saved detection"}
                               for method in ("threshold_outline", "radial_edge_fit")}
                else:
                    box = [boxes[0][k] for k in BOX_KEYS]
                    reading = measure_both(prepared, box, inspection.plane, variant.endswith("washer"))
                rows[f"step5_{light}_fixed_pose"][variant].append({"frame": name, "class_id": boxes[0]["class_id"] if boxes else None, **reading})

    summary = {}
    for condition, parts in rows.items():
        summary[condition] = {}
        for variant, records in sorted(parts.items()):
            summary[condition][variant] = {}
            for method in ("threshold_outline", "radial_edge_fit"):
                readings = [r[method] for r in records]
                accepted = [r["estimate_mm"] for r in readings if r["status"] == "ok"]
                all_estimates = [r["estimate_mm"] for r in readings if "estimate_mm" in r]
                info = {"observations": len(records), "stable": len(accepted),
                        "stable_range_mm": [min(accepted), max(accepted)] if accepted else None,
                        "range_including_review_mm": [min(all_estimates), max(all_estimates)] if all_estimates else None,
                        "review_reasons": dict(Counter(r["note"] for r in readings if r["status"] == "review"))}
                summary[condition][variant][method] = info
                if method == "radial_edge_fit":
                    print(condition, variant, info)
    out = ROOT / "runs/stage3_bench_verification/round_part_exterior_probe.json"
    gate_replay = washer_gate_replay(rows)
    print("Exploratory washer gate", gate_replay)
    out.write_text(json.dumps({"step3_boxes": str(ANNOTATIONS.relative_to(ROOT)), "step5_trace": str(TRACE.relative_to(ROOT)),
                               "summary": summary, "washer_gate_replay": gate_replay,
                               "measurements": rows}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
