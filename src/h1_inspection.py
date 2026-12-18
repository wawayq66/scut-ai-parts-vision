"""Image preparation and geometric checks for the calibrated fifth position."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.metric_calibration import Plane
from src.part_measurement import Unmeasurable, cross_sections, measure_edges


SCREW_IDS = (1, 2, 3)


def overlap(a, b):
    common = max(0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin)) * max(
        0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin))
    area = (a.xmax - a.xmin) * (a.ymax - a.ymin) + (b.xmax - b.xmin) * (b.ymax - b.ymin)
    return common / (area - common) if area > common else 0.0


def head_under_length(gray, centre, threshold, origin, plane):
    mask = cv2.morphologyEx(np.uint8(gray < threshold) * 255,
                            cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if cv2.contourArea(c) > 40 and
                  cv2.pointPolygonTest(c, centre, True) > -7]
    if len(candidates) != 1:
        return None
    contour = candidates[0][:, 0]
    if np.any(contour == 0) or np.any(contour == np.asarray(gray.shape[::-1]) - 1):
        return None
    pixels = contour + origin
    if not plane.covers(pixels):
        return None
    outline = plane.points(pixels)
    axis = np.linalg.svd(outline - outline.mean(axis=0), full_matrices=False)[2][0]
    try:
        length, step, _, lo, hi = cross_sections(outline, axis)
    except Unmeasurable:
        return None
    widths = hi - lo
    if np.percentile(widths[:32], 85) < np.percentile(widths[-32:], 85):
        widths = widths[::-1]
    shaft = np.percentile(widths[53:93], 70)
    head = np.percentile(widths[3:33], 85)
    broad = np.flatnonzero(widths[:46] > shaft + 0.45 * (head - shaft))
    if len(broad) < 3 or broad[-1] >= 42 or head <= 1.2 * shaft:
        return None
    shoulder = (broad[-1] + 1) * step
    return round(length - shoulder, 3) if 1.0 <= shoulder <= 5.0 else None


class H1Inspection:
    """Apply the H1 development settings without changing detector coordinates."""

    def __init__(self, settings):
        self.settings = settings
        self.path = Path(settings["calibration"])
        raw = self.path.read_bytes()
        data = json.loads(raw)
        if data["conditions"]["step"] != 5:
            raise ValueError("H1 requires the fifth-position ArUco calibration")
        self.calibration_sha = hashlib.sha256(raw).hexdigest()
        sample = {"matrix": data["homography_px_to_mm"], "zone": data["fit_region_hull_px"]}
        self.plane = Plane(tuple(data["image_size"]), sample, sample, 0)
        self.roi = tuple(data["recommended_roi_xyxy_px"])
        self.dark_p90 = float(settings["dark_p90"])
        self.target_p90 = float(settings["target_p90"])
        self.max_gain = float(settings["max_gain"])
        self.duplicate_iou = float(settings["duplicate_iou"])
        self.head_under_limit = float(settings["head_under_limit_mm"])
        self.overall_limit = float(settings["overall_limit_mm"])
        total_only = settings.get("overall_only_reject_mm")
        self.overall_only_reject = float(total_only) if total_only is not None else math.inf
        if total_only is not None and (not math.isfinite(self.overall_only_reject)
                                       or self.overall_only_reject < self.overall_limit):
            raise ValueError("Total-length-only rejection threshold must be at least the joint threshold")
        self.short_review = float(settings["short_overall_review_mm"])
        self.short_reject = float(settings["short_overall_reject_mm"])
        self.long_min_overall = float(settings["long_min_overall_mm"])
        if not 0 < self.short_review < self.short_reject < self.long_min_overall < self.overall_limit:
            raise ValueError("Short-screw length thresholds must precede the long-screw thresholds")

        # One scalar gain in the ROI, fading smoothly into the unchanged
        # surroundings so that preprocessing doesn't produce a sharp edge.
        x0, y0, x1, y1 = self.roi
        width, height = self.plane.image_size
        self.outer = (max(0, x0 - 32), max(0, y0 - 32), min(width, x1 + 32), min(height, y1 + 32))
        left, top, right, bottom = self.outer
        yy, xx = np.mgrid[top:bottom, left:right]
        dx = np.maximum(np.maximum(x0 - xx, xx - (x1 - 1)), 0)
        dy = np.maximum(np.maximum(y0 - yy, yy - (y1 - 1)), 0)
        self.blend = np.maximum(0, 1 - np.maximum(dx, dy) / 32).astype(np.float32)

    def prepare(self, frame):
        if frame.shape != (*self.plane.image_size[::-1], 3):
            raise ValueError(f"H1 expects a {self.plane.image_size[0]}x{self.plane.image_size[1]} color frame")
        x0, y0, x1, y1 = self.roi
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        p90 = float(np.percentile(gray, 90))
        if p90 >= self.dark_p90:
            return frame, p90, 1.0
        gain = min(self.max_gain, self.target_p90 / max(1.0, p90))
        left, top, right, bottom = self.outer
        region = frame[top:bottom, left:right]
        scale = 1 + self.blend * (gain - 1)
        bright = frame.copy()
        bright[top:bottom, left:right] = np.clip(
            np.rint(region.astype(np.float32) * scale[:, :, None]), 0, 255).astype(np.uint8)
        return bright, p90, gain

    def apply(self, frame, result, p90, gain):
        x0, y0, x1, y1 = self.roi
        groups = []
        for det in sorted(result.detections, key=lambda item: -item.score):
            if not (x0 <= (det.xmin + det.xmax) / 2 < x1 and
                    y0 <= (det.ymin + det.ymax) / 2 < y1):
                continue
            for group in groups:
                anchor = group[0]
                classes = {det.class_id, anchor.class_id}
                if (0 in classes or classes.issubset(SCREW_IDS)) and overlap(det, anchor) >= self.duplicate_iou:
                    group.append(det)
                    break
            else:
                groups.append([det])

        merged = sum(len(group) - 1 for group in groups)
        result.detections, result.measurements = [], []
        for group in groups:
            det = group[0]
            audit = {
                "model_class_id": det.class_id,
                "final_class_id": det.class_id,
                "status": "not_applicable", "review": False,
                "note": "", "dimensions_mm": {}, "threshold_spread_mm": {},
            }
            if len(group) > 1:
                audit["merged_model_classes"] = [d.class_id for d in group]
            screw = next((d for d in group if d.class_id in SCREW_IDS), None)
            if screw is not None:
                audit.update(self.check_screw(frame, screw))
                if det.class_id == 0:
                    audit["final_class_id"] = 0
                result.review_required |= audit["review"]
            elif det.class_id == 0 and len(group) == 1:
                # A solitary non-catalogue box may still be a screw. Report
                # projected dimensions for clearly elongated parts as evidence.
                edge = self.screw_edges(frame, det)
                width = edge.dimensions.get("head_width", 0)
                if width > 0 and edge.dimensions["overall_length"] >= 1.65 * width:
                    audit.update(status="ok", dimensions_mm=edge.dimensions,
                                 note="Projected length of elongated non-catalogue part")
            result.detections.append(replace(det, class_id=audit["final_class_id"]))
            result.measurements.append(audit)
        result.message = f"H1 ROI P90 {p90:.0f} | gain {gain:.2f}x | merged {merged}"
        return result

    def screw_edges(self, frame, det):
        return measure_edges(frame, (det.xmin - 8, det.ymin - 8, det.xmax + 8, det.ymax + 8), self.plane)

    def check_screw(self, frame, det):
        x, y, r, b = det.xmin, det.ymin, det.xmax, det.ymax
        edge = self.screw_edges(frame, det)
        dims = dict(edge.dimensions)
        origin = np.array((max(0, int(x) - 15), max(0, int(y) - 15)))
        crop = frame[origin[1]:math.ceil(b) + 15, origin[0]:math.ceil(r) + 15]
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0.65)
        centre = float((x + r) / 2 - origin[0]), float((y + b) / 2 - origin[1])
        level = np.percentile(gray, 88)
        samples = [head_under_length(gray, centre, fraction * level, origin, self.plane)
                   for fraction in (0.62, 0.69)]
        if None not in samples and np.ptp(samples) <= 1.0:
            dims["shank_length"] = round(float(np.median(samples)), 3)

        overall = dims.get("overall_length")
        shank = dims.get("shank_length")
        if overall is not None and self.short_reject <= overall < self.long_min_overall:
            cid, status, note = 0, "ok", "Total length between standard short and long screws"
        elif det.class_id == 1:
            cid, status, note = self.check_long_lengths(overall, shank)
        elif overall is None:
            cid, status, note = det.class_id, "unmeasured", edge.note
        elif overall >= self.overall_only_reject:
            cid, status, note = 0, "ok", f"Overall length >= {self.overall_only_reject:g} mm"
        elif overall >= self.short_review:
            cid, status, note = det.class_id, "suspect", "Short-screw length requires a manual check"
        else:
            cid, status, note = det.class_id, "ok", "Total length consistent with a short screw"
        return dict(final_class_id=cid, status=status, review=status == "suspect", note=note,
                    dimensions_mm=dims, threshold_spread_mm={
                        "shank_length": round(float(np.ptp(samples)), 3)
                    } if None not in samples else {})

    def check_long_lengths(self, overall, shank):
        long_shank = shank is not None and shank > self.head_under_limit
        long_overall = overall is not None and overall >= self.overall_limit
        if long_shank and long_overall:
            return 0, "ok", "Head-under and overall lengths exceed M4x25 limits"
        if shank is None and overall is not None and overall >= self.overall_only_reject:
            return 0, "ok", f"Overall length >= {self.overall_only_reject:g} mm"
        too_short = overall is not None and overall < self.long_min_overall
        if long_shank or long_overall or too_short or (overall is None and shank is None):
            return 1, "suspect", "Long screw requires a manual check"
        if shank is None:
            return 1, "overall_only", "Shoulder unresolved; overall length available"
        return 1, "ok", "Lengths within the long-screw limits"

    def describe(self):
        return {**self.settings, "step": 5, "roi_xyxy_px": self.roi,
                "calibration_sha256": self.calibration_sha}
