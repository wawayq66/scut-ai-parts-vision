"""Development-only head-width verification for the calibrated H1 bench."""

from __future__ import annotations

from dataclasses import replace
from statistics import median

import cv2
import numpy as np

from src.part_measurement import measure_edges
from .final import FinalBackend


# Bench caliper references and a provisional measurement band. The uncovered
# interval between the bands, or any disagreement between crops, goes to review.
HEAD_WIDTH_BANDS_MM = {2: (8.7, 9.9), 3: (7.3, 8.5)}
CROP_PADDING_PX = (6, 8, 10)
MAX_SPREAD_MM = 0.45
MIN_NORMAL_LIGHT_P90 = 200.0


class H1HeadWidthDevBackend(FinalBackend):
    model_id = "h1_head_width_dev"

    def __init__(self, catalog, config):
        super().__init__(catalog, config)
        if self.h1 is None:
            raise ValueError("Head-width verification requires the fifth-position profile")

    def infer(self, image, image_id, expected_counts, *, laser_mm=None):
        result = super().infer(image, image_id, expected_counts, laser_mm=laser_mm)
        return self.apply_head_width(image, result)

    def apply_head_width(self, image, result):
        if result.status != "ok" or result.measurements is None or not result.detections:
            return result
        if not any(det.class_id in HEAD_WIDTH_BANDS_MM for det in result.detections):
            return result
        x0, y0, x1, y1 = self.h1.roi
        roi = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        p90 = float(np.percentile(roi, 90))

        for index, det in enumerate(result.detections):
            if det.class_id not in HEAD_WIDTH_BANDS_MM:
                continue
            audit = result.measurements[index]
            if audit["review"]:
                audit["head_width_check"] = {"status": "review", "note": "Length already requires review"}
                continue
            if p90 < MIN_NORMAL_LIGHT_P90:
                audit["head_width_check"] = {"status": "review", "note": "Head-width check requires normal light"}
            else:
                audit["head_width_check"] = self.measure_head_width(image, det, audit)
            check = audit["head_width_check"]
            if check["status"] == "review":
                audit.update(status="review", review=True, note=check["note"])
                result.review_required = True
                continue
            audit["dimensions_mm"]["head_width"] = check["median_mm"]
            audit.update(final_class_id=check["class_id"], note=check["note"])
            result.detections[index] = replace(det, class_id=check["class_id"])
        return result

    def measure_head_width(self, image, det, audit):
        samples = []
        for pad in CROP_PADDING_PX:
            # The base implementation measures the 8 px crop first.
            if pad == 8:
                width = audit["dimensions_mm"].get("head_width")
            else:
                crop = (det.xmin - pad, det.ymin - pad, det.xmax + pad, det.ymax + pad)
                width = measure_edges(image, crop, self.h1.plane).dimensions.get("head_width")
            samples.append(width)
        result = {"samples_mm": samples, "status": "review"}
        if None in samples:
            return {**result, "note": "Head width unresolved in at least one crop"}
        spread = round(max(samples) - min(samples), 3)
        result.update(median_mm=round(median(samples), 3), spread_mm=spread)
        if spread > MAX_SPREAD_MM:
            return {**result, "note": "Head width varies across crops"}
        for cid, (lo, hi) in HEAD_WIDTH_BANDS_MM.items():
            if all(lo <= width <= hi for width in samples):
                note = "Head width supports a class change" if cid != det.class_id else "Head width confirms class"
                return {**result, "status": "ok", "class_id": cid, "note": note}
        return {**result, "note": "Head width outside the development bands"}

    def describe(self):
        return {**super().describe(), "head_width_dev": {
            "bands_mm": HEAD_WIDTH_BANDS_MM, "crop_padding_px": CROP_PADDING_PX,
            "max_spread_mm": MAX_SPREAD_MM, "min_normal_light_p90": MIN_NORMAL_LIGHT_P90,
        }}
