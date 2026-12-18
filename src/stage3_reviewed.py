"""Real-time inspection with the same size checks at every calibrated height."""

from copy import copy
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from src.backends.base import BackendResult
from src.backends.h1_head_width_dev import HEAD_WIDTH_BANDS_MM
from src.round_part_edges import fit_outer_edge
from src.stage3_bench import BenchFinal
from tools.propose import segment


WASHER_ID = 5
NON_CATALOGUE_ID = 0
# Midpoint of the measured standard and oversized washer development ranges.
WASHER_UPPER_CUT_MM = 11.2395


@dataclass
class ReviewedResult(BackendResult):
    prepared_frame: np.ndarray | None = None
    uncovered_foreground: list[dict] = field(default_factory=list)


def local_pixel_size(plane, detection):
    """Use the less precise local image axis as the boundary margin in mm."""
    x = (detection.xmin + detection.xmax) / 2
    y = (detection.ymin + detection.ymax) / 2
    points = plane.points([(x, y), (x+1, y), (x, y+1)])
    return float(max(np.linalg.norm(points[1:] - points[0], axis=1)))


def request_review(result, audit, reason):
    audit.update(status="review", review=True, note=reason)
    result.review_required = True


def uncovered_foreground(frame, inspection, detections, min_area_mm2):
    x0, y0, x1, y1 = inspection.roi
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(segment(gray, flat=True), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    unmatched = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Long bands of side shadow reach both opposite borders of the ROI.
        # A supported part is placed inside that area with its outline visible.
        if (x == 0 and w == gray.shape[1]) or (y == 0 and h == gray.shape[0]):
            continue
        left, top, right, bottom = x+x0, y+y0, x+x0+w, y+y0+h
        area_px = w*h
        detection_covers = any(
            max(0, min(right, d.xmax+4) - max(left, d.xmin-4))
            * max(0, min(bottom, d.ymax+4) - max(top, d.ymin-4)) >= 0.5*area_px
            for d in detections
        )
        if detection_covers:
            continue
        points_mm = inspection.plane.points(contour[:, 0] + [x0, y0]).astype(np.float32)
        area_mm2 = cv2.contourArea(points_mm)
        if area_mm2 >= min_area_mm2:
            unmatched.append({"box": (left, top, right, bottom), "area_mm2": round(area_mm2, 2)})
    return unmatched


class ReviewedBench(BenchFinal):
    """Judge measurements per object on the very frame used by YOLO."""

    def __init__(self, catalog, config, profiles):
        super().__init__(catalog, config, profiles)
        inference = config["inference"]
        self.min_foreground_mm2 = float(inference.get("uncovered_min_area_mm2",
                                                      inference.get("min_area_mm2", 15.0)))
        self.width_reviewers = {}
        for step, inspection in self.inspections.items():
            # Reuse the established three-crop width estimator with this
            # position's plane. The shallow copy shares the detector weights.
            reviewer = copy(self.backend)
            reviewer.h1 = inspection
            self.width_reviewers[step] = reviewer

    def check_head_width(self, result, index, prepared, step):
        detection = result.detections[index]
        audit = result.measurements[index]
        reviewer = self.width_reviewers[step]
        check = reviewer.measure_head_width(prepared, detection, audit)
        audit["head_width_check"] = check
        if audit["review"]:
            return
        if check["status"] != "ok":
            request_review(result, audit, check["note"])
            return
        audit["dimensions_mm"]["head_width"] = check["median_mm"]
        class_id = check["class_id"]
        if class_id != detection.class_id:
            margin = local_pixel_size(reviewer.h1.plane, detection)
            lo, hi = HEAD_WIDTH_BANDS_MM[class_id]
            check["change_margin_mm"] = round(margin, 3)
            if min(check["samples_mm"]) < lo + margin or max(check["samples_mm"]) > hi - margin:
                reason = "Head width near a class boundary"
                check.update(status="review", note=reason)
                request_review(result, audit, reason)
                return
            result.detections[index] = replace(detection, class_id=class_id)
        audit.update(final_class_id=class_id, note=check["note"])

    def check_washer(self, result, index, prepared, plane):
        detection = result.detections[index]
        audit = result.measurements[index]
        box = (detection.xmin, detection.ymin, detection.xmax, detection.ymax)
        fit = fit_outer_edge(prepared, box, plane, washer=True)
        audit["washer_outer_diameter_check"] = fit
        if fit["status"] != "ok":
            request_review(result, audit, fit["note"])
            return
        diameter = fit["estimate_mm"]
        audit["dimensions_mm"]["outer_diameter"] = diameter
        audit["status"] = "ok"
        if diameter >= WASHER_UPPER_CUT_MM:
            audit.update(final_class_id=NON_CATALOGUE_ID,
                         note=f"Washer OD {diameter:.2f} >= {WASHER_UPPER_CUT_MM:.2f} mm")
            result.detections[index] = replace(detection, class_id=NON_CATALOGUE_ID)

    def finish(self, result, image, prepared, p90, step, head_width):
        inspection = self.inspections[step]
        for index, detection in enumerate(result.detections):
            if head_width and detection.class_id in HEAD_WIDTH_BANDS_MM:
                self.check_head_width(result, index, prepared, step)
            elif detection.class_id == WASHER_ID:
                self.check_washer(result, index, prepared, inspection.plane)
        unmatched = uncovered_foreground(prepared, inspection, result.detections, self.min_foreground_mm2)
        if unmatched:
            result.review_required = True
            result.message += f" | {len(unmatched)} uncovered contour(s)"
        return ReviewedResult(**vars(result), prepared_frame=prepared, uncovered_foreground=unmatched)
