"""Three-height development adapter for the frozen detection pipeline."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.backends.h1_head_width_dev import H1HeadWidthDevBackend, MIN_NORMAL_LIGHT_P90
from src.backends.yolo import YoloBackend
from src.metric_calibration import Plane


ROOT = Path(__file__).resolve().parents[1]
PROFILES_PATH = ROOT / "calib/stage3_steps/height_profiles.json"
BOARD_PATH = ROOT / "calib/aruco_board_h0.json"
BOARD_MAX_RESIDUAL_MM = 1.0
FOCUS_MIN_RATIO = 0.80
FOCUS_MIN_LIGHT_P90 = 180


@dataclass(frozen=True)
class BenchProfile:
    step: int
    name: str
    roi: tuple
    plane: Plane
    calibration_image: Path
    calibration_sha256: str
    printed_spans_mm: tuple


def load_profiles(path=PROFILES_PATH):
    data = json.loads(Path(path).read_bytes())
    profiles = {}
    for item in data["profiles"]:
        raw = (ROOT / item["calibration"]).read_bytes()
        doc = json.loads(raw)
        step = item["mechanical_step"]
        roi = tuple(item["roi_xyxy_px"])
        size = tuple(data["image_size"])
        # The marker hull can be smaller than the printed calibration board.
        # Prefer the board-outline coverage region when the calibration saved it.
        zone = doc.get("coverage_region_px") or doc["fit_region_hull_px"]
        sample = {"matrix": doc["homography_px_to_mm"], "zone": zone}
        plane = Plane(size, sample, sample, 0)
        left, top, right, bottom = roi
        expected_corners = [(left, top), (right-1, top), (right-1, bottom-1), (left, bottom-1)]
        if (doc["conditions"]["step"] != step or tuple(doc["image_size"]) != size or
                not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]) or
                not plane.covers(expected_corners)):
            raise ValueError(f"Invalid archived geometry for step {step}")
        profiles[step] = BenchProfile(step, item["rig_setting"], roi, plane,
                                      ROOT / item["image"], hashlib.sha256(raw).hexdigest(),
                                      tuple(doc["printed_spans_mm"] or (140.0, 100.0)))
    if set(profiles) not in ({3, 5, 7}, {3, 5, 7, 12}):
        raise ValueError("Expected the calibrated third, fifth and seventh positions")
    return profiles


def inspection_for_profile(template, profile):
    if template.roi == profile.roi and template.calibration_sha == profile.calibration_sha256:
        return template
    inspection = copy(template)
    inspection.roi = profile.roi
    inspection.plane = profile.plane
    inspection.calibration_sha = profile.calibration_sha256
    x0, y0, x1, y1 = profile.roi
    width, height = profile.plane.image_size
    outer = (max(0, x0-32), max(0, y0-32), min(width, x1+32), min(height, y1+32))
    left, top, right, bottom = outer
    yy, xx = np.mgrid[top:bottom, left:right]
    dx = np.maximum(np.maximum(x0-xx, xx-(x1-1)), 0)
    dy = np.maximum(np.maximum(y0-yy, yy-(y1-1)), 0)
    inspection.outer = outer
    inspection.blend = np.maximum(0, 1-np.maximum(dx, dy)/32).astype(np.float32)
    return inspection


class BenchFinal:
    def __init__(self, catalog, config, profiles):
        self.backend = H1HeadWidthDevBackend(catalog, config)
        self.model = self.backend.model
        self.inspections = {step: inspection_for_profile(self.backend.h1, profile)
                            for step, profile in profiles.items()}
        # Keep the historical default for step 5, but tolerate profile sets
        # that only calibrate other mechanical positions.
        self.backend.h1 = self.inspections.get(5) or next(iter(self.inspections.values()))

    def infer(self, image, image_id, expected_counts, *, laser_mm=None):
        step, head_width = laser_mm if laser_mm is not None else (5, False)
        inspection = self.inspections[step]
        prepared, p90, gain = inspection.prepare(image)
        raw = YoloBackend.infer(self.backend, prepared, image_id, expected_counts)
        result = inspection.apply(prepared, raw, p90, gain)
        result.message = result.message.replace("H1 ROI", f"Step {step} ROI", 1)
        result.message += " | WEAK" if p90 < inspection.dark_p90 else " | NORMAL"
        return self.finish(result, image, prepared, p90, step, head_width)

    def finish(self, result, image, prepared, p90, step, head_width):
        if head_width and step == 5 and p90 >= MIN_NORMAL_LIGHT_P90:
            return self.backend.apply_head_width(image, result)
        if head_width:
            result.message += " | head width inactive"
        return result


class BoardCheck:
    """Compare an ArUco target with the selected archived plane and focus reference."""

    def __init__(self, profiles):
        board = json.loads(BOARD_PATH.read_bytes())
        self.world = {m["id"]: np.asarray(m["corners_mm"], dtype=float) for m in board["markers"]}
        self.nominal_spans = np.asarray(board["span_reference_mm"])
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board["dictionary"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.focus_reference = {}
        for step, profile in profiles.items():
            image = cv2.imread(str(profile.calibration_image))
            if image is None:
                raise OSError(f"Missing calibration reference: {profile.calibration_image}")
            _, score = self.read_markers(image)
            if not score:
                raise ValueError(f"Cannot reproduce the focus reference for step {step}")
            self.focus_reference[step] = score

    def read_markers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}, None
        markers = {int(i): corners[j].reshape(4, 2) for j, i in enumerate(ids.ravel())
                   if int(i) in self.world}
        scores = []
        for marker in markers.values():
            for x, y in np.rint(marker).astype(int):
                patch = gray[max(0,y-10):y+11, max(0,x-10):x+11]
                if patch.shape != (21, 21) or patch.std() < 12:
                    continue
                scores.append(cv2.Laplacian(patch, cv2.CV_32F).var()/patch.var())
        return markers, float(np.median(scores)) if scores else None

    def inspect(self, frame, profile):
        markers, focus = self.read_markers(frame)
        x0, y0, x1, y1 = profile.roi
        gray = cv2.cvtColor(frame[y0:y1:3,x0:x1:3], cv2.COLOR_BGR2GRAY)
        p90 = float(np.percentile(gray, 90))
        result = {"markers": len(markers), "p90": p90, "focus_ratio": None,
                  "plane_residual_mm": None, "ready": False}
        if len(markers) < 6 or focus is None:
            return result
        pixels = np.vstack(list(markers.values()))
        mapped = profile.plane.points(pixels)
        targets = np.vstack([self.world[i] for i in markers]) * (
            np.asarray(profile.printed_spans_mm)/self.nominal_spans)
        mapped -= mapped.mean(axis=0)
        targets -= targets.mean(axis=0)
        u, _, vt = np.linalg.svd(targets.T @ mapped)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            return result
        # A rigid alignment allows the board to be moved or turned, but a
        # wrong scale or perspective remains visible in the corner residuals.
        residual = float(np.max(np.linalg.norm(targets @ rotation - mapped, axis=1)))
        ratio = focus / self.focus_reference[profile.step]
        return {**result, "focus_ratio": round(ratio, 3), "plane_residual_mm": round(residual, 3),
                "ready": residual <= BOARD_MAX_RESIDUAL_MM and ratio >= FOCUS_MIN_RATIO and p90 >= FOCUS_MIN_LIGHT_P90}
