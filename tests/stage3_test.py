"""Focused regression checks for calibrated dimensions and abstention."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backends.base import BackendResult, Detection
from src.catalog import load_catalog
from src.h1_inspection import H1Inspection
from src.metric_calibration import Calibration, Plane, fit_grid
from src.part_measurement import Measurement, measure_part, verify_size


PIXELS_PER_MM = 10


def sample(distance, pixels_per_mm):
    return {"laser_mm": distance, "matrix": np.diag([1 / pixels_per_mm, 1 / pixels_per_mm, 1]).tolist(),
            "zone": [[5, 5], [394, 5], [394, 394], [5, 394]]}


def screw(center, angle, head, shank, diameter):
    tip = head + shank
    points = np.array([[0, -4], [head, -4], [head, -diameter / 2],
                       [tip - .4, -diameter / 2], [tip, -diameter / 2 + .4],
                       [tip, diameter / 2 - .4], [tip - .4, diameter / 2],
                       [head, diameter / 2], [head, 4], [0, 4]])
    points[:, 0] -= tip / 2
    theta = np.deg2rad(angle)
    matrix = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    return np.int32(np.rint((points @ matrix) * PIXELS_PER_MM + center))


def detection(image, cid):
    ys, xs = np.where(image[:, :, 0] < 100)
    return Detection(cid, float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), .95)


class Stage3Tests(unittest.TestCase):
    def setUp(self):
        entry = sample(200, PIXELS_PER_MM)
        self.plane = Plane((400, 400), entry, entry, 0)
        self.catalog = load_catalog(ROOT / "configs/class_catalog.yaml")

    def test_h1_rejects_clearly_overlong_screw_when_shoulder_is_unresolved(self):
        with (ROOT / "configs/stage3.yaml").open(encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)["measurement"]["h1"]
        inspection = H1Inspection({**settings, "calibration": ROOT / settings["calibration"]})
        frame = np.full((1024, 1280, 3), 230, np.uint8)
        det = Detection(1, 400, 480, 620, 540, .72)
        cases = [(36.30, None, 0, False), (32.0, None, 0, False), (31.99, None, 1, True),
                 (27.38, None, 1, False), (36.30, 24.33, 1, True), (30.0, 28.6, 0, False)]
        for overall, shank, class_id, review in cases:
            with self.subTest(overall=overall, shank=shank):
                with patch("src.h1_inspection.measure_edges",
                           return_value=Measurement("ok", {"overall_length": overall})), patch(
                               "src.h1_inspection.head_under_length", return_value=shank):
                    result = inspection.apply(frame, BackendResult(detections=[det]), 230, 1.0)
                self.assertEqual(result.detections[0].class_id, class_id)
                self.assertEqual(result.review_required, review)
                self.assertEqual(result.measurements[0]["model_class_id"], 1)
                self.assertEqual(result.measurements[0]["dimensions_mm"]["overall_length"], overall)

    def test_h1_checks_short_screw_lengths_and_merges_non_catalogue_duplicates(self):
        with (ROOT / "configs/stage3.yaml").open(encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)["measurement"]["h1"]
        inspection = H1Inspection({**settings, "calibration": ROOT / settings["calibration"]})
        frame = np.full((1024, 1280, 3), 230, np.uint8)
        thick = Detection(2, 535, 585, 614, 688, .28)
        noncat = Detection(0, 535, 585, 612, 687, .75)
        long = Detection(1, 535, 585, 614, 688, .75)
        cases = [([thick, noncat], 20.5, 0, False), ([thick], 20.5, 0, False),
                 ([noncat], 20.5, 0, False), ([long], 20.5, 0, False),
                 ([thick], 11.6, 2, False), ([thick], 15.0, 2, True), ([thick], 27.5, 2, True)]
        for detections, length, class_id, review in cases:
            with self.subTest(detections=detections, length=length):
                measured = Measurement("ok", {"overall_length": length, "head_width": 9.3})
                with patch("src.h1_inspection.measure_edges", return_value=measured), patch(
                        "src.h1_inspection.head_under_length", return_value=None):
                    result = inspection.apply(frame, BackendResult(detections=detections), 215, 1.0)
                self.assertEqual([det.class_id for det in result.detections], [class_id])
                self.assertEqual(result.review_required, review)
                self.assertEqual(result.measurements[0]["dimensions_mm"]["overall_length"], length)
        self.assertEqual(inspection.apply(frame, BackendResult(detections=[]), 215, 1.0).detections, [])

    def test_grid_and_height_limits(self):
        frame = np.full((400, 600, 3), 255, np.uint8)
        for row in range(7):
            for col in range(10):
                if (row + col) % 2 == 0:
                    x, y = 50 + col * 50, 25 + row * 50
                    frame[y:y + 50, x:x + 50] = 0
        fit = fit_grid(frame, 9, 6, 10, 200)
        self.assertLess(fit["grid_rms_mm"], 0.05)
        self.assertGreaterEqual(len(fit["zone"]), 4)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "laser.json"
            path.write_text(json.dumps({"version": 1, "image_size": [400, 400],
                                        "samples": [sample(200, 10), sample(205, 8)]}))
            calibration = Calibration(path)
            points = [[40, 40], [140, 40]]
            mm = calibration.at(202.5, (400, 400, 3)).points(points)
            self.assertAlmostEqual(mm[1, 0] - mm[0, 0], 11.25)
            for reading, shape in [(206, (400, 400, 3)), (200, (480, 640, 3))]:
                with self.assertRaises(ValueError):
                    calibration.at(reading, shape)

    def test_screw_various_rotations_and_wrong_length(self):
        for head, shank, diameter, expected in [(3, 10, 4, 3), (3, 10, 5, 2),
                                                (3, 25, 4, 1), (3, 30, 4, 0)]:
            for angle in (0, 29, 90, 143, 205, 320):
                with self.subTest(shank=shank, diameter=diameter, angle=angle):
                    image = np.full((400, 400, 3), 230, np.uint8)
                    cv2.fillPoly(image, [screw((200, 200), angle, head, shank, diameter)], (65, 65, 65))
                    result = measure_part(image, detection(image, 1), self.plane)
                    self.assertEqual(result.status, "ok", result.note)
                    for key, truth in [("head_length", head), ("shank_length", shank),
                                       ("shank_diameter", diameter)]:
                        self.assertAlmostEqual(result.dimensions[key], truth, delta=.24)
                    self.assertEqual(verify_size(1, result, self.catalog, .13), (expected, False))

    def test_washer_and_nut(self):
        for cid in (4, 5):
            image = np.full((400, 400, 3), 230, np.uint8)
            if cid == 5:
                cv2.circle(image, (200, 200), 50, (65, 65, 65), -1)
            else:
                theta = np.linspace(0, 2 * np.pi, 6, endpoint=False) + .32
                ring = np.column_stack((np.cos(theta), np.sin(theta))) * 35 / np.cos(np.pi / 6)
                cv2.fillPoly(image, [np.int32(np.rint(ring + 200))], (65, 65, 65))
            cv2.circle(image, (200, 200), 26 if cid == 5 else 20, (230, 230, 230), -1)
            result = measure_part(image, detection(image, cid), self.plane)
            self.assertEqual(result.status, "ok", result.note)
            key, truth = ("outer_diameter", 10) if cid == 5 else ("across_flats", 7)
            self.assertAlmostEqual(result.dimensions[key], truth, delta=.2)
            if cid == 5:
                self.assertAlmostEqual(result.dimensions["inner_diameter"], 5.2, delta=.22)

    def test_refuses_boundary_and_missing_hole(self):
        image = np.full((400, 400, 3), 230, np.uint8)
        cv2.circle(image, (200, 200), 50, (65, 65, 65), -1)
        result = measure_part(image, detection(image, 5), self.plane)
        self.assertEqual(result.status, "review")
        self.assertEqual(verify_size(5, result, self.catalog, .13), (5, True))
        image[:] = 230
        cv2.fillPoly(image, [screw((58, 180), 0, 3, 10, 4)], (65, 65, 65))
        self.assertEqual(measure_part(image, detection(image, 3), self.plane).status, "review")


if __name__ == "__main__":
    unittest.main()
