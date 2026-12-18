"""Height-indexed image-to-plane calibration for a fixed overhead rig."""

from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Plane:
    image_size: tuple[int, int]
    first: dict
    second: dict
    fraction: float

    def points(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        a = cv2.perspectiveTransform(pixels, np.asarray(self.first["matrix"]))[:, 0]
        b = cv2.perspectiveTransform(pixels, np.asarray(self.second["matrix"]))[:, 0]
        return a + self.fraction * (b - a)

    def covers(self, pixels) -> bool:
        return all(
            cv2.pointPolygonTest(np.asarray(sample["zone"], np.float32), tuple(map(float, point)), False) >= 0
            for sample in (self.first, self.second)
            for point in pixels
        )


class Calibration:
    def __init__(self, path):
        self.path = Path(path)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.image_size = tuple(doc["image_size"])
        self.samples = sorted(doc["samples"], key=lambda sample: sample["laser_mm"])
        self.heights = [float(sample["laser_mm"]) for sample in self.samples]
        if (doc.get("version") != 1 or len(self.image_size) != 2 or min(self.image_size) <= 0
                or not self.heights or not np.isfinite(self.heights).all()
                or min(self.heights) <= 0 or len(set(self.heights)) != len(self.heights)):
            raise ValueError("invalid calibration file")
        for sample in self.samples:
            matrix, zone = np.asarray(sample["matrix"]), np.asarray(sample["zone"])
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or np.linalg.matrix_rank(matrix) != 3 or zone.shape != (4, 2)
                    or not np.isfinite(zone).all() or not cv2.isContourConvex(zone.astype(np.float32))):
                raise ValueError("invalid calibration matrix or zone")

    def at(self, laser_mm: float, shape) -> Plane:
        if tuple(shape[1::-1]) != self.image_size:
            raise ValueError(f"calibration expects {self.image_size[0]}x{self.image_size[1]}")
        if not np.isfinite(laser_mm) or not self.heights[0] <= laser_mm <= self.heights[-1]:
            raise ValueError(f"laser outside {self.heights[0]:g}..{self.heights[-1]:g} mm")
        i = bisect_left(self.heights, laser_mm)
        if self.heights[i] == laser_mm:
            sample = self.samples[i]
            return Plane(self.image_size, sample, sample, 0)
        if self.heights[i] - self.heights[i - 1] > 8:
            raise ValueError("missing adjacent 5 mm calibration setting")
        fraction = (laser_mm - self.heights[i - 1]) / (self.heights[i] - self.heights[i - 1])
        return Plane(self.image_size, self.samples[i - 1], self.samples[i], fraction)


def fit_grid(frame, columns, rows, pitch_mm, laser_mm):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
    if not found:
        raise ValueError(f"could not find the {columns}x{rows} inner corners")
    pixels = corners.reshape(-1, 2)
    metric = np.mgrid[:columns, :rows].T.reshape(-1, 2).astype(np.float64) * pitch_mm
    # Board axes are consistent even if the symmetric board detector starts
    # from the opposite corner. Keep the board fixed across height samples.
    if pixels[0].sum() > pixels[-1].sum():
        pixels = pixels[::-1].copy()
    matrix, _ = cv2.findHomography(pixels, metric, 0)
    if matrix is None:
        raise ValueError("could not fit a plane")
    projected = cv2.perspectiveTransform(pixels[:, None].astype(np.float64), matrix)[:, 0]
    errors = np.linalg.norm(projected - metric, axis=1)
    return {
        "laser_mm": laser_mm,
        "matrix": matrix.tolist(),
        "zone": pixels[[0, columns - 1, -1, -columns]].tolist(),
        "grid_rms_mm": float(np.sqrt(np.mean(errors ** 2))),
        "grid_max_mm": float(errors.max()),
    }
