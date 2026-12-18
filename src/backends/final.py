"""Stage 3 detector with optional plane measurement and size verification."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from src.h1_inspection import H1Inspection
from src.metric_calibration import Calibration
from src.part_measurement import Measurement, measure_part, verify_size

from .yolo import YoloBackend


class FinalBackend(YoloBackend):
    model_id = "final"

    def __init__(self, catalog, config):
        self.metric_config = config.get("measurement") or {}
        h1_settings = self.metric_config.get("h1")
        self.h1 = H1Inspection(h1_settings) if h1_settings else None
        calibration_file = self.metric_config.get("file")
        self.calibration = Calibration(calibration_file) if calibration_file else None
        self.default_laser_mm = self.metric_config.get("laser_mm")
        manifest = self.metric_config.get("heights_file")
        self.heights = json.loads(Path(manifest).read_text(encoding="utf-8")) if manifest else {}
        self.verify = bool(self.metric_config.get("verify", False))
        self.error_mm = float(self.metric_config.get("validated_error_mm", 0))
        if self.verify and (self.calibration is None or not math.isfinite(self.error_mm) or self.error_mm <= 0):
            raise ValueError("size verification requires calibration and positive validated_error_mm")
        models_dir = Path((config.get("paths") or {}).get("models_dir", "models"))
        weights = self.metric_config.get("weights") or config.get("weights") or (models_dir / "final.pt")
        active_config = {**config, "weights": str(weights)}
        if self.h1:
            active_config["inference"] = {**(config.get("inference") or {}),
                                          "class_conf": self.metric_config.get("class_conf", {})}
        super().__init__(catalog, active_config)

    def infer(self, image, image_id, expected_counts, *, laser_mm=None):
        if self.h1:
            prepared, p90, gain = self.h1.prepare(image)
            result = super().infer(prepared, image_id, expected_counts)
            return self.h1.apply(prepared, result, p90, gain)
        result = super().infer(image, image_id, expected_counts)
        if self.calibration is None:
            return result
        if laser_mm is None:
            laser_mm = self.heights.get(image_id, self.default_laser_mm)
        plane, reason = None, ""
        if laser_mm is None:
            reason = "enter laser reading"
        else:
            try:
                plane = self.calibration.at(float(laser_mm), image.shape)
            except (TypeError, ValueError) as exc:
                reason = str(exc)
        result.measurements = []
        result.message = reason or f"Laser {float(laser_mm):g} mm"
        if self.verify and plane is None:
            result.review_required = True
        for i, det in enumerate(result.detections):
            measure = (measure_part(image, det, plane) if plane is not None
                       else Measurement("unavailable", note=reason))
            final_id, review = verify_size(det.class_id, measure, self.catalog, self.error_mm) if self.verify else (det.class_id, False)
            result.measurements.append({
                "model_class_id": det.class_id,
                "final_class_id": final_id,
                "laser_mm": laser_mm,
                "status": measure.status,
                "review": review,
                "note": measure.note,
                "dimensions_mm": measure.dimensions,
                "threshold_spread_mm": measure.spread_mm,
            })
            if final_id != det.class_id:
                result.detections[i] = replace(det, class_id=final_id)
            result.review_required |= review
        return result

    def describe(self):
        details = super().describe()
        details["measurement"] = {
            **self.metric_config,
            "enabled": self.h1 is not None or self.calibration is not None,
            "score_source": "YOLO score for model_class_id before geometry",
            "calibration_sha256": hashlib.sha256(self.calibration.path.read_bytes()).hexdigest()
            if self.calibration else None,
        }
        if self.h1:
            details["measurement"]["h1"] = self.h1.describe()
        return details
