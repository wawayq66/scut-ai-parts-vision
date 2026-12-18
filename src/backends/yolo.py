"""baseline1: fine-tuned YOLO detector over class IDs 0-5.

The detector only answers "where and which". The decision rule, the counts and
the PASS/FAIL comparison all live in `src/decision.py` and `predict.py`, so this
class must not look at `expected_counts` -- a detector whose output moved with
the requested counts would make the whole evaluation circular.

Weights are frozen at ``models/baseline1.pt`` and the run records its checksum.
Thresholds come from the config and are chosen on validation only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .base import Backend, BackendResult, Detection


class YoloBackend(Backend):
    model_id = "baseline1"
    capability = {
        "objects": True,
        "counts": True,
        "any_expected_counts": True,
        "image_level": False,
    }

    def __init__(self, catalog: dict, config: dict):
        super().__init__(catalog=catalog, config=config)
        paths = config.get("paths", {}) or {}
        models_dir = Path(paths.get("models_dir", "models"))
        self.weights = Path(config.get("weights") or (models_dir / "baseline1.pt"))
        if not self.weights.exists():
            raise NotImplementedError(
                f"{self.model_id} weights not found at {self.weights}. "
                "Train with train/export_yolo.py + ultralytics, then copy best.pt there."
            )

        from ultralytics import YOLO

        self.model = YOLO(str(self.weights))
        inf = config.get("inference", {}) or {}
        self.conf = float(inf.get("conf_threshold", 0.25))
        self.iou = float(inf.get("iou_threshold", 0.50))
        self.imgsz = int(inf.get("imgsz", 1024))
        self.device = inf.get("device", 0)
        # A class trained on few, visually narrow examples over-fires on similar
        # target parts (M6 nuts -> hex_nut neighbours). Give the rejection class
        # its own threshold, selected on validation, so enabling rejection does
        # not turn into rejecting compliant parts.
        raw = inf.get("class_conf") or {}
        self.class_conf = {int(k): float(v) for k, v in raw.items()}
        self.checksum = hashlib.sha256(self.weights.read_bytes()).hexdigest()

    def infer(self, image: np.ndarray, image_id: str, expected_counts: dict[int, int]) -> BackendResult:
        # expected_counts is deliberately ignored: the detections must not depend
        # on what the caller asked for.
        h, w = image.shape[:2]
        results = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
            augment=False,
        )
        detections: list[Detection] = []
        if results:
            boxes = getattr(results[0], "boxes", None)
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                scores = boxes.conf.cpu().numpy()
                for (x0, y0, x1, y1), cid, score in zip(xyxy, classes, scores):
                    th = self.class_conf.get(int(cid), self.conf)
                    if float(score) < th:
                        continue
                    x0 = float(np.clip(x0, 0, w - 1))
                    x1 = float(np.clip(x1, 0, w - 1))
                    y0 = float(np.clip(y0, 0, h - 1))
                    y1 = float(np.clip(y1, 0, h - 1))
                    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
                        continue
                    detections.append(
                        Detection(
                            class_id=int(cid),
                            xmin=round(x0, 2), ymin=round(y0, 2),
                            xmax=round(x1, 2), ymax=round(y1, 2),
                            score=round(float(score), 6),
                        )
                    )
        return BackendResult(status="ok", detections=detections, message=f"{w}x{h}")

    def describe(self) -> dict:
        return {
            "model_id": self.model_id,
            "method": "YOLO detection, fine-tuned on the five target classes plus non_catalogue",
            "weights": str(self.weights),
            "weights_sha256": self.checksum,
            "preprocessing": f"letterbox resize to imgsz={self.imgsz}; boxes mapped back to original pixels",
            "conf_threshold": self.conf,
            "class_conf_overrides": self.class_conf,
            "iou_threshold": self.iou,
            "imgsz": self.imgsz,
            "score_type": "object score (class confidence), not a calibrated probability",
        }
