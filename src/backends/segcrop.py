"""baseline2: white-background segmentation proposals + crop classifier.

Deliberately a different machine from baseline1. The detector there has to learn
what a part looks like in order to find one; here proposals come from a physical
fact -- the inspection board is white and every part is darker -- so a part the
model has never seen still produces a box. Only the classification of that box
is learned.

That split matters for the open-set requirement: an unfamiliar shape is still
proposed, and can then be rejected by class 0 or by the metric stage, instead of
being silently dropped.

The segmentation code is the same one the annotation pipeline uses, so an
operator's proposals and the baseline's proposals cannot diverge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .base import Backend, BackendResult, Detection

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from propose import drop_border, segment, split_touching, boxes  # noqa: E402

from ..cropping import classify_crops, load_crop_model  # noqa: E402


class SegCropBackend(Backend):
    model_id = "baseline2"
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
        self.weights = Path(config.get("crop_weights") or (models_dir / "baseline2_crop.pt"))
        if not self.weights.exists():
            raise NotImplementedError(
                f"baseline2 crop weights not found at {self.weights}. "
                "Train with train/train_crop.py. Use --model stub to exercise the pipeline."
            )

        import torch

        calib = config.get("calibration", {}) or {}
        self.px_per_mm = float(calib.get("px_per_mm", 6.25))
        inf = config.get("inference", {}) or {}
        self.min_area_mm2 = float(inf.get("min_area_mm2", 2.0))
        self.max_area_mm2 = float(inf.get("max_area_mm2", 1500.0))
        self.min_score = float(inf.get("crop_min_score", 0.0))
        self.flat = bool(inf.get("flat_field", True))
        self.border_mm = float(inf.get("border_margin_mm", 4.0))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.classes = load_crop_model(self.weights, self.device)

    def infer(self, image: np.ndarray, image_id: str, expected_counts: dict[int, int]) -> BackendResult:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = segment(gray, flat=self.flat)
        mask, _ = split_touching(mask)
        found = boxes(mask,
                      self.min_area_mm2 * self.px_per_mm ** 2,
                      self.max_area_mm2 * self.px_per_mm ** 2)
        found = drop_border(found, gray.shape, self.border_mm * self.px_per_mm)

        results = classify_crops(self.model, image, found, device=self.device)
        detections: list[Detection] = []
        for box, (cid, score) in zip(found, results):
            if score < self.min_score:
                continue
            x0, y0, x1, y1 = (float(v) for v in box[:4])
            detections.append(Detection(class_id=int(cid), xmin=x0, ymin=y0,
                                        xmax=x1, ymax=y1, score=round(float(score), 6)))
        return BackendResult(status="ok", detections=detections,
                             message=f"{len(found)} proposal(s)")

    def describe(self) -> dict:
        import hashlib

        return {
            "model_id": self.model_id,
            "method": "white-background segmentation proposals + ResNet18 crop classifier",
            "weights": str(self.weights),
            "weights_sha256": hashlib.sha256(self.weights.read_bytes()).hexdigest(),
            "preprocessing": ("grayscale -> flat-field correction -> threshold at the board level -> "
                              "watershed split of touching blobs -> native-scale 192px crop"),
            "px_per_mm": self.px_per_mm,
            "proposal_area_mm2": [self.min_area_mm2, self.max_area_mm2],
            "border_margin_mm": self.border_mm,
            "score_type": "softmax over classes 0-5, not a calibrated probability",
        }
