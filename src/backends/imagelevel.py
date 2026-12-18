"""baseline3: frozen pretrained CNN features + linear classifier (image level).

This model cannot count and cannot say which part is where. It answers one
question -- "does this image contain exactly the requested parts?" -- for one
fixed expected-count vector chosen before training. Any other vector must come
back as `unsupported_counts` with a null label and a null score. Inventing a
PASS/FAIL here would be the single easiest way to make the comparison between
baselines dishonest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Backend, BackendResult
from ..imagefeatures import build_backbone, extract

CLASSES = ("PASS", "FAIL")


class ImageLevelBackend(Backend):
    model_id = "baseline3"
    capability = {
        "objects": False,
        "counts": False,
        "any_expected_counts": False,
        "image_level": True,
    }

    def __init__(self, catalog: dict, config: dict):
        super().__init__(catalog=catalog, config=config)
        paths = config.get("paths", {}) or {}
        models_dir = Path(paths.get("models_dir", "models"))
        self.weights = Path(config.get("imagelevel_weights") or (models_dir / "baseline3.npz"))
        if not self.weights.exists():
            raise NotImplementedError(
                f"baseline3 weights not found at {self.weights}. "
                "Train with train/train_imagelevel.py. Use --model stub to exercise the pipeline."
            )

        blob = np.load(str(self.weights))
        self.coef = blob["coef"].astype(np.float32)
        self.intercept = blob["intercept"].astype(np.float32)
        self.mean = blob["mean"].astype(np.float32)
        self.scale = blob["scale"].astype(np.float32)
        # Order is [class 1, class 2, class 3, class 4, class 5].
        self.supported = [int(v) for v in blob["supported_counts"]]
        self.supported_counts = {i + 1: v for i, v in enumerate(self.supported)}
        # sklearn keeps one coefficient row for a binary problem and predicts
        # the positive class through a sigmoid; record which label that is.
        self.classes = [int(c) for c in blob["classes"]] if "classes" in blob else [0, 1]

        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.backbone = build_backbone(self.device)

    def supports_counts(self, expected_counts: dict[int, int]) -> bool:
        return all(int(expected_counts.get(c, 0)) == self.supported_counts[c] for c in range(1, 6))

    def infer(self, image: np.ndarray, image_id: str, expected_counts: dict[int, int]) -> BackendResult:
        if not self.supports_counts(expected_counts):
            return BackendResult(
                status="unsupported_counts",
                detections=None,
                image_label=None,
                image_score=None,
                score_type="null",
                non_catalogue_count=None,
                message=(f"baseline3 supports only {self.supported_counts}; "
                         f"got { {c: int(expected_counts.get(c, 0)) for c in range(1, 6)} }"),
            )

        feats = extract(self.backbone, [image], device=self.device)
        z = (feats - self.mean) / self.scale
        scores = (z @ self.coef.T + self.intercept).ravel()
        if self.coef.shape[0] == 1:
            # binary head: scores[0] pushes toward self.classes[1]
            p_second = 1.0 / (1.0 + np.exp(-np.clip(float(scores[0]), -60.0, 60.0)))
            prob_pass = p_second if self.classes[1] == 1 else 1.0 - p_second
        else:
            e = np.exp(scores - scores.max())
            prob_pass = float(e[self.classes.index(1)] / e.sum())
        label = CLASSES[0] if prob_pass >= 0.5 else CLASSES[1]
        return BackendResult(
            status="ok",
            detections=None,
            image_label=label,
            image_score=round(prob_pass, 6),
            score_type="probability of PASS from a linear head (uncalibrated)",
            non_catalogue_count=None,
            message=f"fixed counts {self.supported_counts}",
        )

    def describe(self) -> dict:
        import hashlib

        return {
            "model_id": self.model_id,
            "method": "frozen ResNet18 features + logistic regression on the whole image",
            "weights": str(self.weights),
            "weights_sha256": hashlib.sha256(self.weights.read_bytes()).hexdigest(),
            "supported_expected_counts": self.supported_counts,
            "preprocessing": "resize to 384x384, ImageNet normalisation",
            "score_type": "probability of PASS (uncalibrated); null for unsupported counts",
        }
