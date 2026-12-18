"""Internal smoke-test backend.

Returns no detections so the I/O, decision rule and writers can be exercised
before any model is trained. Never submit this as a baseline.
"""

from __future__ import annotations

from .base import Backend, BackendResult


class StubBackend(Backend):
    model_id = "stub"
    capability = {
        "objects": True,
        "counts": True,
        "any_expected_counts": True,
        "image_level": False,
    }

    def infer(self, image, image_id: str, expected_counts: dict[int, int]) -> BackendResult:
        h, w = image.shape[:2]
        return BackendResult(
            status="ok",
            detections=[],
            message=f"stub: {w}x{h}",
        )

    def describe(self) -> dict:
        return {
            "model_id": self.model_id,
            "method": "none (stub for interface testing)",
            "weights": None,
            "preprocessing": "none",
        }
