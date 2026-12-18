"""Backend interface shared by all submitted models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    class_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    score: float


@dataclass
class BackendResult:
    """One image's raw model output before PASS/FAIL finalisation.

    * detections is None for image-level models (they must not fake objects);
    * image_label may be set by an image-level classifier; detection backends
      leave it None so the shared decision rule is applied downstream;
    * non_catalogue_count may be None only for image-level models.
    """

    status: str = "ok"                      # ok | unsupported_counts | error
    detections: list[Detection] | None = None
    image_label: str | None = None
    image_score: float | None = None
    score_type: str = "null"
    non_catalogue_count: int | None = None
    message: str = ""
    measurements: list | None = None
    review_required: bool = False


class Backend:
    """Plain base class: subclasses override model_id/capability as class attributes."""

    model_id = "base"
    # Capability flags are copied into run_config.json so an image-level model
    # can never be mistaken for a detector.
    capability = {
        "objects": False,
        "counts": False,
        "any_expected_counts": False,
        "image_level": True,
    }

    def __init__(self, catalog: dict, config: dict | None = None):
        self.catalog = catalog
        self.config = config or {}

    def infer(self, image, image_id: str, expected_counts: dict[int, int]) -> BackendResult:
        raise NotImplementedError

    def describe(self) -> dict:
        """Model/version/preprocessing metadata for run_config.json."""
        return {"model_id": self.model_id}

    def supports_counts(self, expected_counts: dict[int, int]) -> bool:
        return True
