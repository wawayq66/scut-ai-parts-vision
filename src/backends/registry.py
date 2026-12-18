"""Model registry: the documented model IDs map to concrete implementations."""

from __future__ import annotations

import importlib

_REGISTRY = {
    # internal smoke-test backend; not part of the submitted model set
    "stub": ("src.backends.stub", "StubBackend"),
    # submitted model IDs (required by the project specification)
    "baseline1": ("src.backends.yolo", "YoloBackend"),
    "baseline2": ("src.backends.segcrop", "SegCropBackend"),
    "baseline3": ("src.backends.imagelevel", "ImageLevelBackend"),
    "final": ("src.backends.final", "FinalBackend"),
}

MODEL_IDS = tuple(_REGISTRY)


def get_backend(model_id: str, catalog: dict, config: dict):
    if model_id not in _REGISTRY:
        raise KeyError(f"unknown model_id {model_id!r}; supported: {', '.join(MODEL_IDS)}")
    module_name, class_name = _REGISTRY[model_id]
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(catalog=catalog, config=config)
