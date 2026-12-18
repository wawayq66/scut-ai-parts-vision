"""Image discovery and unicode-safe reading (Windows paths may contain CJK)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULT_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_images(input_dir: str | Path, formats=DEFAULT_FORMATS) -> list[Path]:
    """Return image paths sorted by file name (deterministic run order)."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"input_dir is not a directory: {input_dir}")
    exts = {e.lower() for e in formats}
    return sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.name.lower(),
    )


def imread_unicode(path: str | Path) -> np.ndarray | None:
    """Read an image with cv2, tolerating non-ASCII paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
