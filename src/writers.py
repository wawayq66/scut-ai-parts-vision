"""Writers for the required prediction outputs.

Null values are written as empty CSV fields. `score_type` carries the literal
string "null" when a score does not exist (rule-based image decisions).
"""

from __future__ import annotations

import csv
from pathlib import Path

IMAGES_COLUMNS = [
    "image_id",
    "model_id",
    "status",
    "predicted_label",
    "prediction_score",
    "score_type",
    "non_catalogue_count",
]

OBJECTS_COLUMNS = [
    "image_id",
    "model_id",
    "detection_id",
    "class_id",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "score",
]

COUNTS_COLUMNS = [
    "image_id",
    "class_id",
    "observed_count",
    "expected_count",
    "difference",
]


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_csv(path: str | Path, columns: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in columns})
