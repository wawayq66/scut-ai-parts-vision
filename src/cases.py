"""Loading and validating `expected_counts.json`.

Format (see project spec):
    [{"image_id": "case01.jpg",
      "expected_counts": {"1": 2, "2": 1, "3": 0, "4": 1, "5": 0}}]

Rules enforced here:
  * each image_id appears at most once per run;
  * only target class IDs 1-5 are accepted (class 0 is always expected 0 and
    must not appear in the input);
  * counts are non-negative integers;
  * no boxes or labels are accepted in this file.
"""

from __future__ import annotations

import json
from pathlib import Path

from .catalog import TARGET_IDS


def load_expected_counts(path: str | Path) -> dict[str, dict[int, int]]:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of cases")

    cases: dict[str, dict[int, int]] = {}
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: case #{idx} is not an object")
        image_id = item.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"{path}: case #{idx} has no valid image_id")
        if image_id in cases:
            raise ValueError(f"{path}: duplicate image_id {image_id!r} in one run")

        counts_raw = item.get("expected_counts")
        if not isinstance(counts_raw, dict):
            raise ValueError(f"{path}: case {image_id!r} has no expected_counts object")

        counts = {cid: 0 for cid in TARGET_IDS}
        for key, value in counts_raw.items():
            try:
                cid = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"{path}: {image_id!r} has non-numeric class key {key!r}")
            if cid == 0:
                raise ValueError(
                    f"{path}: {image_id!r} must not set class 0; "
                    "non_catalogue expected count is always zero"
                )
            if cid not in TARGET_IDS:
                raise ValueError(f"{path}: {image_id!r} has unknown class ID {cid}")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{path}: {image_id!r} class {cid} expected count must be a "
                    f"non-negative integer, got {value!r}"
                )
            counts[cid] = value

        cases[image_id] = counts

    return cases
