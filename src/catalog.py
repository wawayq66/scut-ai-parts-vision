"""Category catalogue.

Target class IDs 1-5 are fixed by the project specification and must never be
renumbered. Class 0 is a reserved rejection label, not a sixth target class.
"""

from __future__ import annotations

from pathlib import Path

import yaml

TARGET_IDS = (1, 2, 3, 4, 5)
NON_CATALOGUE_ID = 0
ALL_IDS = (0, 1, 2, 3, 4, 5)

CLASS_NAMES = {
    0: "non_catalogue",
    1: "long_screw",
    2: "thick_screw",
    3: "thin_screw",
    4: "hex_nut",
    5: "flat_washer",
}

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "configs" / "class_catalog.yaml"


def load_catalog(path: str | Path | None = None) -> dict:
    """Load and sanity-check the category catalogue."""
    path = Path(path) if path else DEFAULT_CATALOG_PATH
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    classes = {int(c["class_id"]): c for c in data.get("classes", [])}
    missing = set(ALL_IDS) - set(classes)
    if missing:
        raise ValueError(f"catalogue {path} is missing class IDs: {sorted(missing)}")
    if classes[0].get("class_name") != "non_catalogue":
        raise ValueError("class 0 must be the reserved 'non_catalogue' label")
    for cid in TARGET_IDS:
        if classes[cid].get("class_name") != CLASS_NAMES[cid]:
            raise ValueError(f"class {cid} name mismatch: {classes[cid].get('class_name')}")

    data["_classes_by_id"] = classes
    data["_path"] = str(path)
    return data


def class_name(class_id: int) -> str:
    return CLASS_NAMES.get(int(class_id), f"class_{class_id}")
