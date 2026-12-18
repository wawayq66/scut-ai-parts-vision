#!/usr/bin/env python
"""Batch prediction entry point (required interface).

    python predict.py --input_dir TEST_FOLDER --model MODEL_ID \
        --output_dir RESULTS --counts_file expected_counts.json

MODEL_ID is one of: baseline1, baseline2, baseline3, final.
The program reads images and the requested counts only. It never reads
ground-truth labels or boxes.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.backends import MODEL_IDS, BackendResult, get_backend  # noqa: E402
from src.cases import load_expected_counts  # noqa: E402
from src.catalog import ALL_IDS, TARGET_IDS, load_catalog  # noqa: E402
from src.decision import decide_label  # noqa: E402
from src.imaging import imread_unicode, list_images  # noqa: E402
from src.writers import (  # noqa: E402
    COUNTS_COLUMNS,
    IMAGES_COLUMNS,
    OBJECTS_COLUMNS,
    write_csv,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Batch inspection prediction")
    p.add_argument("--input_dir", required=True, help="folder of images to inspect")
    p.add_argument("--model", required=True, choices=MODEL_IDS, help="model ID")
    p.add_argument("--output_dir", required=True, help="folder for result CSVs")
    p.add_argument("--counts_file", required=True, help="expected_counts.json")
    p.add_argument("--catalog", default=str(ROOT / "configs" / "class_catalog.yaml"))
    p.add_argument("--config", help="defaults to stage3.yaml for final and default.yaml for baselines")
    return p.parse_args(argv)


def hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover
        pass
    return info


def finalize(result, expected, capability, model_id, image_id):
    """Turn a BackendResult into (image_row, object_rows)."""
    row = {
        "image_id": image_id,
        "model_id": model_id,
        "status": result.status,
        "predicted_label": result.image_label,
        "prediction_score": result.image_score,
        "score_type": result.score_type,
        "non_catalogue_count": result.non_catalogue_count,
    }
    objects = []

    if result.status != "ok":
        return row, objects

    if capability.get("objects") and result.detections is not None:
        observed = Counter(d.class_id for d in result.detections if d.class_id in TARGET_IDS)
        noncat = sum(1 for d in result.detections if d.class_id == 0)
        # Detection backends emit a rule-based image decision, which has no
        # image-level confidence: the score is null by specification.
        row["predicted_label"] = "FAIL" if result.review_required else decide_label(observed, expected, noncat)
        row["non_catalogue_count"] = noncat
        row["prediction_score"] = None
        row["score_type"] = "null"

        for idx, det in enumerate(result.detections, start=1):
            objects.append(
                {
                    "image_id": image_id,
                    "model_id": model_id,
                    "detection_id": idx,
                    "class_id": int(det.class_id),
                    "xmin": float(det.xmin),
                    "ymin": float(det.ymin),
                    "xmax": float(det.xmax),
                    "ymax": float(det.ymax),
                    "score": float(det.score),
                }
            )
    return row, objects


def counts_rows(image_id, detections, expected):
    observed = Counter(d.class_id for d in detections if d.class_id in ALL_IDS)
    rows = []
    for cid in ALL_IDS:
        exp = 0 if cid == 0 else int(expected.get(cid, 0))
        obs = int(observed.get(cid, 0))
        rows.append(
            {
                "image_id": image_id,
                "class_id": cid,
                "observed_count": obs,
                "expected_count": exp,
                "difference": obs - exp,
            }
        )
    return rows


def main(argv=None) -> int:
    args = parse_args(argv)
    catalog = load_catalog(args.catalog)
    config_path = args.config or ROOT / "configs" / ("stage3.yaml" if args.model == "final" else "default.yaml")
    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}

    cases = load_expected_counts(args.counts_file)
    images = list_images(args.input_dir)
    if not images:
        print(f"[error] no supported images in {args.input_dir}", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        backend = get_backend(args.model, catalog, config)
    except (NotImplementedError, KeyError, ValueError, OSError) as exc:
        print(f"[error] model {args.model!r} is not available: {exc}", file=sys.stderr)
        return 3
    capability = dict(backend.capability)

    image_rows, object_rows, measurements = [], [], []
    write_measurements = bool(getattr(backend, "calibration", None) or getattr(backend, "h1", None))
    all_counts_rows = []
    timing = []
    status_counter = Counter()
    missing_counts = []

    for path in images:
        image_id = path.name
        expected = cases.get(image_id)

        if expected is None:
            missing_counts.append(image_id)
            image_rows.append(
                {
                    "image_id": image_id,
                    "model_id": args.model,
                    "status": "missing_counts",
                    "predicted_label": None,
                    "prediction_score": None,
                    "score_type": "null",
                    "non_catalogue_count": None,
                }
            )
            status_counter["missing_counts"] += 1
            continue

        image = imread_unicode(path)
        if image is None:
            image_rows.append(
                {
                    "image_id": image_id,
                    "model_id": args.model,
                    "status": "image_unreadable",
                    "predicted_label": None,
                    "prediction_score": None,
                    "score_type": "null",
                    "non_catalogue_count": None,
                }
            )
            status_counter["image_unreadable"] += 1
            continue

        t0 = time.perf_counter()
        try:
            result = backend.infer(image, image_id, expected)
        except Exception as exc:  # keep the run auditable instead of aborting
            result = BackendResult(
                status="error",
                detections=None,
                message=f"{type(exc).__name__}: {exc}",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timing.append({"image_id": image_id, "latency_ms": round(elapsed_ms, 3)})

        row, objs = finalize(result, expected, capability, args.model, image_id)
        image_rows.append(row)
        object_rows.extend(objs)
        if write_measurements:
            measurements.append({
                "image_id": image_id, "review_required": result.review_required,
                "message": result.message, "objects": result.measurements,
            })
        status_counter[row["status"]] += 1

        if capability.get("counts") and result.status == "ok" and result.detections is not None:
            all_counts_rows.extend(counts_rows(image_id, result.detections, expected))

    write_csv(out_dir / "images.csv", IMAGES_COLUMNS, image_rows)
    if capability.get("objects"):
        write_csv(out_dir / "objects.csv", OBJECTS_COLUMNS, object_rows)
    else:
        # Image-level models must not fabricate object or count outputs.
        for name in ("objects.csv", "counts.csv"):
            stale = out_dir / name
            if stale.exists():
                stale.unlink()
    if capability.get("counts"):
        write_csv(out_dir / "counts.csv", COUNTS_COLUMNS, all_counts_rows)
    measurement_path = out_dir / "measurements.json"
    if write_measurements:
        measurement_path.write_text(json.dumps(measurements, ensure_ascii=False, indent=2), encoding="utf-8")
    elif measurement_path.exists():
        measurement_path.unlink()

    extra = sorted(set(cases) - {p.name for p in images})
    if extra:
        print(f"[warn] {len(extra)} image_id(s) in counts_file not found in input_dir: {extra[:5]}")

    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": args.model,
        "model": backend.describe(),
        "catalog_path": str(Path(args.catalog).resolve()),
        "config_path": str(Path(config_path).resolve()),
        "catalog_version": catalog.get("version"),
        "classes": [
            {
                "class_id": cid,
                "class_name": catalog["_classes_by_id"][cid].get("class_name"),
                "role": catalog["_classes_by_id"][cid].get("role", "target"),
            }
            for cid in ALL_IDS
        ],
        "thresholds": {
            "conf": config.get("inference", {}).get("conf_threshold"),
            "nms_iou": config.get("inference", {}).get("iou_threshold"),
        },
        "preprocessing": config.get("image", {}),
        "coordinate_convention": config.get("output", {}).get("coordinate_convention"),
        "score_meaning": {
            "object_score": "uncalibrated detector confidence (higher = more confident); not a probability",
            "image_prediction_score": "null for rule-based PASS/FAIL decisions",
            "score_type": "null",
        },
        "hardware": hardware_info(),
        "capability": capability,
        "rejection": {
            "reserved_class_id": 0,
            "non_catalogue_expected_count": 0,
            "non_catalogue_forces_fail": True,
            "length_tolerance_mm": catalog.get("inspection", {}).get("length_tolerance_mm"),
            "diameter_tolerance_mm": catalog.get("inspection", {}).get("diameter_tolerance_mm"),
            "scale_calibration": catalog.get("inspection", {}).get("calibration"),
        },
        "expected_counts": {
            image_id: {str(cid): int(v) for cid, v in counts.items()}
            for image_id, counts in cases.items()
        },
        "supported_expected_counts": backend.describe().get("supported_expected_counts"),
        "summary": {
            "n_images": len(images),
            "status_counts": dict(status_counter),
            "missing_counts_images": missing_counts,
            "images_in_counts_not_in_dir": extra,
            "latency_ms": {
                "median": _percentile([t["latency_ms"] for t in timing], 50),
                "p95": _percentile([t["latency_ms"] for t in timing], 95),
            },
        },
        "method_note": (
            "Detection models: label derived by the shared rule "
            "(all target counts equal expected AND non_catalogue_count == 0). "
            "Image-level models: label produced by the classifier for a fixed count vector."
        ),
    }
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as fh:
        json.dump(run_config, fh, ensure_ascii=False, indent=2)

    with open(out_dir / "timing.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "latency_ms"])
        writer.writeheader()
        writer.writerows(timing)

    print(
        f"[ok] {len(images)} images -> {out_dir} "
        f"(model={args.model}, status={dict(status_counter)})"
    )
    return 0


def _percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (len(ordered) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)


if __name__ == "__main__":
    raise SystemExit(main())
