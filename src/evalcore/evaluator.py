"""Offline evaluator.

Implements the rules required by the project specification:

* one-to-one matching, same class, IoU >= 0.50, predictions processed from
  highest score to lowest; each prediction picks the un-matched GT with the
  highest IoU (ties broken by the lowest object_id);
* unmatched retained predictions are FP, unmatched non-ignored GT are FN;
* a prediction that overlaps an ignored GT region (IoU >= threshold) is
  discarded and is neither TP nor FP;
* true image labels are derived from verified counts + expected_counts
  (never from model output), and stored labels are checked for consistency;
* counts are taken from the same retained detections used for box evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..catalog import ALL_IDS, TARGET_IDS
from ..decision import decide_label

IOU_THRESHOLD = 0.50


@dataclass
class Box:
    image_id: str
    class_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    score: float = 1.0
    object_id: int | str = ""
    ignore: bool = False


def iou(a: Box, b: Box) -> float:
    ix1 = max(a.xmin, b.xmin)
    iy1 = max(a.ymin, b.ymin)
    ix2 = min(a.xmax, b.xmax)
    iy2 = min(a.ymax, b.ymax)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a.xmax - a.xmin) * max(0.0, a.ymax - a.ymin)
    area_b = max(0.0, b.xmax - b.xmin) * max(0.0, b.ymax - b.ymin)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(preds: list[Box], gts: list[Box], thr: float = IOU_THRESHOLD):
    """Return (matches, fps, fns, discarded)."""
    target_gts = [g for g in gts if not g.ignore]
    ignored_gts = [g for g in gts if g.ignore]

    ordered = sorted(
        enumerate(preds),
        key=lambda p: (-p[1].score, p[1].class_id, p[1].xmin, p[1].ymin, p[0]),
    )

    used_gt: set[int] = set()
    matches: list[tuple[Box, Box]] = []
    fps: list[Box] = []
    discarded: list[Box] = []

    for _, pred in ordered:
        best_idx, best_iou = None, 0.0
        for gi, gt in enumerate(target_gts):
            if gi in used_gt or gt.class_id != pred.class_id:
                continue
            value = iou(pred, gt)
            if value >= thr and (
                value > best_iou
                or (value == best_iou and best_idx is not None and _gt_key(gt) < _gt_key(target_gts[best_idx]))
            ):
                best_idx, best_iou = gi, value
        if best_idx is not None:
            used_gt.add(best_idx)
            matches.append((pred, target_gts[best_idx]))
            continue
        if any(iou(pred, gt) >= thr for gt in ignored_gts):
            discarded.append(pred)
            continue
        fps.append(pred)

    fns = [gt for gi, gt in enumerate(target_gts) if gi not in used_gt]
    return matches, fps, fns, discarded


def _gt_key(gt: Box):
    try:
        return (0, int(gt.object_id))
    except (TypeError, ValueError):
        return (1, str(gt.object_id))


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _num(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _label(value):
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    return text if text in {"PASS", "FAIL"} else None


def _load_gt_objects(path: Path) -> dict[str, list[Box]]:
    df = pd.read_csv(path, dtype={"image_id": str})
    required = {"image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out: dict[str, list[Box]] = {}
    for row in df.itertuples(index=False):
        record = row._asdict()
        ignore_raw = record.get("ignore", 0)
        ignore = str(ignore_raw).strip().lower() in {"1", "true", "yes", "y"}
        box = Box(
            image_id=str(record["image_id"]),
            class_id=int(record["class_id"]),
            xmin=float(record["xmin"]),
            ymin=float(record["ymin"]),
            xmax=float(record["xmax"]),
            ymax=float(record["ymax"]),
            object_id=record["object_id"],
            ignore=ignore,
        )
        out.setdefault(box.image_id, []).append(box)
    return out


def _load_gt_images(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"image_id": str, "scene_id": str, "split": str})
    required = {"image_id", "annotation_status", "non_catalogue_count"} | {
        f"count_{cid}" for cid in TARGET_IDS
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return df


def _load_pred_objects(path: Path | None) -> dict[str, list[Box]]:
    if path is None or not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"image_id": str})
    required = {"image_id", "class_id", "xmin", "ymin", "xmax", "ymax", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out: dict[str, list[Box]] = {}
    for row in df.itertuples(index=False):
        rec = row._asdict()
        box = Box(
            image_id=str(rec["image_id"]),
            class_id=int(rec["class_id"]),
            xmin=float(rec["xmin"]),
            ymin=float(rec["ymin"]),
            xmax=float(rec["xmax"]),
            ymax=float(rec["ymax"]),
            score=float(rec["score"]),
            object_id=rec.get("detection_id", ""),
        )
        out.setdefault(box.image_id, []).append(box)
    return out


def evaluate(
    pred_dir: str | Path,
    gt_dir: str | Path,
    iou_threshold: float = IOU_THRESHOLD,
    expected_counts: dict[str, dict[int, int]] | None = None,
    scene_ids: set[str] | None = None,
) -> dict:
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)

    gt_images = _load_gt_images(gt_dir / "ground_truth_images.csv")
    gt_objects = _load_gt_objects(gt_dir / "ground_truth_objects.csv")
    if scene_ids is not None:
        gt_images = gt_images[gt_images["scene_id"].isin(scene_ids)]
        image_ids = set(gt_images["image_id"])
        if not image_ids:
            raise ValueError("no ground-truth images for selected scenes")
        gt_objects = {image_id: boxes for image_id, boxes in gt_objects.items() if image_id in image_ids}
    pred_images = pd.read_csv(pred_dir / "images.csv", dtype={"image_id": str})
    objects_available = (pred_dir / "objects.csv").exists()
    pred_objects = _load_pred_objects(pred_dir / "objects.csv")

    run_config_path = pred_dir / "run_config.json"
    run_config = (
        json.loads(run_config_path.read_text(encoding="utf-8"))
        if run_config_path.exists()
        else {}
    )
    if expected_counts is None:
        expected_counts = {
            image_id: {int(k): int(v) for k, v in counts.items()}
            for image_id, counts in run_config.get("expected_counts", {}).items()
        }
    expected_all = expected_counts

    # Verified counts derived from non-ignored object annotations.
    derived_counts: dict[str, dict[int, int]] = {}
    for image_id, objects in gt_objects.items():
        counts = {cid: 0 for cid in ALL_IDS}
        for obj in objects:
            if obj.ignore:
                continue
            counts[obj.class_id] = counts.get(obj.class_id, 0) + 1
        derived_counts[image_id] = counts

    # Consistency: stored counts vs counts derived from boxes.
    count_mismatches = []
    gt_index = gt_images.set_index("image_id", drop=False)
    for row in gt_images.itertuples(index=False):
        rec = row._asdict()
        image_id = str(rec["image_id"])
        derived = derived_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        stored = {cid: int(rec[f"count_{cid}"]) for cid in TARGET_IDS}
        stored[0] = int(rec["non_catalogue_count"])
        for cid in ALL_IDS:
            if stored.get(cid, 0) != derived.get(cid, 0):
                count_mismatches.append(
                    {
                        "image_id": image_id,
                        "class_id": cid,
                        "stored": stored.get(cid, 0),
                        "derived_from_boxes": derived.get(cid, 0),
                    }
                )

    evaluable, excluded = [], {}
    for row in gt_images.itertuples(index=False):
        rec = row._asdict()
        image_id = str(rec["image_id"])
        status = str(rec["annotation_status"]).strip().lower()
        if status not in {"ok", "complete"}:
            excluded[image_id] = f"annotation_status={rec['annotation_status']}"
            continue
        if image_id not in pred_images["image_id"].values:
            excluded[image_id] = "missing from predictions"
            continue
        pred_row = pred_images.loc[pred_images["image_id"] == image_id].iloc[0]
        if str(pred_row.get("status", "ok")).strip().lower() != "ok":
            excluded[image_id] = f"prediction status={pred_row.get('status')}"
            continue
        evaluable.append(image_id)

    # --- object-level matching -------------------------------------------------
    per_class = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in ALL_IDS}
    predicted_counts: dict[str, dict[int, int]] = {}
    noncat_details = []

    for image_id in evaluable:
        preds = pred_objects.get(image_id, [])
        gts = gt_objects.get(image_id, [])
        matches, fps, fns, discarded = match_image(preds, gts, iou_threshold)

        for _pred, _gt in matches:
            per_class[_gt.class_id]["tp"] += 1
        for pred in fps:
            per_class[pred.class_id]["fp"] += 1
        for gt in fns:
            per_class[gt.class_id]["fn"] += 1

        discarded_ids = {id(p) for p in discarded}
        retained = [p for p in preds if id(p) not in discarded_ids]
        counts = {cid: 0 for cid in ALL_IDS}
        for pred in retained:
            counts[pred.class_id] = counts.get(pred.class_id, 0) + 1
        predicted_counts[image_id] = counts

        if counts.get(0, 0) > 0:
            noncat_details.append(
                {
                    "image_id": image_id,
                    "predicted_non_catalogue": counts[0],
                    "verified_non_catalogue": derived_counts.get(image_id, {}).get(0, 0),
                }
            )

    detection_metrics = {
        str(cid): _prf(v["tp"], v["fp"], v["fn"]) for cid, v in per_class.items()
    }

    # --- count metrics ---------------------------------------------------------
    count_rows = []
    for image_id in evaluable:
        gt_counts = derived_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        pred_counts = predicted_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        count_rows.append(
            {
                "image_id": image_id,
                **{f"gt_{cid}": gt_counts.get(cid, 0) for cid in ALL_IDS},
                **{f"pred_{cid}": pred_counts.get(cid, 0) for cid in ALL_IDS},
            }
        )
    counts_df = pd.DataFrame(count_rows)
    count_metrics = {}
    if len(counts_df):
        for cid in ALL_IDS:
            diff = (counts_df[f"pred_{cid}"] - counts_df[f"gt_{cid}"]).abs()
            count_metrics[str(cid)] = {
                "mae": float(diff.mean()),
                "exact_match_images": int((diff == 0).sum()),
                "support_images": int(len(counts_df)),
            }
        target_cols_pred = [f"pred_{cid}" for cid in TARGET_IDS]
        target_cols_gt = [f"gt_{cid}" for cid in TARGET_IDS]
        exact_vector = (counts_df[target_cols_pred].values == counts_df[target_cols_gt].values).all(axis=1)
        count_metrics["target_vector_exact_accuracy"] = float(exact_vector.mean())

    # --- image-level decision metrics ------------------------------------------
    tp = fp = fn = tn = 0
    false_pass_ids, false_fail_ids = [], []
    gt_labels, pred_labels = {}, {}
    label_mismatch_with_stored = []

    for image_id in evaluable:
        gt_counts = derived_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        exp = expected_all.get(image_id)
        if exp is None:
            excluded[image_id] = "no expected_counts for this image"
            continue
        gt_label = decide_label(gt_counts, exp, gt_counts.get(0, 0))
        pred_row = pred_images.loc[pred_images["image_id"] == image_id].iloc[0]
        pred_label = _label(pred_row.get("predicted_label"))
        if pred_label is None or gt_label is None:
            excluded[image_id] = "undecidable label"
            continue

        gt_labels[image_id] = gt_label
        pred_labels[image_id] = pred_label

        stored = _label(gt_index.loc[image_id].get("image_label")) if "image_label" in gt_index.columns else None
        if stored is not None and stored != gt_label:
            label_mismatch_with_stored.append(
                {"image_id": image_id, "stored": stored, "derived": gt_label}
            )

        if pred_label == "FAIL" and gt_label == "FAIL":
            tp += 1
        elif pred_label == "FAIL" and gt_label == "PASS":
            fp += 1
            false_fail_ids.append(image_id)
        elif pred_label == "PASS" and gt_label == "FAIL":
            fn += 1
            false_pass_ids.append(image_id)
        else:
            tn += 1

    image_metrics = _prf(tp, fp, fn)
    image_metrics.update(
        {
            "tn": tn,
            "accuracy": (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else None,
            "false_pass_image_ids": false_pass_ids,
            "false_fail_image_ids": false_fail_ids,
            "stored_label_mismatches": label_mismatch_with_stored,
        }
    )

    # --- key errors ------------------------------------------------------------
    noncat_missed, pass_with_noncat, compliant_false_reject = [], [], []
    for image_id in evaluable:
        gt_counts = derived_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        pred_counts = predicted_counts.get(image_id, {cid: 0 for cid in ALL_IDS})
        if gt_counts.get(0, 0) > 0 and pred_counts.get(0, 0) == 0:
            noncat_missed.append(image_id)
        if gt_counts.get(0, 0) > 0 and pred_labels.get(image_id) == "PASS":
            pass_with_noncat.append(image_id)

        # compliant target instances that a prediction called class 0
        for gt in gt_objects.get(image_id, []):
            if gt.ignore or gt.class_id not in TARGET_IDS:
                continue
            for pred in pred_objects.get(image_id, []):
                if pred.class_id == 0 and iou(pred, gt) >= iou_threshold:
                    compliant_false_reject.append(
                        {"image_id": image_id, "gt_object_id": gt.object_id, "gt_class_id": gt.class_id}
                    )
                    break

    per_class_count_errors = {}
    if len(counts_df):
        for cid in TARGET_IDS:
            delta = counts_df[f"pred_{cid}"] - counts_df[f"gt_{cid}"]
            per_class_count_errors[str(cid)] = {
                "images_with_error": int((delta != 0).sum()),
                "missing": int((delta < 0).sum()),
                "extra": int((delta > 0).sum()),
            }

    key_errors = {
        "false_pass_count": len(false_pass_ids),
        "false_fail_count": len(false_fail_ids),
        "non_catalogue_missed_images": noncat_missed,
        "pass_with_non_catalogue_images": pass_with_noncat,
        "compliant_false_reject_instances": compliant_false_reject,
        "per_class_count_errors": per_class_count_errors,
    }

    summary = {
        "n_gt_images": int(len(gt_images)),
        "n_evaluable_images": int(len(evaluable)),
        "n_excluded_images": int(len(excluded)),
        "excluded": excluded,
        "n_scenes": int(gt_images["scene_id"].nunique()) if "scene_id" in gt_images.columns else None,
        "n_gt_objects": int(sum(1 for objs in gt_objects.values() for o in objs if not o.ignore)),
        "class_support": {
            str(cid): detection_metrics[str(cid)]["support"] for cid in ALL_IDS
        },
        "prediction_capability": run_config.get("capability"),
        "iou_threshold": iou_threshold,
        "count_stored_vs_derived_mismatches": count_mismatches,
        "non_catalogue_prediction_details": noncat_details,
    }

    return {
        "summary": summary,
        "objects_available": objects_available,
        "detection": detection_metrics if objects_available else None,
        "counts": count_metrics if objects_available else None,
        "image_level": image_metrics,
        "key_errors": key_errors if objects_available else {
            "false_pass_count": len(false_pass_ids),
            "false_fail_count": len(false_fail_ids),
            "note": "image-level model: no object or count outputs (by specification)",
        },
    }


def to_markdown(result: dict) -> str:
    lines = ["# Evaluation summary", ""]
    s = result["summary"]
    lines += [
        f"- Ground-truth images: {s['n_gt_images']}",
        f"- Evaluable images: {s['n_evaluable_images']} (excluded: {s['n_excluded_images']})",
        f"- Scenes: {s['n_scenes']}",
        f"- Non-ignored GT objects: {s['n_gt_objects']}",
        f"- IoU threshold: {s['iou_threshold']}",
        "",
        "## Image-level decision (FAIL is the positive class)",
        "",
        "| TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    m = result["image_level"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines.append(
        f"| {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
        f"{fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['accuracy'])} |"
    )
    if result.get("detection"):
        lines += ["", "## Per-class detection", "", "| class | TP | FP | FN | support | precision | recall | F1 |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cid, met in result["detection"].items():
            lines.append(
                f"| {cid} | {met['tp']} | {met['fp']} | {met['fn']} | {met['support']} | "
                f"{fmt(met['precision'])} | {fmt(met['recall'])} | {fmt(met['f1'])} |"
            )
    if result.get("counts"):
        lines += ["", "## Count metrics", "", "| class | MAE | exact images | support |", "|---:|---:|---:|---:|"]
        for cid in [str(c) for c in ALL_IDS] + ["target_vector_exact_accuracy"]:
            met = result["counts"].get(cid)
            if met is None:
                continue
            if cid == "target_vector_exact_accuracy":
                lines.append(f"| target vector | - | - | {met:.3f} |")
            else:
                lines.append(f"| {cid} | {met['mae']:.3f} | {met['exact_match_images']} | {met['support_images']} |")
    else:
        lines += ["", "_Image-level model: no object or count outputs._"]
    lines += ["", "## Key errors", ""]
    for key, value in result["key_errors"].items():
        if isinstance(value, list):
            lines.append(f"- {key}: {len(value)} {value[:10]}")
        elif isinstance(value, dict):
            lines.append(f"- {key}: {value}")
        else:
            lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"
