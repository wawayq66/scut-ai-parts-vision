"""Summarize paired caliper values and measurement coverage from a batch run."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="batch measurements.json")
    parser.add_argument("--pairs", type=Path, required=True,
                        help="CSV: image_id,part_id,detection_id,dimension,caliper_mm,rig_setting")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measured = {row["image_id"]: row["objects"] or []
                for row in json.loads(args.audit.read_text(encoding="utf-8"))}
    groups = defaultdict(list)
    seen = set()
    with args.pairs.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            image, part, kind = (row[key].strip() for key in ("image_id", "part_id", "dimension"))
            key = (image, part, kind)
            truth = float(row["caliper_mm"])
            if key in seen or not all(key) or not math.isfinite(truth) or truth <= 0 or image not in measured:
                parser.error(f"invalid or duplicate reference row: {row}")
            seen.add(key)
            index = row["detection_id"].strip()
            reading = None
            if index:
                index = int(index)
                if not 1 <= index <= len(measured[image]):
                    parser.error(f"invalid detection_id for {image}: {index}")
                reading = measured[image][index - 1]["dimensions_mm"].get(kind)
            error = None if reading is None else reading - truth
            groups[(kind, "all")].append(error)
            groups[(kind, row["rig_setting"])].append(error)
    if not seen:
        parser.error("no paired caliper values")
    results = []
    for (kind, setting), errors in sorted(groups.items()):
        signed = np.array([err for err in errors if err is not None])
        absolute = np.abs(signed)
        results.append({
            "dimension": kind, "rig_setting": setting, "n_reference": len(errors),
            "n_measured": int(len(signed)), "coverage": len(signed) / len(errors),
            "bias_mm": float(np.mean(signed)) if len(signed) else None,
            "mae_mm": float(np.mean(absolute)) if len(signed) else None,
            "p95_abs_mm": float(np.percentile(absolute, 95)) if len(signed) else None,
            "max_abs_mm": float(np.max(absolute)) if len(signed) else None,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(seen)} paired references -> {args.out}")


if __name__ == "__main__":
    main()
