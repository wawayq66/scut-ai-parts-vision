#!/usr/bin/env python
"""Evaluate a prediction directory against held-out ground truth.

    python eval/evaluate.py --predictions runs/b1 --ground-truth data/gt \
        --counts-file data/expected_counts_test.json --out reports/b1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cases import load_expected_counts  # noqa: E402
from src.evalcore.evaluator import evaluate, to_markdown  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Offline evaluation of a prediction run")
    p.add_argument("--predictions", required=True, help="directory with images.csv/objects.csv")
    p.add_argument("--ground-truth", required=True, help="directory with ground_truth_*.csv")
    p.add_argument("--counts-file", default=None, help="expected_counts.json used for the run")
    p.add_argument("--iou", type=float, default=0.50)
    p.add_argument("--out", required=True, help="output prefix (writes .json and .md)")
    p.add_argument("--scene-plan", type=Path, help="stage scene plan for condition filtering")
    p.add_argument("--group", action="append", help="evaluate test scenes in this group; repeat to combine")
    args = p.parse_args(argv)

    expected = load_expected_counts(args.counts_file) if args.counts_file else None
    scene_ids = None
    if args.group:
        if not args.scene_plan:
            p.error("--group requires --scene-plan")
        with args.scene_plan.open(newline="", encoding="utf-8-sig") as fh:
            scene_ids = {row["scene_id"] for row in csv.DictReader(fh)
                         if row["split"] == "test" and row["group"] in args.group}
    result = evaluate(
        pred_dir=args.predictions,
        gt_dir=args.ground_truth,
        iou_threshold=args.iou,
        expected_counts=expected,
        scene_ids=scene_ids,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    print(f"[ok] wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
