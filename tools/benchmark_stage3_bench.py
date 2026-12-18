"""Compare the submitted baseline with the field candidate on fresh H1 frames."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import hardware_info
from src.camera import open_camera
from src.catalog import TARGET_IDS, load_catalog
from src.decision import decide_label
from src.stage3_bench import load_profiles
from tools.live import draw
from tools.live_stage3_bench import BenchWorker, save_snapshot


WINDOW = "Stage 3 live comparison"
BLOCKS = ("baseline1", "final", "baseline1", "final")
FRAMES_PER_BLOCK = 15


def summarize(rows):
    summary = {}
    for model in dict.fromkeys(BLOCKS):
        subset = [r for r in rows if r["model_id"] == model]
        latency = [r["frame_to_display_ms"] for r in subset]
        inference = [r["inference_ms"] for r in subset]
        summary[model] = {
            "frames": len(subset), "frame_to_display_median_ms": round(float(np.median(latency)), 1),
            "frame_to_display_p95_ms": round(float(np.percentile(latency, 95)), 1),
            "inference_median_ms": round(float(np.median(inference)), 1),
            "inference_p95_ms": round(float(np.percentile(inference, 95)), 1),
            "results": dict(Counter(r["verdict"] for r in subset)),
            "exact_five_standard_counts": sum(r["all_standard_counts_exact"] for r in subset),
            "count_patterns": dict(Counter(r["observed_counts"] for r in subset)),
            "head_width_active_frames": sum(r["head_width_active"] for r in subset),
            "roi_p90_range": [min(r["roi_p90"] for r in subset), max(r["roi_p90"] for r in subset)],
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--board-check", type=Path, required=True)
    parser.add_argument("--lighting", choices=("normal", "weak"), default="normal")
    args = parser.parse_args(argv)
    board = json.loads(args.board_check.read_bytes())
    if board["stage_step"] != 5 or not (board.get("board_check") or {}).get("ready"):
        parser.error("A successful on-site step-5 board check is required")

    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    weak_trigger_p90 = float(config["measurement"]["h1"]["dark_p90"])
    profiles = load_profiles(ROOT / "calib/stage3_bench_field/height_profiles.json")
    profile = profiles[5]
    expected = dict.fromkeys(TARGET_IDS, 1)
    source = open_camera("genicam", exposure_us=1900, gain_db=0)
    worker = BenchWorker(load_catalog(), config, profiles)
    worker.start()
    rows, examples = [], {}
    incomplete = None
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1300, 790)
        for block, model in enumerate(BLOCKS):
            start = time.perf_counter()
            seen = 0
            drawn = -1
            settling = 2
            while seen < FRAMES_PER_BLOCK:
                ok, frame = source.read()
                now = time.perf_counter()
                if now-start > 20:
                    raise RuntimeError(f"Timed out collecting fresh frames for {model}")
                if not ok or frame is None:
                    continue
                worker.submit(frame, now, model, (5, True), block, expected)
                snapshot = worker.snapshot()
                if not snapshot or snapshot[3:5] != (model, block) or snapshot[0] == drawn:
                    cv2.waitKey(1)
                    continue
                fid, analyzed_frame, available_at, _, _, result, status, infer_ms = snapshot
                if result is None or result.status != "ok":
                    raise RuntimeError(f"{model}: {status}")
                drawn = fid
                canvas = draw(analyzed_frame, result, expected, 1, model, infer_ms, status, 0,
                              f"H1 | {args.lighting} light | block {block+1}/{len(BLOCKS)}", profile.roi)
                cv2.imshow(WINDOW, canvas)
                end = time.perf_counter()
                if (cv2.waitKey(1) & 255 in (ord("q"), 27) or
                        cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                    raise RuntimeError("Live comparison stopped by operator")

                # Exclude two settling frames after every switch.
                if settling:
                    settling -= 1
                    continue
                x0, y0, x1, y1 = profile.roi
                crop = analyzed_frame[y0:y1, x0:x1]
                p90 = float(np.percentile(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 90))
                normal = p90 >= 200
                weak = 0 < p90 < weak_trigger_p90
                if not (normal if args.lighting == "normal" else weak):
                    raise RuntimeError(f"ROI P90 {p90:.0f} is outside the selected {args.lighting} comparison range")
                counts = Counter(det.class_id for det in result.detections or [])
                verdict = "FAIL / REVIEW" if result.review_required else decide_label(counts, expected, counts[0])
                checked = sum("head_width_check" in o for o in result.measurements or [])
                rows.append({
                    "model_id": model, "block": block, "frame_id": fid, "roi_p90": p90,
                    "frame_to_display_ms": round((end-available_at)*1000, 3),
                    "inference_ms": round(infer_ms, 3), "verdict": verdict,
                    "all_standard_counts_exact": all(counts[c] == 1 for c in TARGET_IDS),
                    "observed_counts": " ".join(f"{c}:{counts[c]}" for c in range(6)),
                    "head_width_active": checked > 0,
                })
                seen += 1
                if model not in examples:
                    examples[model] = (analyzed_frame.copy(), canvas.copy(), result)
    except RuntimeError as exc:
        incomplete = str(exc)
    finally:
        worker.running = False
        source.release()
        worker.join(timeout=4)
        cv2.destroyAllWindows()

    args.out.mkdir(parents=True, exist_ok=False)
    if rows:
        with (args.out / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if incomplete:
        (args.out / "incomplete.txt").write_text(incomplete+"\n", encoding="utf-8")
        parser.exit(1, incomplete+"\n")
    for model in dict.fromkeys(BLOCKS):
        frame, canvas, result = examples[model]
        save_snapshot(args.out, frame, canvas, 5, model, result, None, expected)
    summary = summarize(rows)
    document = {
        "step": 5, "lighting": args.lighting, "board_check": args.board_check.as_posix(),
        "measurement_boundary": "Frame available after camera read to return from cv2.imshow; GPU synchronized in BenchWorker.",
        "hardware": hardware_info(), "capture": {"image_size": list(profile.plane.image_size),
          "roi_xyxy_px": profile.roi, "exposure_us": 1900, "gain_db": 0, "batch": 1},
        "expected_counts": expected, "summary": summary, "weights": {},
    }
    for model in dict.fromkeys(BLOCKS):
        backend = worker.backends[model]
        detector = backend if model == "baseline1" else backend.backend
        document["weights"][model] = {"path": str(detector.weights), "size_bytes": detector.weights.stat().st_size,
                                       "sha256": detector.checksum}
    (args.out / "summary.json").write_text(json.dumps(document, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
