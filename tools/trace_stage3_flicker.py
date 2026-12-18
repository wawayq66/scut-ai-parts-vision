"""Record the step-5 field pipeline on fixed parts under normal and weak light."""

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.camera import open_camera
from src.catalog import load_catalog
from src.decision import decide_label
from src.stage3_bench import BenchFinal, load_profiles
from tools.live import NAMES, draw


WINDOW = "Step 5 - non-catalogue trace"
PROFILES = ROOT / "calib/stage3_bench_field/height_profiles.json"
LABELS = ("Wing nut", "M6 hex nut", "M6 flat washer", "M5x10 screw", "M4 hex nut", "M5 flat washer")
TRUTH = (0, 0, 0, 2, 4, 5)
EXPECTED = {1: 0, 2: 1, 3: 0, 4: 1, 5: 1}
FRAMES = 30


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def grid(roi):
    x0, y0, x1, y1 = roi
    xs = np.linspace(x0, x1, 4).astype(int)
    ys = np.linspace(y0, y1, 3).astype(int)
    return [(xs[c], ys[r], xs[c+1], ys[r+1]) for r in range(2) for c in range(3)]


def show(frame, result, roi, cells, title, message, ms=0):
    canvas = draw(frame, result, EXPECTED, 1, "final", ms, message, 0, title, roi)
    for name, (x0, y0, x1, y1) in zip(LABELS, cells):
        cv2.rectangle(canvas, (x0, y0), (x1-1, y1-1), (80, 200, 110), 1)
        cv2.putText(canvas, name, (x0+9, y0+23), cv2.FONT_HERSHEY_SIMPLEX, .62, (10, 10, 10), 4, cv2.LINE_AA)
        cv2.putText(canvas, name, (x0+9, y0+23), cv2.FONT_HERSHEY_SIMPLEX, .62, (225, 245, 240), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (5, 5), (1120, 44), (25, 25, 25), -1)
    cv2.putText(canvas, title, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, .78, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, canvas)
    return canvas


def boxes_in_cell(records, cell):
    x0, y0, x1, y1 = cell
    return [box for box in records if x0 <= (box["xmin"] + box["xmax"]) / 2 < x1
            and y0 <= (box["ymin"] + box["ymax"]) / 2 < y1]


def summarize(rows, cells):
    parts = {}
    for label, target, cell in zip(LABELS, TRUTH, cells):
        part = {}
        for key in ("yolo", "final"):
            sequence = [boxes_in_cell(row[key], cell) for row in rows]
            states = [tuple(sorted(box["class_id"] for box in detections)) for detections in sequence]
            scores = {}
            for cid in sorted({cid for state in states for cid in state}):
                values = [box["score"] for dets in sequence for box in dets if box["class_id"] == cid]
                scores[NAMES[cid]] = [round(min(values), 3), round(max(values), 3)]
            part[key] = {
                "states": dict(Counter("+".join(NAMES[cid] for cid in state) or "missing" for state in states)),
                "changes": sum(left != right for left, right in zip(states, states[1:])),
                "empty_frames": [index for index, state in enumerate(states, 1) if not state],
                "unexpected_classes": {index: [NAMES[cid] for cid in state if cid != target]
                                       for index, state in enumerate(states, 1) if any(cid != target for cid in state)},
                "score_ranges": scores,
            }
        parts[label] = part
    return parts


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs/stage3_flicker_trace" / stamp
    profiles = load_profiles(PROFILES)
    profile = profiles[5]
    cells = grid(profile.roi)
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    benchmark = BenchFinal(load_catalog(), config, profiles)
    inspection = benchmark.inspections[5]
    apply = inspection.apply
    raw = []

    def record_raw(frame, result, p90, gain):
        raw[:] = [asdict(box) for box in result.detections]
        return apply(frame, result, p90, gain)

    inspection.apply = record_raw
    source = open_camera("genicam", exposure_us=1900, gain_db=0)
    rounds = {}
    batch = None
    notice = "Place one part in each marked cell"
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1350, 835)
        print(f"Output directory: {out}", flush=True)
        while len(rounds) < 2:
            ok, frame = source.read()
            if not ok or frame is None:
                if cv2.waitKey(10) & 255 in (27, ord("q")):
                    break
                continue
            light = "normal" if not rounds else "weak"
            x0, y0, x1, y1 = profile.roi
            gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            p90 = float(np.percentile(gray, 90))
            ready = p90 >= 200 if light == "normal" else 0 < p90 < inspection.dark_p90
            result, ms = None, 0.0
            if batch is not None and not ready:
                batch = None
                notice = "Light changed during recording. Stabilize it, then press SPACE to retry."
                print(f"Discarded partial {light} block; P90 {p90:g}", flush=True)
            if batch is not None:
                begin = time.perf_counter()
                result = benchmark.infer(frame, f"{light}_{len(batch)+1:02}", EXPECTED, laser_mm=(5, True))
                ms = (time.perf_counter() - begin) * 1000
                counts = Counter(box.class_id for box in result.detections)
                row = {"frame": len(batch)+1, "t_monotonic_s": begin, "p90": p90,
                       "gain": 1.0 if p90 >= inspection.dark_p90 else min(inspection.max_gain, inspection.target_p90 / max(1, p90)),
                       "yolo": list(raw), "final": [asdict(box) for box in result.detections],
                       "measurements": result.measurements, "message": result.message,
                       "verdict": "FAIL / REVIEW" if result.review_required else decide_label(counts, EXPECTED, counts[0])}
                batch.append((frame, row))
                title = f"Recording {light.upper()} {len(batch)}/{FRAMES}  |  P90 {p90:g}"
                notice = result.message
            else:
                title = f"{light.upper()}  |  P90 {p90:g}  |  {'SPACE to record' if ready else 'Adjust lighting'}  |  Q quit"
            canvas = show(frame, result, profile.roi, cells, title, notice, ms)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if batch is not None and len(batch) == FRAMES:
                target = out / light
                target.mkdir(parents=True, exist_ok=False)
                rows = []
                for image, row in batch:
                    save_png(target / f"{row['frame']:02}.png", image)
                    rows.append(row)
                save_png(target / "last_overlay.png", canvas)
                (target / "frames.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                rounds[light] = {"frames": len(rows), "raw_p90": [min(r["p90"] for r in rows), max(r["p90"] for r in rows)],
                                 "gain": [min(r["gain"] for r in rows), max(r["gain"] for r in rows)],
                                 "verdicts": dict(Counter(r["verdict"] for r in rows)), "parts": summarize(rows, cells)}
                summary = {"step": 5, "roi": profile.roi, "calibration_sha256": profile.calibration_sha256,
                           "detector": benchmark.backend.describe(), "expected_counts": EXPECTED, "rounds": rounds}
                (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"Saved {light}: {len(rows)} frames, P90 {rounds[light]['raw_p90']}", flush=True)
                notice, batch = "Normal saved. Dim only the lamp. Keep the parts in place.", None
            elif key == 32 and batch is None:
                if ready:
                    batch = []
                    print(f"Started {light} recording", flush=True)
                else:
                    notice = "Set normal light (P90 >= 200)" if light == "normal" else "Dim the lamp (P90 < 120)"
    finally:
        source.release()
        cv2.destroyAllWindows()
    if len(rounds) == 2:
        print(f"Complete: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
