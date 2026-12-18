#!/usr/bin/env python
"""Live inspection window: camera in, boxes + counts + PASS/FAIL out.

`predict.py` is the submission interface and works on folders. This is the demo
counterpart: the same backends, the same decision rule, driven by the camera, so
a viewer can see the frames are new and that changing the requested counts
changes the verdict without retraining.

Inference runs in a worker thread. A single-threaded loop that calls the model
between `imshow` calls stops repainting while the model runs, and on the first
frame -- CUDA context creation takes seconds -- the window looks frozen. Keeping
the UI thread free means the preview never stalls, whatever the model costs.

    python tools/live.py --model baseline1 --counts 1=2,2=2,3=2,4=2,5=2

Keys
----
    1 / 2 / 3 / 4  switch baseline1 / baseline2 / baseline3 / final
    h              enter the laser reading in mm and press Enter
    Tab            select which class +/- edits
    + / -          expected count for the selected class
    r              reset all expected counts to 0
    s              save a snapshot of the current frame with overlays
    q / ESC        quit (prints median / P95 latency and writes a CSV)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backends import get_backend  # noqa: E402
from src.camera import open_camera  # noqa: E402
from src.catalog import TARGET_IDS, load_catalog  # noqa: E402
from src.decision import decide_label  # noqa: E402
from src.imaging import imread_unicode  # noqa: E402

WINDOW = "live inspection"
COLORS = {0: (0, 0, 255), 1: (0, 200, 0), 2: (255, 128, 0),
          3: (255, 0, 255), 4: (0, 215, 255), 5: (200, 200, 0)}
NAMES = {0: "non_catalogue", 1: "long_screw", 2: "thick_screw",
         3: "thin_screw", 4: "hex_nut", 5: "flat_washer"}


def parse_counts(text: str) -> dict[int, int]:
    out = {c: 0 for c in TARGET_IDS}
    if text:
        for part in text.split(","):
            k, _, v = part.partition("=")
            out[int(k.strip())] = int(v.strip())
    return out


class Worker(threading.Thread):
    """Runs the selected backend on the newest frame, never blocking the UI."""

    def __init__(self, catalog, config, model_id):
        super().__init__(daemon=True)
        self.catalog, self.config = catalog, config
        self.model_id = model_id
        self.backends: dict[str, object] = {}
        self.request = None
        self.frame_id = 0
        self.result = None
        self.lock = threading.Lock()
        self.running = True

    def _backend(self):
        if self.model_id not in self.backends:
            self.backends[self.model_id] = get_backend(self.model_id, self.catalog, self.config)
        return self.backends[self.model_id]

    def submit(self, frame, available_at, model_id, laser_mm, revision, expected):
        with self.lock:
            self.frame_id += 1
            self.request = (self.frame_id, frame, available_at, model_id, laser_mm, revision, expected.copy())

    def snapshot(self):
        with self.lock:
            return self.result

    def run(self):
        warmed, failures = set(), {}
        zero = dict.fromkeys(TARGET_IDS, 0)
        last_id = -1
        while self.running:
            with self.lock:
                request = self.request
            if request is None or request[0] == last_id:
                time.sleep(0.004)
                continue
            fid, frame, available_at, self.model_id, laser_mm, revision, expected = request
            last_id = fid
            if self.model_id not in warmed and self.model_id not in failures:
                try:
                    backend = self._backend()
                    backend.infer(np.zeros_like(frame), "warmup", getattr(backend, "supported_counts", zero))
                    warmed.add(self.model_id)
                    continue
                except Exception as exc:
                    failures[self.model_id] = str(exc)
            t0 = time.perf_counter()
            res, status = None, ""
            try:
                if self.model_id in failures:
                    raise RuntimeError(failures[self.model_id])
                backend = self._backend()
                kwargs = {"laser_mm": laser_mm} if self.model_id == "final" else {}
                res = backend.infer(frame, f"live_{fid}", expected, **kwargs)
                # Ultralytics copies boxes to CPU, and its empty-box path can
                # bypass that copy. Explicitly synchronize both paths.
                model = getattr(backend, "model", None)
                device = getattr(getattr(model, "predictor", None), "device", None)
                if getattr(device, "type", None) == "cuda":
                    import torch
                    torch.cuda.synchronize(device)
                status = res.message if res.measurements is not None or res.detections is None else res.status
            except Exception as exc:
                res, status = None, f"error: {exc}"
            ms = (time.perf_counter() - t0) * 1000.0
            with self.lock:
                self.result = (fid, frame, available_at, self.model_id, revision, res, status, ms)


def draw(frame, result, expected, selected, model_id, lat_ms, status, fps, height_text, roi=None):
    detections = (result.detections or []) if result else []
    measurements = result.measurements if result else None
    h, w = frame.shape[:2]
    show_counts = model_id != "baseline3"
    panel_w = 370
    img = cv2.copyMakeBorder(frame, 0, 0, 0, panel_w, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    observed = Counter(d.class_id for d in detections)
    if roi is not None:
        x0, y0, x1, y1 = roi
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (70, 215, 120), 1)

    for i, d in enumerate(detections):
        audit = measurements[i] if measurements else None
        review = audit and audit["review"]
        c = (75, 165, 255) if review else COLORS.get(d.class_id, (255, 255, 255))
        x0, y0, x1, y1 = (int(d.xmin), int(d.ymin), int(d.xmax), int(d.ymax))
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        tag = f"{NAMES.get(d.class_id, d.class_id)} {d.score:.2f}"
        if review:
            tag = f"REVIEW | YOLO {tag}"
        elif audit and audit["model_class_id"] != d.class_id:
            tag = f"{NAMES[d.class_id]} | YOLO {NAMES[audit['model_class_id']]} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x0, max(0, y0 - th - 6)), (x0 + tw + 4, y0), c, -1)
        cv2.putText(img, tag, (x0 + 2, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        if measurements:
            cv2.putText(img, f"#{i + 1}", (x0, min(h - 4, y1 + 17)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, c, 2, cv2.LINE_AA)

    rows = 7
    cv2.putText(img, model_id, (w + 8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    for i, cid in enumerate(TARGET_IDS):
        y = 46 + i * 26
        mark = ">" if cid == selected else " "
        got, want = observed.get(cid, 0), expected.get(cid, 0)
        colour = (120, 255, 120) if show_counts and got == want else (120, 180, 255)
        count = f"{got} / {want}  ({got-want:+d})" if show_counts else f"-- / {want}"
        cv2.putText(img, f"{mark}{NAMES[cid]:<12s} {count}",
                    (w + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    nc = observed.get(0, 0)
    cv2.putText(img, f" non_catalogue {nc}" if show_counts else " non_catalogue --", (w + 8, 46 + 5 * 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 255) if nc else (180, 180, 180), 1, cv2.LINE_AA)

    if not result or result.status != "ok":
        label = "WAIT"
    elif result.detections is None:
        label = result.image_label or "WAIT"
    elif result.review_required:
        label = "FAIL / REVIEW"
    else:
        label = decide_label(observed, expected, nc) or "WAIT"
    colour = (0, 200, 0) if label == "PASS" else (0, 0, 255)
    cv2.putText(img, label, (w + 8, 30 + 26 * rows - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, colour, 2, cv2.LINE_AA)

    cv2.putText(img, height_text, (w + 8, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 230, 140), 1, cv2.LINE_AA)
    fields = {"head_length": "head L", "head_width": "head W", "shank_length": "shank L",
              "shank_diameter": "shank D", "overall_length": "total L",
              "outer_diameter": "OD", "inner_diameter": "ID", "across_flats": "AF"}
    if measurements:
        cv2.putText(img, "Dimensions (mm)", (w + 8, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 205, 205), 1, cv2.LINE_AA)
    y = 283
    for i, item in enumerate(measurements or [], start=1):
        if y + 42 > h:
            cv2.putText(img, "More objects in saved JSON", (w + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1, cv2.LINE_AA)
            break
        dims = item["dimensions_mm"]
        status_text = "review" if item["review"] else item["status"]
        lines = [f"#{i} {NAMES[item['final_class_id']]} | {status_text}"]
        if dims:
            values = [f"{fields[k]} {v:.2f}" for k, v in dims.items()]
            lines.extend("   ".join(values[k:k + 3]) for k in range(0, len(values), 3))
        if item["note"] and (not dims or item["review"] or item["model_class_id"] != item["final_class_id"]):
            lines.append(item["note"][:44])
        for line in lines:
            cv2.putText(img, line, (w + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                        (190, 220, 255) if item["review"] else (225, 225, 225), 1, cv2.LINE_AA)
            y += 18
        y += 6
    info = f"{status[:95]}  infer {lat_ms:.0f} ms  ui {fps:.0f} fps"
    for dx, col, th in ((0, (0, 0, 0), 3), (0, (255, 255, 255), 1)):
        cv2.putText(img, info, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th, cv2.LINE_AA)
    height_key = "h laser (mm)   " if roi is None else ""
    hint = f"1 baseline1   4 final   {height_key}Tab class   +/- count   s save   q quit"
    for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, hint, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
    return img


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    models = ("baseline1", "baseline2", "baseline3", "final")
    p.add_argument("--model", default="baseline1", choices=models)
    p.add_argument("--kind", default="auto", choices=["auto", "genicam", "cv"])
    p.add_argument("--exposure-us", type=float, default=1900.0)
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--counts", default="", help="e.g. 1=2,2=2,3=2,4=2,5=2")
    p.add_argument("--catalog", default=str(ROOT / "configs" / "class_catalog.yaml"))
    p.add_argument("--config", default=str(ROOT / "configs" / "stage3.yaml"))
    p.add_argument("--timing-csv", default="reports/live_timing.csv")
    p.add_argument("--calibration", help="height-indexed calibration JSON")
    p.add_argument("--final-weights", help="override final checkpoint, e.g. baseline1.pt for bring-up")
    p.add_argument("--laser-mm", type=float, help="initial laser reading in mm")
    p.add_argument("--image", help="offline window check using a still image; no live timing is exported")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    catalog = load_catalog(args.catalog)
    with open(args.config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    metric = config.setdefault("measurement", {})
    if args.calibration:
        metric["file"] = args.calibration
        metric.pop("h1", None)
    if args.final_weights:
        metric["weights"] = args.final_weights
    laser = args.laser_mm if args.laser_mm is not None else metric.get("laser_mm")
    if laser is not None and (not math.isfinite(float(laser)) or float(laser) <= 0):
        p.error("laser reading must be a positive number in mm")
    h1 = metric.get("h1")
    roi = (json.loads(Path(h1["calibration"]).read_bytes())["recommended_roi_xyxy_px"]
           if h1 else None)
    expected = parse_counts(args.counts)
    selected = 1

    still = imread_unicode(args.image) if args.image else None
    if args.image and still is None:
        p.error(f"could not read {args.image}")
    source = None if args.image else open_camera(args.kind, exposure_us=args.exposure_us, gain_db=args.gain_db)
    print("source:", source.description if source else f"OFFLINE {args.image}")
    print("expected:", expected)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW, 40, 40)
    worker = Worker(catalog, config, args.model)
    worker.start()
    latencies = defaultdict(list)
    t_prev, fps = time.perf_counter(), 0.0
    model_id, revision, shown_id = args.model, 0, -1
    editing, edit_error = None, ""
    try:
        while True:
            ok, frame = source.read() if source else (True, still)
            now = time.perf_counter()
            if not ok or frame is None:
                frame = np.zeros((720, 900, 3), np.uint8)
                snapshot = None
            else:
                worker.submit(frame, now, model_id, laser, revision, expected)
                snapshot = worker.snapshot()
            valid = snapshot and snapshot[3:5] == (model_id, revision) and editing is None
            result, status, ms = None, "Waiting for current model / height" if ok else "Camera frame unavailable", 0
            if valid:
                fid, frame, available_at, _, _, result, status, ms = snapshot
                if now - available_at > 2.0:
                    valid, result, status = False, None, "Waiting for fresh inference"
            dt = now - t_prev
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
            t_prev = now
            height_text = (f"Laser mm > {editing}_  {edit_error or '[Enter] apply'}" if editing is not None
                           else f"Laser: {float(laser):g} mm  [h] edit" if laser is not None
                           else "Laser: -- mm  [h] enter reading")
            if roi is not None:
                height_text = "H1 | fixed step 5 calibration"
            if not source:
                status = "OFFLINE IMAGE | " + status
            display = draw(frame, result, expected, selected, model_id, ms, status, fps, height_text, roi)
            cv2.imshow(WINDOW, display)
            if source and valid and result and result.status == "ok" and fid != shown_id:
                latencies[model_id].append((fid, (time.perf_counter() - available_at) * 1000.0))
                shown_id = fid
            raw = cv2.waitKey(10 if args.image else 1)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if raw < 0:
                continue
            key = raw & 0xFF
            if editing is not None:
                if key in (13, 10):
                    try:
                        value = float(editing)
                        if not math.isfinite(value) or value <= 0:
                            raise ValueError
                    except ValueError:
                        edit_error = "Enter positive mm"
                    else:
                        laser, editing = value, None
                        revision += 1
                elif key == 27:
                    editing = None
                elif key in (8, 127):
                    editing, edit_error = editing[:-1], ""
                elif chr(key) in "0123456789." and len(editing) < 10:
                    editing, edit_error = editing + chr(key), ""
                continue
            if key in (ord("q"), 27):
                break
            elif chr(key) in "1234":
                model_id = models[int(chr(key)) - 1]
                revision += 1
            elif key == ord("h") and roi is None:
                editing, edit_error = "", ""
            elif key == 9:
                selected = selected % 5 + 1
            elif key in (ord("+"), ord("=")):
                expected[selected] += 1
                revision += int(model_id == "baseline3")
                print("expected:", expected)
            elif key in (ord("-"), ord("_")):
                expected[selected] = max(0, expected[selected] - 1)
                revision += int(model_id == "baseline3")
                print("expected:", expected)
            elif key == ord("r"):
                expected = {c: 0 for c in TARGET_IDS}
                revision += int(model_id == "baseline3")
                print("expected reset")
            elif key == ord("s"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                out = ROOT / "reports" / f"live_snapshot_{stamp}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", display)[1].tofile(out)
                if result and result.measurements is not None:
                    out.with_suffix(".json").write_text(json.dumps({
                        "model_id": model_id, "laser_mm": laser, "expected_counts": expected,
                        "review_required": result.review_required, "objects": result.measurements,
                    }, indent=2), encoding="utf-8")
                print("snapshot ->", out)
    finally:
        worker.running = False
        if source:
            source.release()
        cv2.destroyAllWindows()

    if latencies:
        out = Path(args.timing_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["model_id", "frame_id", "capture_available_to_imshow_ms"])
            for model, samples in latencies.items():
                writer.writerows((model, fid, round(ms, 3)) for fid, ms in samples)
                values = [ms for _, ms in samples]
                print(f"{model}: n={len(values)} median {np.median(values):.1f} ms  "
                      f"P95 {np.percentile(values, 95):.1f} ms"
                      + ("  [need 20+ live frames]" if len(values) < 20 else ""))
        print("timing ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
