"""Show the raw ROI and the final detector's input side by side at step 5."""

from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.camera import open_camera
from src.catalog import TARGET_IDS, load_catalog
from src.h1_inspection import H1Inspection
from src.stage3_bench import inspection_for_profile, load_profiles
from tools.live import draw
from tools.live_stage3_bench import BenchWorker


WINDOW = "Step 5 - live low-light comparison"


def render(frame, inspection, expected, result=None, status="Waiting for final", ms=0.0):
    x0, y0, x1, y1 = inspection.roi
    prepared, p90, gain = inspection.prepare(frame)
    raw_roi = frame[y0:y1, x0:x1]
    prepared_roi = prepared[y0:y1, x0:x1]
    shown_roi = prepared_roi
    if result is not None:
        overlay = draw(prepared, result, expected, 1, "final", ms, status, 0, "Step 5", inspection.roi)
        shown_roi = overlay[y0:y1, x0:x1]

    output_p90 = float(np.percentile(cv2.cvtColor(prepared_roi, cv2.COLOR_BGR2GRAY), 90))
    height, width = raw_roi.shape[:2]
    gap, header, footer = 12, 42, 39
    right = width + gap
    canvas = np.full((height + header + footer, right + width, 3), 25, np.uint8)
    canvas[header:header + height, :width] = raw_roi
    canvas[header:header + height, right:] = shown_roi
    light = "WEAK" if gain > 1 else "NORMAL"
    lines = (
        (f"1  Camera ROI  |  P90 {p90:.0f}", (12, 28), (240, 240, 240)),
        (f"2  Final input  |  {light}  |  Gain {gain:.2f}x  |  P90 {output_p90:.0f}",
         (right + 12, 28), (130, 225, 255)),
        (f"Step 5  |  Auto gain below P90 {inspection.dark_p90:g}  |  Q / Esc close",
         (12, header + height + 25), (220, 220, 220)),
        (f"Final detections: {len(result.detections or [])}" if result is not None else status[:84],
         (right + 12, header + height + 25), (220, 220, 220)),
    )
    for label, origin, color in lines:
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return canvas, p90, gain, output_p90


def main():
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    profiles = load_profiles()
    inspection = inspection_for_profile(H1Inspection(config["measurement"]["h1"]), profiles[5])
    expected = dict.fromkeys(TARGET_IDS, 1)
    worker = BenchWorker(load_catalog(), config, profiles)
    source = open_camera("genicam", exposure_us=1900, gain_db=0)
    last_id = None
    last_state = None
    try:
        worker.start()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1320, 540)
        while True:
            ok, frame = source.read()
            if ok and frame is not None:
                now = time.perf_counter()
                worker.submit(frame, now, "final", (5, True), 0, expected)
                snapshot = worker.snapshot()
                if snapshot and now - snapshot[2] <= 1.0:
                    fid, frame, _, _, _, result, status, ms = snapshot
                else:
                    fid, result, status, ms = None, None, "Waiting for final", 0.0
                if fid is None or fid != last_id:
                    last_id = fid
                    canvas, p90, gain, output_p90 = render(frame, inspection, expected, result, status, ms)
                    cv2.imshow(WINDOW, canvas)
                    state = (gain > 1, result is not None, status.startswith("error:"))
                    if state != last_state:
                        print(f"Displayed step 5 | raw P90 {p90:g} | gain {gain:.2f}x | output P90 {output_p90:g}"
                              f" | {status}", flush=True)
                        if result is not None:
                            names = [d.class_id for d in (result.detections or [])]
                            print(f"Final class IDs: {names}", flush=True)
                        last_state = state
            if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")):
                break
            if last_state is not None and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        worker.running = False
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
