"""Collect two normal-light orientations of each H1 development scene."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.camera import open_camera
from tools.collect_dataset import Session, get_frame, load_geometry, load_plan, lock_output, preview


WINDOW = "H1 short screws - normal light"
VIEWS = ("L1A", "L1B")
SETTINGS = SimpleNamespace(step=5, exposure_us=1900, gain_db=0, laser_mm=None,
                           single_round=False, mixed_round=False, noncat_round=False, test_round=False)
PLAN = ROOT / "data/scene_plan_stage3_h1_short_screw_dev.csv"
OUT = ROOT / "data/stage3/dev/h1_short_screw"


def capture_pairs(session, rows, geometry, source):
    size, roi, _ = geometry
    x0, y0, x1, y1 = roi
    first = True
    announced = False
    for index, row in enumerate(rows, start=1):
        start = session.unfinished_view(row)
        if start is None:
            continue
        for pose in range(start, len(VIEWS)):
            tag = VIEWS[pose]
            note = row["note"] if pose == 0 else row["pose_b"]
            shot = {**row, "note": note}
            title = f"H1 normal light   {index}/{len(rows)}   {row['scene_id']}   {row['group']}   View {'AB'[pose]}"
            print(title, note, flush=True)
            armed = first and pose == 0
            while True:
                frame = get_frame(source, size)
                gray = cv2.cvtColor(frame[y0:y1:4, x0:x1:4], cv2.COLOR_BGR2GRAY)
                controls = "SPACE save | Q quit" if armed else "Prepare this view | N ready | Q quit"
                canvas = preview(frame, roi, row, tag,
                                 f"ROI P90 {np.percentile(gray, 90):.0f} | {note}",
                                 headline=title, controls=controls)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(20) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if not announced:
                    print(f"Live preview ready. ROI xyxy: {roi}", flush=True)
                    announced = True
                if key in (ord("n"), ord("N")):
                    armed = True
                elif key == 32 and armed:
                    session.save(frame, shot, tag, geometry, SETTINGS)
                    break
            first = False
    print("Normal-light paired round complete", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = list(load_plan(PLAN).values())
    geometry = load_geometry(ROOT / "calib/stage3_steps/height_profiles.json", SETTINGS.step)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".capture.lock").open("a+b") as token:
        lock_output(token)
        session = Session(OUT)
        if all(session.unfinished_view(row) is None for row in rows):
            print("All normal-light pairs have already been captured", flush=True)
            return 0
        source = open_camera("genicam", width=geometry[0][0], height=geometry[0][1],
                             exposure_us=SETTINGS.exposure_us, gain_db=SETTINGS.gain_db)
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 960, 768)
            capture_pairs(session, rows, geometry, source)
        finally:
            source.release()
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
