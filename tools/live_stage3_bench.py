"""Live development console for the three calibrated positions."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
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
from src.imaging import imread_unicode
from src.stage3_bench import BenchFinal, BoardCheck, PROFILES_PATH, load_profiles
from src.stage3_reviewed import ReviewedBench, ReviewedResult
from tools.live import Worker
from tools.stage3_display import render


WINDOW = "Group 03 - Component Inspection"
KEYS = "3 / 5 / 7  Height     F  Check board     Tab  Select part     +/-  Target     S  Save     Q  Quit"
BOARD_KEYS = "3 / 5 / 7  Height     Enter  Confirm board check     S  Save     Q  Quit"


class BenchWorker(Worker):
    def __init__(self, catalog, config, profiles, *, reviewed=False):
        super().__init__(catalog, config, "final")
        self.profiles = profiles
        self.final_backend = ReviewedBench if reviewed else BenchFinal

    def _backend(self):
        if self.model_id == "final" and self.model_id not in self.backends:
            self.backends[self.model_id] = self.final_backend(self.catalog, self.config, self.profiles)
        return super()._backend()


def mark_uncovered(canvas, foreground):
    color = (75, 165, 255)
    label = "REVIEW: uncovered contour"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), _ = cv2.getTextSize(label, font, .52, 1)
    for component in foreground:
        x0, y0, x1, y1 = component["box"]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        top = y1+4 if y1+height+12 < canvas.shape[0] else max(0, y0-height-11)
        cv2.rectangle(canvas, (x0, top), (x0+width+8, top+height+8), (25, 25, 25), -1)
        cv2.putText(canvas, label, (x0+4, top+height+2), font, .52, color, 1, cv2.LINE_AA)


def save_snapshot(out, frame, canvas, step, model, result, board_status, expected, *, profile=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=True)
    for label, image in (("raw", frame), ("overlay", canvas)):
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise OSError("Cannot encode bench snapshot")
        (out / f"{stamp}_{label}.png").write_bytes(buf.tobytes())
    doc = {"stage_step": step, "model": model, "board_check": board_status,
           "expected_counts": expected, "objects": None}
    if profile:
        doc.update(calibration_sha256=profile.calibration_sha256, rig_setting=profile.name,
                   roi_xyxy_px=profile.roi)
    if result is not None:
        doc["objects"] = result.measurements
        doc["detections"] = [vars(det) for det in result.detections or []]
        doc["status"] = result.message
        if isinstance(result, ReviewedResult):
            doc["uncovered_foreground"] = result.uncovered_foreground
    (out / f"{stamp}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stamp} at step {step}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=(3,5,7,12), default=5)
    parser.add_argument("--height-profiles", type=Path)
    parser.add_argument("--reviewed", action="store_true",
                        help="use the demonstration candidate with head-width and washer-OD review")
    parser.add_argument("--image", type=Path, help="offline UI check on one saved image")
    parser.add_argument("--record", type=Path, help="path for the MP4 started by pressing R")
    parser.add_argument("--review-min-area-mm2", type=float, default=18.0,
                        help="minimum unmatched-contour area for the live reviewed candidate")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/stage3_bench_live")
    args = parser.parse_args(argv)
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        parser.error("--record needs a new .mp4 path")
    if not math.isfinite(args.review_min_area_mm2) or args.review_min_area_mm2 <= 0:
        parser.error("--review-min-area-mm2 must be a positive finite area")
    default_profiles = ROOT / "calib/stage3_bench_field/height_profiles.json" if args.reviewed else PROFILES_PATH
    profiles = load_profiles(args.height_profiles or default_profiles)
    if args.step not in profiles or (args.step == 12 and not args.reviewed):
        parser.error("Step 12 requires reviewed mode and saved step 12 calibration")
    checker = BoardCheck(profiles)
    config = yaml.safe_load((ROOT / "configs/stage3.yaml").read_bytes())
    if args.reviewed:
        config["inference"]["uncovered_min_area_mm2"] = args.review_min_area_mm2
        print(f"Live unmatched-contour floor: {args.review_min_area_mm2:g} mm2", flush=True)
    if not Path(config["measurement"]["weights"]).is_file():
        parser.error("Run from the project directory to resolve the archived checkpoints")
    expected = dict.fromkeys(TARGET_IDS, 1)
    step, model, selected = args.step, "final", 1
    focus, head_width, waiting_for_clear = args.image is None, args.reviewed, False
    if step == 12:
        focus = False
    final_label = "reviewed" if args.reviewed else "final"
    keys = KEYS if args.reviewed else KEYS + "     W  Head width"
    if step == 12:
        keys = keys.replace("3 / 5 / 7  Height", "Fixed step 12")
    still = imread_unicode(args.image) if args.image else None
    if args.image and (still is None or still.shape != (1024,1280,3)):
        parser.error("The offline image must be an original 1280x1024 color frame")
    source = None if args.image else open_camera("genicam", exposure_us=1900, gain_db=0)
    worker = BenchWorker(load_catalog(), config, profiles, reviewed=args.reviewed)
    worker.start()
    revision, shown, timings = 0, -1, []
    board_status = None
    checked_on = 0.0
    announced = False
    video = None
    video_started = None
    video_frames = 0
    video_fps = 15
    last_camera_frame = None
    frame_missing = False
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1320, 900)
        while True:
            ok, frame = source.read() if source else (True, still)
            now = time.perf_counter()
            result, status, ms = None, "Waiting for a fresh result", 0.0
            profile = profiles[step]
            display_model = final_label if model == "final" else model
            model_title = "STAGE 2 REFERENCE" if model == "baseline1" else "STAGE 3 IMPROVED"
            timing_sample = None
            live_gap = source is not None and (not ok or frame is None or not frame.any())
            if live_gap:
                if not frame_missing:
                    reason = getattr(source, "last_error", None) if not ok else "empty or zero-valued frame"
                    print(f"Camera frame unavailable: {reason or 'no buffer received'}", flush=True)
                    revision += 1
                frame_missing = True
                ok = False
                frame = last_camera_frame
                status = "Last image held. Counts paused."
            elif source is not None:
                if frame_missing:
                    print("Fresh camera frames resumed", flush=True)
                frame_missing = False
                last_camera_frame = frame
            if frame is None:
                frame = np.zeros((1024,1280,3), np.uint8)
                status = "Waiting for the camera"
            if ok and not announced:
                print(f"Preview ready. Step {step}. ROI {profile.roi}", flush=True)
                announced = True
            if focus and ok:
                if board_status is None or now - checked_on >= 0.18:
                    board_status = checker.inspect(frame, profile)
                    checked_on = now
                canvas = render(frame, profile, None, expected, selected, model_title, status, ms,
                                BOARD_KEYS, board=board_status)
            else:
                valid = False
                if waiting_for_clear and ok and now-checked_on >= 0.18:
                    markers, _ = checker.read_markers(frame)
                    waiting_for_clear = bool(markers)
                    checked_on = now
                if ok and waiting_for_clear:
                    status = "Remove the ArUco board to start inspection"
                elif ok:
                    worker.submit(frame, now, model, (step, head_width), revision, expected)
                    snapshot = worker.snapshot()
                    valid = bool(snapshot and snapshot[3:5] == (model, revision) and now - snapshot[2] <= 2)
                    if valid:
                        fid, frame, available_at, _, _, result, status, ms = snapshot
                width_state = "off"
                if head_width and model == "final":
                    if result is None:
                        width_state = "waiting"
                    else:
                        width_state = "inactive" if "head width inactive" in result.message else "on"
                checks_text = f"Head width: {width_state}" if model == "final" else ""
                display_frame = frame
                if isinstance(result, ReviewedResult):
                    display_frame = result.prepared_frame
                    checks = []
                    for label, key in (("HW", "head_width_check"), ("OD", "washer_outer_diameter_check")):
                        measured = [obj[key] for obj in result.measurements if key in obj]
                        checks.append(f"{label} {sum(item['status'] == 'ok' for item in measured)}/{len(measured)}")
                    checks_text = "   /   ".join(checks)
                active_keys = keys
                if args.record and not waiting_for_clear:
                    active_keys += "     REC" if video is not None else "     R  Record"
                canvas = render(display_frame, profile, result, expected, selected, model_title,
                                status, ms, active_keys, offline=source is None, remove_board=waiting_for_clear,
                                checks=checks_text, calibrated=bool(board_status and board_status["ready"]),
                                frame_missing=frame_missing)
                if valid and source and result and result.status=="ok" and fid != shown:
                    shown = fid
                    timing_sample = (step, display_model, int(head_width), fid, available_at)
            cv2.imshow(WINDOW, canvas)
            if timing_sample:
                timings.append((*timing_sample[:-1],
                                round((time.perf_counter()-timing_sample[-1])*1000,3)))
            if video is not None:
                due = int((time.perf_counter() - video_started) * video_fps) + 1
                while video_frames < due:
                    video.write(canvas)
                    video_frames += 1
            key = cv2.waitKey(10 if not source else 1) & 255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE) < 1:
                break
            if step != 12 and key in (ord("3"),ord("5"),ord("7")) and int(chr(key)) != step:
                step, focus, board_status = int(chr(key)), bool(source), None
                waiting_for_clear = False
                revision += 1
            elif key in (ord("f"),ord("F")) and not focus and source:
                focus, board_status = True, None
                waiting_for_clear = False
                revision += 1
            elif key in (10,13) and focus and ok:
                board_status = checker.inspect(frame, profile)
                if board_status["ready"]:
                    board_canvas = render(frame, profile, None, expected, selected, model_title,
                                          "", 0, BOARD_KEYS, board=board_status)
                    save_snapshot(args.out,frame,board_canvas,step,display_model,None,board_status,
                                  expected,profile=profile)
                    focus = False
                    waiting_for_clear = True
                    revision += 1
            elif key in (ord("1"),ord("4")) and not focus:
                model = "baseline1" if key == ord("1") else "final"
                revision += 1
            elif key in (ord("w"),ord("W")) and not focus and not args.reviewed:
                head_width = not head_width
                revision += 1
            elif key in (ord("r"),ord("R")) and args.record and video is None and result and result.status == "ok":
                args.record.parent.mkdir(parents=True, exist_ok=True)
                video = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), video_fps,
                                        (canvas.shape[1], canvas.shape[0]))
                if not video.isOpened():
                    video.release()
                    video = None
                    print(f"Could not open MP4 recorder: {args.record}", flush=True)
                else:
                    video_started = time.perf_counter()
                    print(f"Recording to {args.record}", flush=True)
            elif key == 9:
                selected = selected % 5 + 1
            elif key in (ord("+"),ord("=")):
                expected[selected] += 1
            elif key in (ord("-"),ord("_")):
                expected[selected] = max(0, expected[selected]-1)
            elif key in (ord("s"),ord("S")) and ok:
                save_snapshot(args.out,frame,canvas,step,display_model,result,board_status,
                              expected,profile=profile)
    finally:
        worker.running = False
        if video is not None:
            video.release()
            print(f"Video saved to {args.record} ({video_frames} frames)", flush=True)
        if source:
            source.release()
        cv2.destroyAllWindows()
        if timings:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / datetime.now(timezone.utc).strftime("live_timing_%Y%m%dT%H%M%S%fZ.csv")
            with path.open("w",newline="",encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["step","model_id","head_width_requested","frame_id","capture_available_to_imshow_ms"])
                writer.writerows(timings)
            print(f"Timing saved to {path}",flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
