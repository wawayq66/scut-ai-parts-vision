"""Record a measured checkerboard at one laser height, from camera or a PNG."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.camera import open_camera
from src.imaging import imread_unicode
from src.metric_calibration import fit_grid


def capture(exposure_us, gain_db):
    camera = open_camera("genicam", exposure_us=exposure_us, gain_db=gain_db)
    name = "Calibration - SPACE capture, q cancel"
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if ok:
                cv2.imshow(name, frame)
            key = cv2.waitKey(10) & 255
            if key in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == 32 and ok:
                return frame.copy()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="original resolution image, omit for GenICam")
    parser.add_argument("--laser-mm", type=float, required=True)
    parser.add_argument("--pitch-mm", type=float, required=True, help="measured inner-corner spacing")
    parser.add_argument("--columns", type=int, default=9, help="inner corners across")
    parser.add_argument("--rows", type=int, default=6, help="inner corners down")
    parser.add_argument("--exposure-us", type=float, default=1900)
    parser.add_argument("--gain-db", type=float, default=0)
    parser.add_argument("--out", type=Path, default=Path("calib/stage3.json"))
    parser.add_argument("--replace", action="store_true", help="replace the sample at the same reading")
    args = parser.parse_args()
    if (min(args.columns, args.rows) < 3 or not math.isfinite(args.pitch_mm)
            or not math.isfinite(args.laser_mm) or min(args.pitch_mm, args.laser_mm) <= 0):
        parser.error("use positive readings and at least 3 x 3 inner corners")
    frame = (imread_unicode(args.image) if args.image
             else capture(args.exposure_us, args.gain_db))
    if frame is None:
        parser.exit(1, "No calibration frame recorded.\n")
    try:
        sample = fit_grid(frame, args.columns, args.rows, args.pitch_mm, args.laser_mm)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    if sample["grid_max_mm"] > 0.4:
        parser.exit(1, f"Grid max residual {sample['grid_max_mm']:.3f} mm exceeds 0.4 mm. Check board and optics.\n")
    setup = {"version": 1, "image_size": list(frame.shape[1::-1]),
             "board": {"columns": args.columns, "rows": args.rows, "pitch_mm": args.pitch_mm}}
    doc = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {**setup, "samples": []}
    if any(doc.get(key) != val for key, val in setup.items()):
        parser.error("existing file has different image size or board")
    previous = [row for row in doc["samples"] if row["laser_mm"] == args.laser_mm]
    if previous and not args.replace:
        parser.error("reading already recorded; pass --replace to update it")
    doc["samples"] = sorted([row for row in doc["samples"] if row not in previous] + [sample],
                            key=lambda row: row["laser_mm"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stem = f"{args.out.stem}_{args.laser_mm:g}mm"
    image = args.out.with_name(f"{stem}.png")
    cv2.imencode(".png", frame)[1].tofile(image)
    sample["image"] = image.name
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp.replace(args.out)
    print(f"{args.laser_mm:g} mm | grid RMS {sample['grid_rms_mm']:.3f} mm | {args.out}")


if __name__ == "__main__":
    main()
