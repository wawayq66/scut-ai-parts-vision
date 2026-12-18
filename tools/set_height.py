#!/usr/bin/env python
"""Find the repeatable camera height using a reference ruler.

The nominal working distance is quoted as 200 mm, but that number cannot be
dialled in with a tape measure: the thin-lens formulas use the object distance
from the front principal plane, which sits somewhere inside the barrel. What we
can control and repeat is *what the frame sees*. So:

  1. lay a reference ruler on the table, centred under the lens;
  2. slide the camera until the reference length spans 97% of the frame width;
  3. measure the two end marks on screen;
  4. record the mechanical distance (lens front -> table) as the H1 stop.

Step 2 and 3 give px/mm directly, which is the number every downstream metric
measurement depends on. The focal length, sensor size and nominal WD never enter
the calculation.

    # first run: see what the camera reports and what can be locked
    python tools/set_height.py --probe

    # find the height
    python tools/set_height.py --ref-mm 200 --height-mm 210

    # remember the result
    python tools/set_height.py --ref-mm 200 --height-mm 210 \
        --save calib/height_H1.json --snapshot calib/height_H1.png

Keys
----
    SPACE   freeze / unfreeze
    click   while frozen, click the two ends of the reference span
    c       clear the two points
    g       toggle the guide lines
    s       save a snapshot and a JSON record
    q / ESC quit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera import open_camera  # noqa: E402

# The reference span should cover this fraction of the frame width. 200 mm of a
# 205 mm field of view is 97.6%; we use 97% so the marks stay inside the frame.
SPAN_FRACTION = 0.97

GUIDE_LEFT = (1.0 - SPAN_FRACTION) / 2.0
GUIDE_RIGHT = 1.0 - GUIDE_LEFT

WINDOW = "set_height"


class State:
    def __init__(self, ref_mm: float, height_mm: float | None,
                 expect_px_per_mm: float | None = None, tol_pct: float = 0.3):
        self.ref_mm = ref_mm
        self.height_mm = height_mm
        self.expect_px_per_mm = expect_px_per_mm
        self.tol_pct = tol_pct
        self.points: list[tuple[int, int]] = []
        self.frozen = False
        self.frame: np.ndarray | None = None
        self.show_guides = True
        self.result: dict | None = None

    def clear(self):
        self.points.clear()
        self.result = None

    def measure(self, width: int, height: int) -> dict:
        (x0, y0), (x1, y1) = self.points
        span_px = float(np.hypot(x1 - x0, y1 - y0))
        target_px = SPAN_FRACTION * width
        px_per_mm = span_px / self.ref_mm
        fov_w = width / px_per_mm
        fov_h = height / px_per_mm
        out = {
            "ref_mm": self.ref_mm,
            "span_px": round(span_px, 2),
            "target_span_px": round(target_px, 2),
            "px_per_mm": round(px_per_mm, 4),
            "fov_w_mm": round(fov_w, 1),
            "fov_h_mm": round(fov_h, 1),
            "frame_w": width,
            "frame_h": height,
        }
        if self.height_mm is not None:
            # px/mm scales as 1/distance, so the distance that puts the reference
            # span on the guides is the current distance times span/target.
            new_h = self.height_mm * span_px / target_px
            out["height_now_mm"] = self.height_mm
            out["height_suggest_mm"] = round(new_h, 1)
            out["move_mm"] = round(new_h - self.height_mm, 1)
        if self.expect_px_per_mm:
            dev_pct = (px_per_mm - self.expect_px_per_mm) / self.expect_px_per_mm * 100.0
            out["expect_px_per_mm"] = self.expect_px_per_mm
            out["deviation_pct"] = round(dev_pct, 3)
            out["within_tol"] = abs(dev_pct) <= self.tol_pct
        self.result = out
        return out


def draw(frame: np.ndarray, st: State) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    if st.show_guides:
        for frac, colour in ((GUIDE_LEFT, (0, 200, 255)), (GUIDE_RIGHT, (0, 200, 255))):
            x = int(round(frac * (w - 1)))
            cv2.line(img, (x, 0), (x, h - 1), colour, 1)
        cv2.line(img, (0, h // 2), (w - 1, h // 2), (90, 90, 90), 1)

    for i, (x, y) in enumerate(st.points):
        cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        cv2.putText(img, f"P{i + 1}", (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    if len(st.points) == 2:
        cv2.line(img, st.points[0], st.points[1], (0, 0, 255), 1)

    lines = [
        f"span target: {SPAN_FRACTION * 100:.0f}% of width",
        "SPACE freeze | click 2 ends | c clear | g guides | s save | q quit",
    ]
    if st.result:
        r = st.result
        lines.insert(0, f"span={r['span_px']:.1f}px  {r['px_per_mm']:.3f} px/mm  "
                        f"FOV {r['fov_w_mm']:.0f}x{r['fov_h_mm']:.0f}mm")
        if "move_mm" in r:
            d = r["move_mm"]
            verb = "LOWER" if d < 0 else ("RAISE" if d > 0 else "OK, do not move")
            lines.insert(1, f"{verb} by {abs(d):.1f} mm")
        if "deviation_pct" in r:
            verdict = "PASS" if r["within_tol"] else "FAIL"
            lines.insert(1, f"scale check {verdict}: {r['deviation_pct']:+.2f}% "
                            f"vs {r['expect_px_per_mm']:.3f} px/mm")
    for i, text in enumerate(lines):
        y = 22 + i * 24
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if st.frozen:
        cv2.circle(img, (w - 22, 22), 8, (0, 0, 255), -1)
    return img


def on_mouse(event, x, y, flags, st: State):
    if event != cv2.EVENT_LBUTTONDOWN or not st.frozen:
        return
    if len(st.points) >= 2:
        st.clear()
    st.points.append((x, y))
    if len(st.points) == 2:
        h, w = st.frame.shape[:2]
        r = st.measure(w, h)
        print(f"\nspan = {r['span_px']:.1f} px for {r['ref_mm']} mm "
              f"-> {r['px_per_mm']:.3f} px/mm")
        print(f"field of view = {r['fov_w_mm']:.1f} x {r['fov_h_mm']:.1f} mm")
        if "move_mm" in r:
            d = r["move_mm"]
            verb = "下移" if d < 0 else ("上移" if d > 0 else "不动")
            print(f"建议：{verb} {abs(d):.1f} mm  "
                  f"(现在 {r['height_now_mm']:.1f} mm -> {r['height_suggest_mm']:.1f} mm)")
        if "deviation_pct" in r:
            verdict = "PASS" if r["within_tol"] else "FAIL"
            print(f"尺度校验：{verdict}  偏差 {r['deviation_pct']:+.2f}%  "
                  f"(参考 {r['expect_px_per_mm']:.3f} px/mm，容差 ±{st.tol_pct}%)")
            if not r["within_tol"]:
                print("  超差通常是：钢尺没摆正（有旋转）、对焦不实、或高度确实变了。")
        if r["px_per_mm"] > 0:
            print(f"校验：0.5 mm 公差 = {0.5 * r['px_per_mm']:.1f} px")


def save(st: State, snapshot: str | None, record: str | None, desc: dict):
    payload = {
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera": desc,
        "span_fraction": SPAN_FRACTION,
        "guide_x": [round(GUIDE_LEFT, 4), round(GUIDE_RIGHT, 4)],
    }
    if st.result:
        payload.update(st.result)
    if snapshot and st.frame is not None:
        Path(snapshot).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(snapshot, st.frame)
        payload["snapshot"] = str(snapshot)
        print(f"snapshot -> {snapshot}")
    if record:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
        Path(record).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"record   -> {record}")


def probe(source) -> int:
    """Report frame shape and which driver properties can be locked."""
    ok, frame = source.read()
    if not ok or frame is None:
        print("ERROR: no frame")
        return 1
    h, w = frame.shape[:2]
    print(f"frame: {w}x{h}, fps={source.description.get('fps', '?')}")
    print("描述:", source.description)

    cap = getattr(source, "cap", None)
    if cap is None:
        print("非 OpenCV 后端，曝光/对焦请在厂商软件里锁定。")
        return 0

    checks = {
        "AUTO_EXPOSURE": cv2.CAP_PROP_AUTO_EXPOSURE,
        "EXPOSURE": cv2.CAP_PROP_EXPOSURE,
        "GAIN": cv2.CAP_PROP_GAIN,
        "AUTO_WB": cv2.CAP_PROP_AUTO_WB,
        "AUTO_FOCUS": cv2.CAP_PROP_AUTOFOCUS,
        "FOCUS": cv2.CAP_PROP_FOCUS,
        "SHARPNESS": cv2.CAP_PROP_SHARPNESS,
    }
    print("\nproperty           value")
    for name, prop in checks.items():
        try:
            print(f"{name:18s} {cap.get(prop)}")
        except Exception as exc:
            print(f"{name:18s} <unreadable: {exc}>")

    print("\n能否锁定：逐项尝试 set，写入后再读回。")
    for name, value in (("AUTO_EXPOSURE", 0.25), ("AUTO_FOCUS", 0), ("AUTO_WB", 0)):
        prop = checks[name]
        try:
            ok_set = cap.set(prop, value)
            back = cap.get(prop)
            print(f"  {name}: set({value}) -> {ok_set}, read back {back}")
        except Exception as exc:
            print(f"  {name}: failed ({exc})")

    print("\n若上位机锁不住，用厂商工具或 Windows 相机设置界面锁定后，"
          "再跑本脚本；锁定前后的值必须记进 run_config.json。")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=["auto", "genicam", "cv"], default="auto")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--ref-mm", type=float, default=200.0,
                   help="physical length of the reference span (steel ruler)")
    p.add_argument("--exposure-us", type=float, default=8000.0,
                   help="fixed exposure time for the industrial camera")
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--expect-px-per-mm", type=float, default=None,
                   help="reference scale to check against, e.g. the value from the ruler run")
    p.add_argument("--tol-pct", type=float, default=0.3,
                   help="allowed relative deviation from --expect-px-per-mm, in percent")
    p.add_argument("--height-mm", type=float, default=None,
                   help="current lens-front-to-table distance, for the move hint")
    p.add_argument("--save", default=None, help="write a JSON record here")
    p.add_argument("--snapshot", default=None, help="write the frame here")
    p.add_argument("--probe", action="store_true", help="report properties, no GUI")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    source = open_camera(args.kind, index=args.index,
                         width=args.width, height=args.height,
                         exposure_us=args.exposure_us, gain_db=args.gain_db)
    try:
        if args.probe:
            return probe(source)

        st = State(ref_mm=args.ref_mm, height_mm=args.height_mm,
                   expect_px_per_mm=args.expect_px_per_mm, tol_pct=args.tol_pct)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, on_mouse, st)
        print(__doc__)
        print(f"参考长度 = {args.ref_mm} mm，目标跨度 = {SPAN_FRACTION * 100:.0f}% 画面宽")
        print("先在台面上放好钢尺并让 0 刻度对准左侧黄线。")

        while True:
            if not st.frozen:
                ok, frame = source.read()
                if not ok or frame is None:
                    print("[warn] dropped frame")
                    continue
                st.frame = frame
            else:
                time.sleep(0.03)

            cv2.imshow(WINDOW, draw(st.frame, st))
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                st.frozen = not st.frozen
                if not st.frozen:
                    st.clear()
            elif key in (ord("c"), ord("C")):
                st.clear()
            elif key in (ord("g"), ord("G")):
                st.show_guides = not st.show_guides
            elif key == ord("s"):
                save(st, args.snapshot, args.save, source.description)

        if args.save or args.snapshot:
            save(st, args.snapshot, args.save, source.description)
        return 0
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
