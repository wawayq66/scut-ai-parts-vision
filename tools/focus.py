#!/usr/bin/env python
"""Live focus meter: turn the focus ring until the number stops climbing.

Judging focus by eye on a downscaled preview is unreliable, especially with a
6 mm lens where the useful part of the view sits in the middle and the corners
are soft anyway. This measures the variance of the Laplacian over a fixed
central window and shows it live, so "sharp" becomes a number that increases as
the ring is turned and then falls away once past the peak.

Exposure and gain must be fixed before focusing: the score scales with contrast,
so an auto-exposure change would move the number without any focus change.

    python tools/focus.py --kind genicam --exposure-us 8000

Keys
----
    c  reset the peak
    g  toggle the magnified crop
    q / ESC quit
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera import open_camera  # noqa: E402

WINDOW = "focus"

# Arrow keys come back as full 32-bit codes, and `& 0xFF` maps most of them to
# 0; they are matched on the raw value instead.
UP_RAW = {2490368, 0x260000}
DOWN_RAW = {2621440, 0x280000}
UP_KEYS = {ord(c) for c in "]}=wWdD"}
DOWN_KEYS = {ord(c) for c in "[-_{sSaA"}
PRESET_KEYS = {ord("1"): 2000.0, ord("2"): 4000.0, ord("3"): 8000.0,
               ord("4"): 16000.0, ord("5"): 32000.0}


def focus_score(gray: np.ndarray, roi_frac: float) -> float:
    h, w = gray.shape[:2]
    rh, rw = int(h * roi_frac), int(w * roi_frac)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    roi = gray[y0:y0 + rh, x0:x0 + rw]
    return float(cv2.Laplacian(roi, cv2.CV_32F).var())


def roi_spread(gray: np.ndarray, roi_frac: float) -> float:
    """Standard deviation inside the measured ROI.

    The Laplacian score is content-limited: a blank white surface saturates near
    zero no matter how well it is focused. The spread says how much detail the
    score has to work with.
    """
    h, w = gray.shape[:2]
    rh, rw = int(h * roi_frac), int(w * roi_frac)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    return float(gray[y0:y0 + rh, x0:x0 + rw].std())


def bg_level(gray: np.ndarray) -> float:
    """90th percentile of the whole frame -- the same statistic tools/propose.py
    uses as the background level, so exposure can be set in this window."""
    return float(np.percentile(gray[::4, ::4], 90))


def draw(frame: np.ndarray, score: float, peak: float, history: deque,
         roi_frac: float, show_crop: bool, spread: float = 0.0,
         bg: float = 0.0) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]

    rh, rw = int(h * roi_frac), int(w * roi_frac)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    cv2.rectangle(img, (x0, y0), (x0 + rw, y0 + rh), (255, 0, 255), 1)

    ratio = score / peak if peak > 0 else 0.0
    bar_w = 260
    cv2.rectangle(img, (16, h - 44), (16 + bar_w, h - 20), (40, 40, 40), -1)
    cv2.rectangle(img, (16, h - 44),
                  (16 + int(bar_w * min(1.0, ratio)), h - 20),
                  (0, 200, 0) if ratio > 0.97 else (0, 170, 255), -1)

    lines = [
        f"FOCUS  {score:8.1f}    peak {peak:8.1f}   ({ratio * 100:5.1f}% of peak)",
        f"detail  {spread:5.1f}  (below 15 = flat scene, score cannot rise)",
        f"bg p90 {bg:5.0f}      target 220-240",
        "exposure:  ] = = w OR up    [ - s OR down    1..5 presets",
        "c reset peak | g crop | q quit",
    ]
    for i, text in enumerate(lines):
        y = 26 + i * 26
        cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # Sparkline of the last ~200 readings.
    if len(history) > 2:
        hist = np.array(history, dtype=np.float32)
        top = hist.max() if hist.max() > 0 else 1.0
        pts = [(int(w - 220 + 200 * i / (len(hist) - 1)),
                int(h - 24 - 70 * v / top)) for i, v in enumerate(hist)]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (0, 200, 0), 1)

    if show_crop:
        s = 160
        cy0, cx0 = max(0, (h - s) // 2), max(0, (w - s) // 2)
        crop = frame[cy0:cy0 + s, cx0:cx0 + s]
        if crop.size:
            zoom = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
            img[h - 340:h - 20, w - 340:w - 20] = zoom
            cv2.rectangle(img, (w - 340, h - 340), (w - 20, h - 20), (255, 255, 255), 1)

    return img


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=["auto", "genicam", "cv"], default="auto")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--exposure-us", type=float, default=8000.0)
    p.add_argument("--gain-db", type=float, default=0.0)
    p.add_argument("--roi-frac", type=float, default=0.6,
                   help="fraction of the frame the score is measured over")
    args = p.parse_args(argv)
    if not 0 < args.roi_frac <= 1:
        p.error("--roi-frac must be in (0, 1]")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    source = open_camera(args.kind, index=args.index,
                         width=args.width, height=args.height,
                         exposure_us=args.exposure_us, gain_db=args.gain_db)
    print(f"source: {source.description}")
    print("拧对焦环，看 FOCUS 数字往大走；到顶后回退一点点。")

    peak = 0.0
    history: deque = deque(maxlen=200)
    show_crop = True
    exposure = args.exposure_us
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                print("[warn] dropped frame")
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = focus_score(gray, args.roi_frac)
            spread = roi_spread(gray, args.roi_frac)
            bg = bg_level(gray)
            peak = max(peak, score)
            history.append(score)
            view = draw(frame, score, peak, history, args.roi_frac, show_crop, spread, bg)
            cv2.putText(view, f"exposure {exposure / 1000.0:.1f} ms   [ ]  adjust",
                        (16, view.shape[0] - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(view, f"exposure {exposure / 1000.0:.1f} ms   [ ]  adjust",
                        (16, view.shape[0] - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            raw = cv2.waitKey(1)
            if raw < 0:          # no key this frame; -1 is not a key code
                continue
            key = raw & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                peak = score
                history.clear()
            elif key == ord("g"):
                show_crop = not show_crop
            elif key in PRESET_KEYS:
                got = getattr(source, "set_exposure", lambda v: None)(PRESET_KEYS[key])
                exposure = got if got is not None else PRESET_KEYS[key]
                peak = 0.0
                history.clear()
                print(f"exposure -> {exposure / 1000.0:.2f} ms (preset)")
            elif key in UP_KEYS or raw in UP_RAW:
                target = exposure * 1.25
                got = getattr(source, "set_exposure", lambda v: None)(target)
                exposure = got if got is not None else target
                peak = 0.0
                history.clear()
                print(f"exposure -> {exposure / 1000.0:.2f} ms")
            elif key in DOWN_KEYS or raw in DOWN_RAW:
                target = exposure * 0.8
                got = getattr(source, "set_exposure", lambda v: None)(target)
                exposure = got if got is not None else target
                peak = 0.0
                history.clear()
                print(f"exposure -> {exposure / 1000.0:.2f} ms")
            elif key:
                print(f"[key] code={raw} (0x{raw:x}) 未绑定")
    finally:
        source.release()
        cv2.destroyAllWindows()
    print(f"peak focus score this session: {peak:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
