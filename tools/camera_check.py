#!/usr/bin/env python
"""Verify live camera acquisition and measure raw frame timing.

    python tools/camera_check.py --kind genicam --frames 30 --save-sample

Prints the detected producer, device list, frame shape, measured fps and
capture latency. Saves a sample image so exposure/white balance can be tuned.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.camera import open_camera  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["auto", "genicam", "cv"], default="auto")
    p.add_argument("--index", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--exposure-us", type=float, default=8000.0)
    p.add_argument("--pixel-format", default="BayerGB8")
    p.add_argument("--save-sample", action="store_true")
    p.add_argument("--out", default="calib/camera_sample.png")
    args = p.parse_args(argv)

    kwargs = {
        "index": args.index,
        "exposure_us": args.exposure_us,
        "pixel_format": args.pixel_format,
    }
    source = open_camera(args.kind, **kwargs)
    print("source:", source.description)

    latencies, shapes, fps_start = [], {}, time.perf_counter()
    last = None
    for i in range(args.frames):
        t0 = time.perf_counter()
        ok, frame = source.read()
        dt = (time.perf_counter() - t0) * 1000.0
        if not ok or frame is None:
            print(f"[warn] frame {i} failed")
            continue
        latencies.append(dt)
        shapes[frame.shape] = shapes.get(frame.shape, 0) + 1
        last = frame
        if i == 0:
            print("first frame shape:", frame.shape, "dtype:", frame.dtype)

    elapsed = time.perf_counter() - fps_start
    source.release()

    if not latencies:
        print("[error] no frames captured")
        return 1

    print("shapes:", shapes)
    print(f"captured {len(latencies)}/{args.frames} frames in {elapsed:.2f}s "
          f"=> {len(latencies)/elapsed:.1f} fps (including processing)")
    print(f"read latency ms: median={_pct(latencies, 50)} p95={_pct(latencies, 95)}")

    if last is not None:
        print("gray min/max/mean:",
              int(last.min()), int(last.max()), round(float(last.mean()), 1))
        print("hint: aim for background 220-240, avoid clipping at 255")
        if args.save_sample:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(out.suffix or ".png", last)
            if ok:
                buf.tofile(str(out))
                print(f"[ok] sample saved to {out}")
    return 0


def _pct(values, q):
    values = sorted(values)
    if len(values) == 1:
        return round(values[0], 2)
    pos = (len(values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo), 2)


if __name__ == "__main__":
    raise SystemExit(main())
