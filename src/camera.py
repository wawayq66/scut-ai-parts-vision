"""Live frame acquisition.

Two backends:
  * GenICam / USB3 Vision industrial camera (Hikrobot MV-CA013-A0UM/UC) via
    harvesters + the GenTL producer installed with MVS;
  * OpenCV VideoCapture fallback for a USB webcam or a phone used as a webcam.

The industrial camera is preferred: global shutter, manual exposure and a
rigid C-mount lens make the metric measurements repeatable.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np


class FrameSource:
    def read(self) -> tuple[bool, np.ndarray | None]:
        raise NotImplementedError

    def release(self) -> None:
        pass

    @property
    def description(self) -> dict:
        return {"kind": "unknown"}


class CvCamera(FrameSource):
    """USB webcam / phone-as-webcam fallback."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera index {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        ok, frame = self.cap.read()
        return ok, frame

    def release(self):
        self.cap.release()

    @property
    def description(self):
        return {
            "kind": "opencv_videocapture",
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(self.cap.get(cv2.CAP_PROP_FPS)),
        }


class GenICamCamera(FrameSource):
    """USB3 Vision camera through harvesters.

    Requires the camera vendor's GenTL producer (.cti). Install Hikrobot MVS,
    then point GENICAM_GENTL64_PATH at the folder containing the .cti file.
    """

    def __init__(
        self,
        cti_path: str | None = None,
        pixel_format: str = "BayerGB8",
        exposure_us: float | None = 8000.0,
        gain_db: float | None = 0.0,
        fps: float = 30.0,
        device_index: int = 0,
        wb: str = "auto",
    ):
        try:
            from harvesters.core import Harvester
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "harvesters is not installed: pip install harvesters genicam"
            ) from exc

        self._h = Harvester()
        self._cti = cti_path or _find_cti()
        if self._cti is None:
            raise RuntimeError(
                "no GenTL producer (.cti) found. Install MVS and set "
                "GENICAM_GENTL64_PATH to the folder containing MvProducerGEV.cti "
                "(or MvProducerU3V.cti)."
            )
        _ensure_producer_env(self._cti)
        self._h.add_file(self._cti)
        self._h.update()
        if not self._h.device_info_list:
            raise RuntimeError("no GenICam device found; check USB3 port and power")

        self._ia = self._h.create_image_acquirer(device_index)
        node = self._ia.remote_device.node_map
        try:
            node.PixelFormat.value = pixel_format
        except Exception:
            pass  # keep the camera default; conversion below handles common formats

        if exposure_us is not None:
            try:
                node.ExposureAuto.value = "Off"
                node.ExposureTime.value = float(exposure_us)
            except Exception:
                pass
        if gain_db is not None:
            try:
                node.GainAuto.value = "Off"
                node.Gain.value = float(gain_db)
            except Exception:
                pass

        # White balance: default is to leave the camera's own auto balance on.
        # Freezing it ("Off") bakes in whatever it last measured -- start the
        # script while the scene is not white and every later frame inherits
        # that cast. "once" measures and freezes immediately, so it is only
        # worth using when a white target is already under the lens.
        self.wb = wb
        try:
            if wb == "auto":
                node.BalanceWhiteAuto.value = "Continuous"
            elif wb == "once":
                node.BalanceWhiteAuto.value = "Once"
            elif wb == "off":
                node.BalanceWhiteAuto.value = "Off"
        except Exception:
            pass
        try:
            node.AcquisitionFrameRateEnable.value = True
            node.AcquisitionFrameRate.value = float(fps)
        except Exception:
            pass

        # Component2DImage in harvesters >= 1.3 has no `.format`; the format has
        # to come from the device node map or from `data_format`. Capture it
        # once here so `read()` does not depend on a version-specific attribute.
        try:
            self._pixel_format = str(node.PixelFormat.value)
        except Exception:
            self._pixel_format = str(pixel_format)

        self.last_error: str | None = None
        self._ia.start()

    def read(self):
        try:
            with self._ia.fetch(timeout=1.0) as buffer:
                comp = buffer.payload.components[0]
                data = comp.data
                h, w = comp.height, comp.width
                fmt = self._pixel_format
                if "Mono" in fmt:
                    gray = np.asarray(data).reshape(h, w)
                    return True, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                if "BayerGB" in fmt:
                    bayer = np.asarray(data).reshape(h, w)
                    return True, cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)
                if "BayerRG" in fmt:
                    bayer = np.asarray(data).reshape(h, w)
                    return True, cv2.cvtColor(bayer, cv2.COLOR_BayerRG2BGR)
                if "BayerGR" in fmt:
                    bayer = np.asarray(data).reshape(h, w)
                    return True, cv2.cvtColor(bayer, cv2.COLOR_BayerGR2BGR)
                # Fall back to the buffer's own description of its layout.
                n = len(data) // max(1, h * w)
                if n == 1:
                    gray = np.asarray(data).reshape(h, w)
                    return True, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                if fmt.startswith("RGB"):
                    return True, np.asarray(data).reshape(h, w, n)[:, :, :3][:, :, ::-1].copy()
                return True, np.asarray(data).reshape(h, w, n)[:, :, :3].copy()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False, None

    def release(self):
        try:
            self._ia.stop()
            self._ia.destroy()
            self._h.reset()
        except Exception:
            pass

    def set_exposure(self, exposure_us: float) -> float | None:
        """Change exposure on a live camera; returns the value read back."""
        try:
            node = self._ia.remote_device.node_map
            node.ExposureTime.value = float(exposure_us)
            return float(node.ExposureTime.value)
        except Exception:
            return None

    def set_gain(self, gain_db: float) -> float | None:
        try:
            node = self._ia.remote_device.node_map
            node.Gain.value = float(gain_db)
            return float(node.Gain.value)
        except Exception:
            return None

    @property
    def description(self):
        return {"kind": "genicam", "cti": self._cti}


def _ensure_producer_env(cti: str) -> None:
    """Make the GenTL producer's own folder loadable.

    MVS keeps its producers in ``...\\Common Files\\MVS\\Runtime\\Win64_x64``
    together with the SDK DLLs they depend on. Harvesters loads the producer by
    absolute path, so Windows does not add that folder to the DLL search path
    and the producer silently enumerates zero devices. Adding the folder to
    PATH before the producer is loaded fixes it; the GenTL variable is set too
    so child processes inherit the same view.
    """
    folder = str(Path(cti).parent)
    env_path = os.environ.get("PATH", "")
    if folder.lower() not in env_path.lower():
        os.environ["PATH"] = folder + os.pathsep + env_path
    os.environ.setdefault("GENICAM_GENTL64_PATH", folder)


def _find_cti() -> str | None:
    """Locate the vendor GenTL producer (.cti).

    Preference order matters: the MVS runtime ships both Win32_i86 and
    Win64_x64 producers side by side, and loading the 32-bit one from a 64-bit
    interpreter fails deep inside the driver with an unhelpful error.
    """
    candidates: list[str] = []

    env = os.environ.get("GENICAM_GENTL64_PATH", "")
    for part in env.split(os.pathsep):
        if part and part.strip():
            candidates.extend(str(p) for p in Path(part.strip()).glob("*.cti"))

    for root in (
        r"C:\Program Files\Common Files\MVS\Runtime",
        r"C:\Program Files (x86)\Common Files\MVS\Runtime",
        r"C:\Program Files\MVS\Runtime",
        r"C:\Program Files (x86)\MVS\Runtime",
        r"C:\Program Files\MVS",
        r"C:\Program Files (x86)\MVS",
    ):
        p = Path(root)
        if p.exists():
            candidates.extend(str(q) for q in p.rglob("*.cti"))

    if not candidates:
        return None

    def rank(path: str) -> tuple:
        low = path.lower()
        return (
            0 if "u3v" in low else 1,          # USB3 Vision is the camera we have
            0 if "x64" in low else 1,          # must match a 64-bit interpreter
            0 if "win32" not in low else 1,
            len(path),
        )

    return sorted(set(candidates), key=rank)[0]


def open_camera(kind: str = "auto", **kwargs) -> FrameSource:
    """kind: 'auto' | 'genicam' | 'cv'."""
    if kind in ("auto", "genicam"):
        gen_kwargs = {k: v for k, v in kwargs.items() if k not in ("index", "width", "height")}
        try:
            return GenICamCamera(**gen_kwargs)
        except Exception as exc:
            if kind == "genicam":
                raise
            print(f"[warn] GenICam unavailable ({exc}); falling back to OpenCV camera")
    return CvCamera(
        index=kwargs.get("index", 0),
        width=kwargs.get("width", 1280),
        height=kwargs.get("height", 720),
        fps=kwargs.get("fps", 30),
    )


class LiveLoop:
    """Minimal timed capture loop used for latency measurements."""

    def __init__(self, source: FrameSource):
        self.source = source

    def measure(self, n: int = 20) -> dict:
        latencies, failures = [], 0
        for _ in range(n):
            t0 = time.perf_counter()
            ok, frame = self.source.read()
            if not ok or frame is None:
                failures += 1
                continue
            latencies.append((time.perf_counter() - t0) * 1000.0)
        return {
            "frames": n,
            "failures": failures,
            "capture_ms_median": _pct(latencies, 50),
            "capture_ms_p95": _pct(latencies, 95),
        }


def _pct(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return round(values[0], 3)
    pos = (len(values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo), 3)
