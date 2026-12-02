"""Webcam capture, camera discovery and (where the driver allows) camera controls.

What can be changed depends on the OS backend and the camera: Linux/V4L2 webcams
(e.g. on the QIDK) usually expose zoom/focus/exposure; macOS (AVFoundation) mostly
only resolution and fps. Phone cameras (Continuity Camera, DroidCam, Camo, ...)
pick their lens (e.g. ultra-wide) in the phone app, not through the driver.
Every capability is therefore probed at runtime.

A camera is an index (local device) or a URL (network camera, e.g. a phone app
serving MJPEG/RTSP over Wi-Fi) - the portable way to use a phone on any OS.
"""

from __future__ import annotations

import os
import re
import struct
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if sys.platform == "win32":
    # Prevent OpenCV's Windows MSMF backend from enabling hardware transforms that cause
    # slow camera opens and stride assertion failures ("_step >= minstep") on some drivers.
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

NETWORK_OPEN_TIMEOUT_MS = 4000
_VIDIOC_QUERYCAP = 0x80685600
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_VIDEO_M2M_MPLANE = 0x00004000
_V4L2_CAP_VIDEO_M2M = 0x00008000
_V4L2_CAP_DEVICE_CAPS = 0x80000000

# Modes tried when probing (the driver snaps to what it supports).
PROBE_MODES = [(640, 480), (1280, 720), (1280, 960), (1600, 1200), (1920, 1080), (1920, 1440),
               (2560, 1440), (2592, 1944), (3840, 2160), (4032, 3024)]
CONTROL_PROPS = {  # name -> cv2 property name
    "zoom": "CAP_PROP_ZOOM",
    "focus": "CAP_PROP_FOCUS",
    "autofocus": "CAP_PROP_AUTOFOCUS",
    "exposure": "CAP_PROP_EXPOSURE",
    "auto_exposure": "CAP_PROP_AUTO_EXPOSURE",
}


@dataclass
class CameraInfo:
    index: int | str  # device index or network URL
    name: str
    width: int
    height: int


def camera_access_denied() -> str | None:
    """Why the OS won't give us the camera, or None if it might.

    On macOS, the launching app must hold Camera privacy permission.
    On Linux, the user must have rw access to ``/dev/video*`` (``video`` group).
    """
    if sys.platform == "darwin":
        try:
            from AVFoundation import AVCaptureDevice, AVMediaTypeVideo

            status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
        except Exception:
            return None
        if status == 3:  # authorized
            return None
        what = {0: "not yet granted", 1: "restricted", 2: "denied"}.get(status, f"status {status}")
        return (f"camera access {what} for the app that launched this program - allow it in "
                "System Settings > Privacy & Security > Camera (or run from a Terminal that has it)")
    if sys.platform.startswith("linux"):
        nodes = sorted(Path("/dev").glob("video[0-9]*"))
        if nodes and not any(os.access(p, os.R_OK | os.W_OK) for p in nodes):
            return ("no read/write access to /dev/video* - add your user to the video group: "
                    "sudo usermod -aG video $USER && newgrp video")
    return None


def _v4l2_is_capture_node(dev_path: Path) -> bool:
    """True if a Linux /dev/videoN node supports VIDEO_CAPTURE (excludes metadata & M2M codecs)."""
    try:
        import fcntl

        buf = bytearray(104)  # struct v4l2_capability
        with dev_path.open("rb", buffering=0) as f:
            fcntl.ioctl(f.fileno(), _VIDIOC_QUERYCAP, buf, True)
        caps, dev_caps = struct.unpack_from("<II", buf, 84)
        active = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
        if active & (_V4L2_CAP_VIDEO_M2M | _V4L2_CAP_VIDEO_M2M_MPLANE):
            return False
        return bool(active & _V4L2_CAP_VIDEO_CAPTURE)
    except OSError:
        # Fallback if ioctl fails: check sysfs index == 0 (UVC metadata nodes are index 1).
        idx_file = Path(f"/sys/class/video4linux/{dev_path.name}/index")
        if idx_file.exists():
            return idx_file.read_text().strip() == "0"
        return True


def linux_devices() -> list[dict] | None:
    """Linux V4L2 video capture devices (skipping metadata and hardware codec M2M nodes)."""
    if not sys.platform.startswith("linux"):
        return None
    sysfs_root = Path("/sys/class/video4linux")
    if not sysfs_root.is_dir():
        return []
    by_id: dict[str, str] = {}
    by_id_dir = Path("/dev/v4l/by-id")
    if by_id_dir.is_dir():
        for link in sorted(by_id_dir.iterdir()):
            try:
                by_id[link.resolve().name] = link.name
            except OSError:
                continue
    devices = []
    entries = []
    for p in sysfs_root.iterdir():
        m = re.fullmatch(r"video(\d+)", p.name)
        if m:
            entries.append((int(m.group(1)), p))
    for idx, p in sorted(entries):
        dev = Path(f"/dev/video{idx}")
        if not dev.exists() or not _v4l2_is_capture_node(dev):
            continue
        name_file = p / "name"
        name = name_file.read_text().strip() if name_file.exists() else f"camera {idx}"
        devices.append({
            "index": idx,
            "name": name,
            "id": by_id.get(f"video{idx}", f"video{idx}"),
            "type": "V4L2CaptureDevice",
        })
    return devices


def mac_devices() -> list[dict] | None:
    """macOS video devices in OpenCV's index order (AVFoundation), or None elsewhere.

    Needs pyobjc-framework-AVFoundation (optional). OpenCV's AVFoundation backend
    indexes devicesWithMediaType:video, so the order matches its camera indices.
    """
    if sys.platform != "darwin":
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from AVFoundation import AVCaptureDevice, AVMediaTypeVideo

            devices = AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo)
    except Exception:
        return None
    return [{"name": str(d.localizedName()), "id": str(d.uniqueID()), "model": str(d.modelID()),
             "type": str(d.deviceType())} for d in devices]


def system_devices() -> list[dict] | None:
    """Platform video capture devices (AVFoundation on macOS, V4L2 on Linux, else None)."""
    if sys.platform == "darwin":
        return mac_devices()
    if sys.platform.startswith("linux"):
        return linux_devices()
    return None


def _device_name(index: int, mac: list[dict] | None = None) -> str:
    # Linux exposes V4L2 device names in sysfs; macOS via AVFoundation; else the index.
    sysfs = Path(f"/sys/class/video4linux/video{index}/name")
    if sysfs.exists():
        return sysfs.read_text().strip()
    mac = mac if mac is not None else mac_devices()
    if mac and 0 <= index < len(mac):
        return mac[index]["name"]
    return f"camera {index}"


def is_builtin(device: dict) -> bool:
    return "BuiltIn" in device.get("type", "")


def resolve_camera_index(saved: dict, devices: list[dict] | None) -> int | str:
    """Camera index to open for the saved choice.

    Indices shift when devices come and go (e.g. an iPhone appearing as Continuity
    Camera takes index 0, or USB webcams re-enumerating on Linux V4L2), so the
    choice is matched by name. With no saved name, or if that camera is gone, a
    built-in camera is preferred on macOS, or the first capture node on Linux.
    """
    index = saved.get("index", 0)
    if isinstance(index, str) or not devices:
        return index

    def _dev_idx(pos: int, d: dict) -> int:
        return int(d["index"]) if "index" in d else pos

    name = saved.get("name")
    if name:
        for i, d in enumerate(devices):
            if d["name"] == name:
                return _dev_idx(i, d)
    for i, d in enumerate(devices):
        if is_builtin(d):
            return _dev_idx(i, d)
    valid = [_dev_idx(i, d) for i, d in enumerate(devices)]
    return index if index in valid else valid[0]


def _safe_read(cap) -> tuple[bool, np.ndarray | None]:
    """Read a frame from an OpenCV VideoCapture without letting driver errors crash the caller."""
    import cv2

    try:
        ok, frame = cap.read()
    except cv2.error:
        return False, None
    if not ok or frame is None or frame.size == 0:
        return False, None
    return True, frame


def open_capture(source: int | str):
    """cv2.VideoCapture for a device index or a network URL (with an open timeout)."""
    import cv2

    if isinstance(source, str):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, NETWORK_OPEN_TIMEOUT_MS,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, NETWORK_OPEN_TIMEOUT_MS])
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize V4L2 queue latency
        return cap
    if sys.platform == "win32":
        # DirectShow avoids Windows MSMF stride/format bugs ("_step >= minstep") when switching modes.
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
        return cv2.VideoCapture(source, cv2.CAP_MSMF)
    return cv2.VideoCapture(source)


def snapshot(source: int | str):
    """(CameraInfo, frame) for one source, or None if it delivers no frames."""
    cap = open_capture(source)
    try:
        if not cap.isOpened():
            return None
        ok, frame = _safe_read(cap)
        for _ in range(5):  # some cameras deliver black frames right after opening
            if ok and frame.mean() > 8:
                break
            ok, frame = _safe_read(cap)
        if not ok:
            return None
        name = source if isinstance(source, str) else _device_name(source)
        return CameraInfo(source, name, frame.shape[1], frame.shape[0]), frame
    finally:
        cap.release()


def list_cameras(max_index: int = 6, skip: set[int] | None = None, snapshots: bool = False):
    """Probe camera indices and return the ones that deliver frames.

    On Linux, probes only actual V4L2 VIDEO_CAPTURE nodes (skipping metadata/codec nodes).
    With ``snapshots`` returns (CameraInfo, frame) pairs, to show the user what each
    camera sees. Indices in ``skip`` (e.g. the camera already in use) are not opened.
    """
    mac = mac_devices()
    linux = linux_devices()
    indices = [d["index"] for d in linux] if linux is not None else list(range(max_index))
    found = []
    for i in indices:
        if skip and i in skip:
            continue
        cap = open_capture(i)
        if cap.isOpened():
            ok, frame = _safe_read(cap)
            for _ in range(5):  # some cameras deliver black frames right after opening
                if ok and frame.mean() > 8:
                    break
                ok, frame = _safe_read(cap)
            if ok:
                info = CameraInfo(i, _device_name(i, mac), frame.shape[1], frame.shape[0])
                found.append((info, frame) if snapshots else info)
        cap.release()
    return found


class Camera:
    def __init__(self, index: int | str = 0, width: int = 1280, height: int = 720, fps: int = 60,
                 controls: dict[str, float] | None = None):
        import cv2

        self.index = index
        self._cap = open_capture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        if sys.platform.startswith("linux") and isinstance(index, int) and (width >= 1280 or fps >= 30):
            # Linux V4L2 defaults to uncompressed YUYV (caps 1080p at ~5 fps on USB); request MJPG.
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        for name, value in (controls or {}).items():
            self.set_control(name, value)

        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS))

    def read(self) -> tuple[float, np.ndarray] | None:
        """Returns (timestamp, frame) or None if the read failed."""
        ok, frame = _safe_read(self._cap)
        if not ok:
            return None
        return time.perf_counter(), frame

    # ------------------------------------------------------------ controls
    def _prop(self, name: str):
        import cv2

        return getattr(cv2, CONTROL_PROPS[name])

    def get_control(self, name: str) -> float:
        return float(self._cap.get(self._prop(name)))

    def set_control(self, name: str, value: float) -> float:
        """Set a control; returns the value the driver reports afterwards."""
        self._cap.set(self._prop(name), float(value))
        return self.get_control(name)

    def probe_controls(self) -> dict[str, dict]:
        """Controls the driver actually changes, with their range (min/max by clamping)."""
        out = {}
        for name in CONTROL_PROPS:
            prop = self._prop(name)
            orig = self._cap.get(prop)
            if not self._cap.set(prop, orig):
                continue
            lo = self.set_control(name, -1e6)
            hi = self.set_control(name, 1e6)
            self._cap.set(prop, orig)
            if hi > lo:
                out[name] = {"min": lo, "max": hi, "value": float(orig)}
        return out

    def probe_modes(self) -> list[tuple[int, int]]:
        """Resolutions the camera delivers (read from real frames), largest first.

        Changes the capture mode: reopen the camera with the wanted mode afterwards.
        """
        import cv2

        modes = set()
        for w, h in PROBE_MODES:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            frame = None
            for _ in range(3):
                ok, f = _safe_read(self._cap)
                if ok:
                    frame = f
                else:
                    frame = None
            if frame is not None:
                modes.add((frame.shape[1], frame.shape[0]))
        return sorted(modes, key=lambda m: m[0] * m[1], reverse=True)

    def close(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def aspect(mode: tuple[int, int]) -> float:
    return mode[0] / mode[1]


def widest_mode(modes: list[tuple[int, int]], max_width: int = 1920) -> tuple[int, int] | None:
    """Mode most likely to show the widest view: full-sensor 4:3 beats a 16:9 crop.

    Heuristic (most webcam and phone sensors are 4:3 and crop for 16:9): prefer the
    tallest aspect, then the largest mode up to ``max_width`` (tracking cost).
    """
    usable = [m for m in modes if m[0] <= max_width] or modes
    if not usable:
        return None
    tallest = min(aspect(m) for m in usable)
    candidates = [m for m in usable if abs(aspect(m) - tallest) < 0.02]
    return max(candidates, key=lambda m: m[0] * m[1])


def setup_mode(modes: list[tuple[int, int]] | None, tracking: tuple[int, int],
               max_width: int = 1920) -> tuple[int, int]:
    """Largest mode (up to ``max_width``) with the tracking aspect: the setup capture
    must show the same view as tracking. The depth model gains little beyond ~1080p."""
    same = [m for m in (modes or []) if abs(aspect(m) - aspect(tracking)) < 0.01 and m[0] <= max_width]
    if same:
        return max(same, key=lambda m: m[0] * m[1])
    if abs(aspect(tracking) - 16 / 9) < 0.01 and tracking[0] < 1920:
        return (1920, 1080)
    return tracking
