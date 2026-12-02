"""BlazeFace face detector with pluggable backends (MediaPipe, ONNX/QNN, TFLite/LiteRT).

Keypoint order (MediaPipe face detector, *subject's* left/right):
    0 right eye, 1 left eye, 2 nose tip, 3 mouth center,
    4 right ear tragion, 5 left ear tragion
For a subject facing the camera, their right eye/ear appear on the image left.

Backends:
    * ``auto``       .onnx -> onnxruntime (QNN HTP if available, else CPU);
                     .tflite -> LiteRT/TFLite with QNN HTP delegate if present,
                     else MediaPipe Tasks, else LiteRT/TFLite CPU.
    * ``onnx``       ONNX Runtime / onnxruntime_qnn (QCS6490 Hexagon HTP NPU).
    * ``tflite``     ai_edge_litert / tflite_runtime (optional QNN HTP delegate).
    * ``mediapipe``  MediaPipe Tasks FaceDetector (CPU, default on macOS/Windows).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RIGHT_EYE, LEFT_EYE, NOSE, MOUTH, RIGHT_EAR, LEFT_EAR = range(6)
KEYPOINT_NAMES = ("right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear")

# Standard Qualcomm QAIRT / RUBIK Pi 3 library search paths on Ubuntu 24.04 / Qualcomm Linux.
_QNN_LIB_DIRS = (
    "/usr/lib",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/local/lib",
    "/opt/qcom/aistack/qairt/lib/aarch64-oe-linux-gcc11.2",
    "/opt/qcom/aistack/qairt/lib/aarch64-ubuntu-gcc9.4",
)


def _find_qnn_lib(name: str) -> str | None:
    """Locate a Qualcomm QNN shared library (e.g. libQnnHtp.so or libQnnTFLiteDelegate.so)."""
    search = []
    for env in ("QNN_SDK_ROOT", "QAIRT_SDK_ROOT"):
        root = os.environ.get(env)
        if root:
            lib_root = Path(root) / "lib"
            if lib_root.is_dir():
                for p in lib_root.rglob(name):
                    return str(p)
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if d:
            search.append(d)
    search.extend(_QNN_LIB_DIRS)
    for d in search:
        cand = Path(d) / name
        if cand.is_file():
            return str(cand)
    return None


def _blazeface_anchors(num_anchors: int) -> np.ndarray:
    """Generate normalized (cx, cy) SSD anchor centers for BlazeFace short/full range."""
    if num_anchors == 896:
        # blaze_face_short_range (128x128): 16x16x2 + 8x8x6 = 896
        specs = ((16, 2), (8, 6))
    elif num_anchors == 2304:
        # blaze_face_full_range (192x192): 48x48x1 = 2304
        specs = ((48, 1),)
    else:
        side = int(round(num_anchors ** 0.5))
        if side * side == num_anchors:
            specs = ((side, 1),)
        else:
            raise ValueError(f"unsupported BlazeFace anchor count: {num_anchors}")
    parts = []
    for grid, per_cell in specs:
        ys, xs = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32), indexing="ij")
        centers = np.stack([(xs + 0.5) / grid, (ys + 0.5) / grid], axis=-1).reshape(-1, 2)
        parts.append(np.repeat(centers, per_cell, axis=0))
    return np.concatenate(parts, axis=0)


def _letterbox_rgb(crop_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    """Resize BGR crop into a square RGB ``size x size`` letterbox.

    Returns ``(rgb_square, side, ox, oy)`` where crop coordinates are
    ``x = nx * side - ox``, ``y = ny * side - oy``.
    """
    import cv2

    h, w = crop_bgr.shape[:2]
    side = float(max(w, h))
    scale = size / side
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = rgb
    ox = px * (side / size)
    oy = py * (side / size)
    return canvas, side, ox, oy


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU between one (x0, y0, x1, y1) box and an (N, 4) array."""
    x0 = np.maximum(box[0], others[:, 0])
    y0 = np.maximum(box[1], others[:, 1])
    x1 = np.minimum(box[2], others[:, 2])
    y1 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    a1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(0.0, others[:, 3] - others[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def decode_blazeface(raw_boxes: np.ndarray, raw_scores: np.ndarray, anchors: np.ndarray,
                     input_size: int, min_confidence: float, min_suppression: float,
                     side: float, ox: float, oy: float, x0: int, y0: int,
                     frame_size: tuple[int, int], timestamp_s: float) -> list[FaceObservation]:
    """Decode BlazeFace raw regression + logit tensors with weighted NMS."""
    boxes = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 16)
    logits = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))

    keep = np.flatnonzero(scores >= min_confidence)
    if keep.size == 0:
        return []

    b = boxes[keep]
    a = anchors[keep]
    s = scores[keep]
    inv = 1.0 / float(input_size)

    cx = b[:, 0] * inv + a[:, 0]
    cy = b[:, 1] * inv + a[:, 1]
    bw = b[:, 2] * inv
    bh = b[:, 3] * inv
    xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1)

    kps = np.empty((keep.size, 6, 2), dtype=np.float32)
    for k in range(6):
        kps[:, k, 0] = b[:, 4 + 2 * k] * inv + a[:, 0]
        kps[:, k, 1] = b[:, 5 + 2 * k] * inv + a[:, 1]

    order = np.argsort(-s)
    faces: list[FaceObservation] = []
    while order.size > 0:
        idx = order[0]
        ious = _iou(xyxy[idx], xyxy[order])
        overlap = order[ious >= min_suppression]
        order = order[ious < min_suppression]

        w = s[overlap]
        w_sum = float(w.sum())
        w_norm = w / w_sum
        m_box = (xyxy[overlap] * w_norm[:, None]).sum(axis=0)
        m_kps = (kps[overlap] * w_norm[:, None, None]).sum(axis=0)

        bx0 = m_box[0] * side - ox + x0
        by0 = m_box[1] * side - oy + y0
        bx1 = m_box[2] * side - ox + x0
        by1 = m_box[3] * side - oy + y0
        kps_px = np.column_stack([m_kps[:, 0] * side - ox + x0, m_kps[:, 1] * side - oy + y0])
        faces.append(FaceObservation(
            bbox=np.array([bx0, by0, max(0.0, bx1 - bx0), max(0.0, by1 - by0)], dtype=float),
            keypoints=kps_px.astype(float),
            score=float(s[idx]),
            frame_size=frame_size,
            timestamp_s=timestamp_s,
        ))
    return faces


@dataclass
class FaceObservation:
    """One detected face, in pixel coordinates of the source frame."""

    bbox: np.ndarray        # (x, y, w, h) px, top-left origin
    keypoints: np.ndarray   # (6, 2) px
    score: float
    frame_size: tuple[int, int]  # (width, height)
    timestamp_s: float = 0.0     # capture time (perf_counter clock)
    extra: dict = field(default_factory=dict)

    @property
    def eye_mid(self) -> np.ndarray:
        return 0.5 * (self.keypoints[RIGHT_EYE] + self.keypoints[LEFT_EYE])

    @property
    def ear_mid(self) -> np.ndarray:
        return 0.5 * (self.keypoints[RIGHT_EAR] + self.keypoints[LEFT_EAR])

    @property
    def ipd_px(self) -> float:
        return float(np.linalg.norm(self.keypoints[LEFT_EYE] - self.keypoints[RIGHT_EYE]))

    @property
    def area(self) -> float:
        return float(self.bbox[2] * self.bbox[3])


def _import_tflite_interpreter():
    """Return (Interpreter, load_delegate) from ai_edge_litert or tflite_runtime, or (None, None)."""
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter", "load_delegate"])
            return mod.Interpreter, getattr(mod, "load_delegate", None)
        except ImportError:
            continue
    return None, None


class _MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, model_path: Path, min_confidence: float, min_suppression: float):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
            min_suppression_threshold=min_suppression,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def infer(self, crop_bgr: np.ndarray, x0: int, y0: int, frame_size: tuple[int, int],
              timestamp_s: float) -> tuple[list[FaceObservation], float]:
        import cv2
        import mediapipe as mp

        h, w = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        result = self._detector.detect(image)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        faces = []
        for det in result.detections:
            bb = det.bounding_box
            kps = np.array([[kp.x * w + x0, kp.y * h + y0] for kp in (det.keypoints or [])])
            if kps.shape != (6, 2):
                continue
            score = det.categories[0].score if det.categories else 0.0
            faces.append(FaceObservation(
                bbox=np.array([bb.origin_x + x0, bb.origin_y + y0, bb.width, bb.height], float),
                keypoints=kps, score=float(score), frame_size=frame_size,
                timestamp_s=timestamp_s,
            ))
        return faces, infer_ms

    def close(self) -> None:
        self._detector.close()


def create_onnx_session(model_path: Path, qnn_backend: str = "htp"):
    """Create an ONNX Runtime InferenceSession with QNN EP (1.x built-in or 2.x plugin) when available."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if qnn_backend != "cpu":
        qnn_opts: dict[str, str] = {}
        if qnn_backend == "htp":
            qnn_opts["htp_performance_mode"] = "burst"
        lib_name = {"htp": "libQnnHtp.so", "gpu": "libQnnGpu.so"}.get(qnn_backend, "libQnnHtp.so")
        try:
            import onnxruntime_qnn

            if onnxruntime_qnn.get_ep_name() not in ort.get_available_providers():
                ort.register_execution_provider_library(
                    onnxruntime_qnn.get_ep_name(), onnxruntime_qnn.get_library_path()
                )
            qnn_devs = [d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_qnn.get_ep_name()]
            if qnn_devs:
                bundled = {
                    "htp": onnxruntime_qnn.get_qnn_htp_path(),
                    "gpu": onnxruntime_qnn.get_qnn_gpu_path(),
                }.get(qnn_backend)
                if bundled:
                    qnn_opts["backend_path"] = bundled
                sess_opts.add_provider_for_devices(qnn_devs, qnn_opts)
                return ort.InferenceSession(str(model_path), sess_options=sess_opts)
        except ImportError:
            pass

        if "QNNExecutionProvider" in ort.get_available_providers():
            lib_path = _find_qnn_lib(lib_name)
            if lib_path:
                qnn_opts["backend_path"] = lib_path
            return ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=[("QNNExecutionProvider", qnn_opts), "CPUExecutionProvider"],
            )

    return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])


class _OnnxBackend:
    """ONNX Runtime backend with Qualcomm QNN HTP/GPU execution provider when available."""

    def __init__(self, model_path: Path, min_confidence: float, min_suppression: float,
                 qnn_backend: str = "htp"):
        self.min_confidence = min_confidence
        self.min_suppression = min_suppression

        self._session = create_onnx_session(model_path, qnn_backend=qnn_backend)
        active = self._session.get_providers()[0]
        self.name = f"onnx:{active}"

        inp = self._session.get_inputs()[0]
        self._in_name = inp.name
        self._in_type = inp.type
        shape = inp.shape  # e.g. [1, 3, 128, 128] or [1, 192, 192, 3]
        self._nchw = (len(shape) == 4 and shape[1] == 3)
        self._size = int(shape[2] if self._nchw else shape[1])

        outs = self._session.get_outputs()
        self._box_idx, self._score_idx, num_anchors = _identify_blazeface_outputs(
            [tuple(int(d) if isinstance(d, int) else -1 for d in o.shape) for o in outs]
        )
        self._anchors = _blazeface_anchors(num_anchors)

    def infer(self, crop_bgr: np.ndarray, x0: int, y0: int, frame_size: tuple[int, int],
              timestamp_s: float) -> tuple[list[FaceObservation], float]:
        rgb, side, ox, oy = _letterbox_rgb(crop_bgr, self._size)
        if "uint8" in self._in_type:
            arr = rgb[None, ...]
        else:
            arr = (rgb.astype(np.float32) * (1.0 / 127.5) - 1.0)[None, ...]
        if self._nchw:
            arr = np.transpose(arr, (0, 3, 1, 2))
        arr = np.ascontiguousarray(arr)

        t0 = time.perf_counter()
        outs = self._session.run(None, {self._in_name: arr})
        infer_ms = (time.perf_counter() - t0) * 1000.0

        faces = decode_blazeface(
            outs[self._box_idx], outs[self._score_idx], self._anchors, self._size,
            self.min_confidence, self.min_suppression, side, ox, oy, x0, y0, frame_size, timestamp_s,
        )
        return faces, infer_ms

    def close(self) -> None:
        self._session = None


class _TFLiteBackend:
    """LiteRT / TFLite Runtime backend with optional Qualcomm QNN HTP delegate."""

    def __init__(self, model_path: Path, min_confidence: float, min_suppression: float,
                 qnn_backend: str = "htp"):
        Interpreter, load_delegate = _import_tflite_interpreter()
        if Interpreter is None:
            raise ImportError("neither ai_edge_litert nor tflite_runtime is installed")
        self.min_confidence = min_confidence
        self.min_suppression = min_suppression

        delegates = []
        used_qnn = False
        if qnn_backend != "cpu" and load_delegate is not None:
            delegate_lib = _find_qnn_lib("libQnnTFLiteDelegate.so")
            if delegate_lib:
                opts = {"backend_type": qnn_backend}
                if qnn_backend == "gpu":
                    # QNN GPU defaults to FP16 (corrupts BlazeFace logits); keep FP32 + high perf.
                    opts["gpu_precision"] = "0"
                    opts["gpu_performance_mode"] = "1"
                try:
                    delegates.append(load_delegate(delegate_lib, options=opts))
                    used_qnn = True
                except Exception:
                    delegates = []
        self._interp = Interpreter(model_path=str(model_path), experimental_delegates=delegates or None,
                                   num_threads=max(1, min(4, os.cpu_count() or 2)))
        self._interp.allocate_tensors()
        self.name = f"tflite:qnn-{qnn_backend}" if used_qnn else "tflite:cpu"

        inp = self._interp.get_input_details()[0]
        self._in_idx = inp["index"]
        self._in_dtype = inp["dtype"]
        self._in_quant = inp.get("quantization", (0.0, 0))
        shape = tuple(int(d) for d in inp["shape"])
        self._nchw = (len(shape) == 4 and shape[1] == 3)
        self._size = int(shape[2] if self._nchw else shape[1])

        outs = self._interp.get_output_details()
        self._out_details = outs
        self._box_idx, self._score_idx, num_anchors = _identify_blazeface_outputs(
            [tuple(int(d) for d in o["shape"]) for o in outs]
        )
        self._anchors = _blazeface_anchors(num_anchors)

    def _dequant(self, idx: int) -> np.ndarray:
        det = self._out_details[idx]
        arr = self._interp.get_tensor(det["index"])
        scale, zp = det.get("quantization", (0.0, 0))
        if scale and arr.dtype != np.float32:
            return (arr.astype(np.float32) - zp) * scale
        return arr.astype(np.float32)

    def infer(self, crop_bgr: np.ndarray, x0: int, y0: int, frame_size: tuple[int, int],
              timestamp_s: float) -> tuple[list[FaceObservation], float]:
        rgb, side, ox, oy = _letterbox_rgb(crop_bgr, self._size)
        if self._in_dtype == np.uint8:
            arr = rgb[None, ...]
        else:
            arr = (rgb.astype(np.float32) * (1.0 / 127.5) - 1.0)[None, ...]
        if self._nchw:
            arr = np.transpose(arr, (0, 3, 1, 2))
        self._interp.set_tensor(self._in_idx, np.ascontiguousarray(arr, dtype=self._in_dtype))

        t0 = time.perf_counter()
        self._interp.invoke()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        faces = decode_blazeface(
            self._dequant(self._box_idx), self._dequant(self._score_idx), self._anchors, self._size,
            self.min_confidence, self.min_suppression, side, ox, oy, x0, y0, frame_size, timestamp_s,
        )
        return faces, infer_ms

    def close(self) -> None:
        self._interp = None


def _identify_blazeface_outputs(shapes: list[tuple[int, ...]]) -> tuple[int, int, int]:
    """Find (box_output_index, score_output_index, num_anchors) from output tensor shapes."""
    box_idx = score_idx = None
    num_anchors = 0
    for i, s in enumerate(shapes):
        if len(s) >= 2 and s[-1] == 16:
            box_idx = i
            num_anchors = s[-2]
        elif len(s) >= 2 and s[-1] == 1:
            score_idx = i
            if not num_anchors:
                num_anchors = s[-2]
    if box_idx is None or score_idx is None or num_anchors <= 0:
        raise ValueError(f"unexpected BlazeFace output shapes: {shapes}")
    return box_idx, score_idx, num_anchors


def _select_backend(model_path: Path, backend: str, qnn_backend: str) -> str:
    if backend != "auto":
        return backend
    if model_path.suffix.lower() == ".onnx":
        return "onnx"
    # .tflite: prefer LiteRT/TFLite with QNN HTP delegate on RUBIK Pi 3, else MediaPipe, else LiteRT CPU.
    Interpreter, _ = _import_tflite_interpreter()
    if Interpreter is not None and qnn_backend != "cpu" and _find_qnn_lib("libQnnTFLiteDelegate.so"):
        return "tflite"
    try:
        import mediapipe  # noqa: F401
        return "mediapipe"
    except ImportError:
        if Interpreter is not None:
            return "tflite"
        raise ImportError("no face detector runtime installed (install mediapipe, ai-edge-litert, or onnxruntime)")


class BlazeFaceDetector:
    """Runs BlazeFace on BGR frames (or a region of one).

    Works with both blaze_face_short_range (faces within ~1 m at 720p/70 deg)
    and blaze_face_full_range (~2 m), across MediaPipe, ONNX/QNN, and TFLite/QNN.
    Use vision.tracker for longer distances.
    """

    def __init__(self, model_path: str | Path, min_confidence: float = 0.5,
                 min_suppression: float = 0.3, backend: str = "auto", qnn_backend: str = "htp"):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found; run tools/fetch_model.py")
        chosen = _select_backend(model_path, backend, qnn_backend)
        if chosen == "mediapipe":
            self._backend = _MediaPipeBackend(model_path, min_confidence, min_suppression)
        elif chosen == "onnx":
            self._backend = _OnnxBackend(model_path, min_confidence, min_suppression, qnn_backend=qnn_backend)
        elif chosen == "tflite":
            self._backend = _TFLiteBackend(model_path, min_confidence, min_suppression, qnn_backend=qnn_backend)
        else:
            raise ValueError(f"unknown detector backend {chosen!r} (use auto | mediapipe | onnx | tflite)")
        self.active_backend = self._backend.name
        self.last_infer_ms = 0.0

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float,
               region: tuple[int, int, int, int] | None = None) -> list[FaceObservation]:
        """Detect faces in the frame, or only in ``region`` = (x0, y0, x1, y1).

        Results are always in full-frame pixel coordinates.
        """
        fh, fw = frame_bgr.shape[:2]
        x0, y0, x1, y1 = region if region is not None else (0, 0, fw, fh)
        crop = frame_bgr[y0:y1, x0:x1]
        faces, self.last_infer_ms = self._backend.infer(crop, x0, y0, (fw, fh), timestamp_s)
        return faces

    def close(self) -> None:
        self._backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def primary_face(faces: list[FaceObservation]) -> FaceObservation | None:
    """The listener is assumed to be the largest (closest) face."""
    return max(faces, key=lambda f: f.area, default=None)
