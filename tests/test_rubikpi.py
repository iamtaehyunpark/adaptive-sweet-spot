"""Tests for RUBIK Pi 3 / Linux native portability (NPU detector decoder, V4L2, ALSA, ONNX depth)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from dsp.player import _hostapi_rank
from vision.camera import resolve_camera_index
from vision.detector import (
    _blazeface_anchors,
    _identify_blazeface_outputs,
    _letterbox_rgb,
    _select_backend,
    decode_blazeface,
)

_DEPTH_SPEC = importlib.util.spec_from_file_location(
    "depth_infer", Path(__file__).resolve().parents[1] / "tools" / "depth_infer.py"
)
_depth_infer = importlib.util.module_from_spec(_DEPTH_SPEC)
_DEPTH_SPEC.loader.exec_module(_depth_infer)
_estimate_focal_from_points = _depth_infer._estimate_focal_from_points
points_from_depth = _depth_infer.points_from_depth


def test_blazeface_anchor_counts_and_range():
    short = _blazeface_anchors(896)
    full = _blazeface_anchors(2304)
    assert short.shape == (896, 2)
    assert full.shape == (2304, 2)
    assert (short > 0).all() and (short < 1).all()
    assert (full > 0).all() and (full < 1).all()


def test_blazeface_decode_recovers_exact_box_and_keypoints():
    # 1280x720 crop letterboxed into 192x192 square
    crop = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, side, ox, oy = _letterbox_rgb(crop, 192)
    assert side == 1280.0
    assert ox == 0.0
    assert abs(oy - (1280 - 720) / 2) < 5.0

    anchors = _blazeface_anchors(2304)
    idx = 1152  # roughly center anchor
    ax, ay = anchors[idx]

    raw_boxes = np.zeros((1, 2304, 16), dtype=np.float32)
    raw_scores = np.full((1, 2304, 1), -10.0, dtype=np.float32)
    raw_scores[0, idx, 0] = 6.0  # sigmoid ~ 0.9975
    # Place a box centered on the anchor with width=38.4, height=38.4 in 192-space (0.2 * side)
    raw_boxes[0, idx, 0] = 0.0
    raw_boxes[0, idx, 1] = 0.0
    raw_boxes[0, idx, 2] = 38.4
    raw_boxes[0, idx, 3] = 38.4
    for k in range(6):
        raw_boxes[0, idx, 4 + 2 * k] = float(k - 2)
        raw_boxes[0, idx, 5 + 2 * k] = float(k - 3)

    faces = decode_blazeface(
        raw_boxes, raw_scores, anchors, 192,
        min_confidence=0.5, min_suppression=0.3,
        side=side, ox=ox, oy=oy, x0=100, y0=50,
        frame_size=(1920, 1080), timestamp_s=1.25,
    )
    assert len(faces) == 1
    f = faces[0]
    assert f.score > 0.99
    assert f.timestamp_s == 1.25
    assert f.frame_size == (1920, 1080)
    assert f.keypoints.shape == (6, 2)
    assert pytest.approx(f.bbox[2], rel=1e-3) == 0.2 * side
    assert pytest.approx(f.bbox[3], rel=1e-3) == 0.2 * side
    expected_cx = ax * side - ox + 100
    assert pytest.approx(f.bbox[0] + f.bbox[2] / 2, abs=1e-2) == expected_cx


def test_identify_blazeface_outputs_both_orders():
    assert _identify_blazeface_outputs([(1, 896, 16), (1, 896, 1)]) == (0, 1, 896)
    assert _identify_blazeface_outputs([(1, 2304, 1), (1, 2304, 16)]) == (1, 0, 2304)


def test_select_backend_onnx_and_explicit():
    assert _select_backend(Path("face.onnx"), "auto", "htp") == "onnx"
    assert _select_backend(Path("face.tflite"), "tflite", "htp") == "tflite"
    assert _select_backend(Path("face.tflite"), "mediapipe", "htp") == "mediapipe"


def test_v4l2_non_contiguous_camera_index_resolution():
    v4l2_devs = [
        {"index": 0, "name": "Logitech C920", "id": "usb-logi-0", "type": "V4L2CaptureDevice"},
        {"index": 2, "name": "Brio 4K", "id": "usb-brio-2", "type": "V4L2CaptureDevice"},
    ]
    assert resolve_camera_index({"index": 0, "name": "Brio 4K"}, v4l2_devs) == 2
    assert resolve_camera_index({"index": 1}, v4l2_devs) == 0  # invalid metadata node -> first capture node
    assert resolve_camera_index({"index": 2}, v4l2_devs) == 2


def test_linux_alsa_hostapi_ranking(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    usb_alsa = {"name": "USB 5.1 DAC: Audio (hw:1,0)", "hostapi": "ALSA"}
    pipewire = {"name": "pipewire", "hostapi": "ALSA"}
    pulse = {"name": "pulse", "hostapi": "ALSA"}
    jack = {"name": "system", "hostapi": "JACK Audio Connection Kit"}
    assert _hostapi_rank(usb_alsa) < _hostapi_rank(jack) < _hostapi_rank(pipewire) == _hostapi_rank(pulse)


def test_estimate_focal_from_points_roundtrip():
    depth = np.full((120, 160), 2.5, dtype=np.float32)
    pts = points_from_depth(depth, fx=145.0, fy=145.0)
    fx, fy = _estimate_focal_from_points(pts)
    assert pytest.approx(fx, rel=1e-3) == 145.0
    assert pytest.approx(fy, rel=1e-3) == 145.0
