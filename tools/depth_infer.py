#!/usr/bin/env python3
"""Run one metric depth model on a capture; writes <capture>/<model>.npz.

Each PyTorch model can live in its own environment (their dependencies conflict):

    .venvs/moge2/bin/python tools/depth_infer.py moge2      assets/captures/<name>
    .venvs/moge2/bin/python tools/depth_infer.py moge2-vitb assets/captures/<name>
    .venvs/moge2/bin/python tools/depth_infer.py moge2-vits assets/captures/<name>
    .venvs/da3/bin/python   tools/depth_infer.py da3        assets/captures/<name>

Or run an exported MoGe-2 ONNX model directly via ONNX Runtime / QNN (no PyTorch
required — designed for RUBIK Pi 3 / QCS6490 8 GB RAM):

    python tools/depth_infer.py moge2-onnx assets/captures/<name> --onnx assets/models/moge2_vits.onnx

Output npz: depth (H, W) z-depth in meters at capture resolution, fx, fy (px),
points (H, W, 3) camera-frame meters (x right, y down, z forward), focal_source.
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = {
    "moge2": "Ruicheng/moge-2-vitl-normal",
    "moge2-vitb": "Ruicheng/moge-2-vitb-normal",
    "moge2-vits": "Ruicheng/moge-2-vits-normal",
    "moge2-onnx": "onnx",
    "da3": "depth-anything/DA3METRIC-LARGE",
}


def load_frames(capture: Path, count: int) -> list[np.ndarray]:
    paths = sorted((capture / "frames").glob("*.png"))
    if not paths:
        raise SystemExit(f"no frames in {capture / 'frames'}")
    picks = np.linspace(0, len(paths) - 1, min(count, len(paths))).round().astype(int)
    return [cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB) for i in picks]


def pick_device(torch, requested: str):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def points_from_depth(depth: np.ndarray, fx: float, fy: float) -> np.ndarray:
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return np.stack([(u - w / 2) * depth / fx, (v - h / 2) * depth / fy, depth], axis=-1)


def _estimate_focal_from_points(points: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Recover pinhole (fx, fy) in pixels from a (H, W, 3) camera-frame point map."""
    h, w = points.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    x, y, z = points[..., 0].astype(np.float64), points[..., 1].astype(np.float64), points[..., 2].astype(np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0.1)
    if mask is not None:
        valid &= mask.astype(bool)
    vx = valid & (np.abs(x) > 0.05) & (np.abs(u - w / 2) > 5.0)
    vy = valid & (np.abs(y) > 0.05) & (np.abs(v - h / 2) > 5.0)
    fx = float(np.median((u[vx] - w / 2) * z[vx] / x[vx])) if vx.any() else float(w)
    fy = float(np.median((v[vy] - h / 2) * z[vy] / y[vy])) if vy.any() else fx
    return abs(fx), abs(fy)


def run_moge2(frames, device, model_id: str, resolution_level: int = 9):
    import torch
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(model_id).to(device).eval()
    depths, fxs, fys = [], [], []
    for rgb in frames:
        h, w = rgb.shape[:2]
        inp = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        with torch.no_grad():
            # Accuracy first: full precision.
            out = model.infer(inp, resolution_level=resolution_level, use_fp16=False)
        depth = out["depth"].float().cpu().numpy()
        mask = out["mask"].cpu().numpy() if "mask" in out else np.isfinite(depth)
        depth[~mask.astype(bool)] = np.nan
        k = out["intrinsics"].float().cpu().numpy()  # normalized by image size
        depths.append(depth)
        fxs.append(k[0, 0] * w)
        fys.append(k[1, 1] * h)
    return depths, float(np.median(fxs)), float(np.median(fys)), f"{model_id} estimate"


def run_moge2_onnx(frames, onnx_path: Path, qnn_backend: str = "htp"):
    """Run an exported MoGe-2 ONNX model via ONNX Runtime (QNN HTP NPU when available)."""
    import onnxruntime as ort
    from vision.detector import _find_qnn_lib

    if not onnx_path.exists():
        raise SystemExit(f"ONNX model not found: {onnx_path} (export with tools/export_models.py moge2)")

    avail = ort.get_available_providers()
    providers: list = []
    if qnn_backend != "cpu" and "QNNExecutionProvider" in avail:
        opts: dict[str, str] = {"htp_performance_mode": "burst"}
        lib_path = _find_qnn_lib("libQnnHtp.so" if qnn_backend == "htp" else "libQnnGpu.so")
        if lib_path:
            opts["backend_path"] = lib_path
        providers.append(("QNNExecutionProvider", opts))
    providers.append("CPUExecutionProvider")

    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active = sess.get_providers()[0]
    print(f"moge2-onnx: provider={active}, model={onnx_path.name}")

    inp = sess.get_inputs()[0]
    shape = inp.shape  # expected [1, 3, H, W] (static for QNN) or dynamic
    in_h = int(shape[2]) if isinstance(shape[2], int) else 392
    in_w = int(shape[3]) if isinstance(shape[3], int) else 518
    out_names = [o.name for o in sess.get_outputs()]

    depths, fxs, fys = [], [], []
    for rgb in frames:
        h, w = rgb.shape[:2]
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
        tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        outs = dict(zip(out_names, sess.run(None, {inp.name: np.ascontiguousarray(tensor)})))

        mask = outs.get("mask")
        if mask is not None:
            mask = np.squeeze(mask) > 0.5
        if "points" in outs:
            pts = np.squeeze(outs["points"])
            if pts.ndim == 3 and pts.shape[0] == 3 and pts.shape[-1] != 3:
                pts = np.transpose(pts, (1, 2, 0))
            depth_small = pts[..., 2].astype(np.float32)
            fx_s, fy_s = _estimate_focal_from_points(pts, mask)
        elif "depth" in outs:
            depth_small = np.squeeze(outs["depth"]).astype(np.float32)
            fx_s, fy_s = float(in_w), float(in_h)
        else:
            raise SystemExit(f"unexpected MoGe-2 ONNX outputs: {out_names}")

        if "intrinsics" in outs:
            k = np.squeeze(outs["intrinsics"]).astype(np.float64)
            fx, fy = float(k[0, 0] * w), float(k[1, 1] * h)
        else:
            fx, fy = fx_s * (w / in_w), fy_s * (h / in_h)

        if mask is not None:
            depth_small = np.where(mask, depth_small, np.nan)
        depth = cv2.resize(depth_small, (w, h), interpolation=cv2.INTER_LINEAR)
        depths.append(depth)
        fxs.append(fx)
        fys.append(fy)

    return depths, float(np.median(fxs)), float(np.median(fys)), f"moge2-onnx ({active})"


def run_da3(frames, device, focal_px: float, focal_source: str):
    # DA3's export helpers import pycolmap unconditionally; we never export to COLMAP,
    # and pycolmap's bundled libomp clashes with torch's on macOS.
    sys.modules.setdefault("pycolmap", types.ModuleType("pycolmap"))
    import torch
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(MODELS["da3"]).to(device).eval()
    depths = []
    for rgb in frames:
        h, w = rgb.shape[:2]
        with torch.no_grad():
            pred = model.inference([rgb])
        raw = pred.depth[0].astype(np.float32)
        # Metric depth = focal * net_output / 300, focal in px at the network's resolution.
        focal_net = focal_px * raw.shape[1] / w
        depth = focal_net * raw / 300.0
        depths.append(cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR))
    return depths, focal_px, focal_px, focal_source


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("capture", type=Path)
    ap.add_argument("--frames", type=int, default=5, help="frames to run (median-combined)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--resolution-level", type=int, default=9, help="MoGe-2 token resolution level (0..9)")
    ap.add_argument("--onnx", type=Path, help="path to exported MoGe-2 .onnx model (for moge2-onnx)")
    ap.add_argument("--qnn-backend", default="htp", choices=["htp", "gpu", "cpu"], help="QNN backend for ONNX")
    ap.add_argument("--output", type=Path, help="override output .npz path (default: <capture>/<model>.npz)")
    ap.add_argument("--hfov", type=float, help="DA3 only: camera HFOV (deg) if no moge2.npz focal is available")
    args = ap.parse_args()

    frames = load_frames(args.capture, args.frames)
    h, w = frames[0].shape[:2]

    t0 = time.perf_counter()
    if args.model == "moge2-onnx":
        onnx_path = args.onnx or (ROOT / "assets" / "models" / "moge2_vits.onnx")
        print(f"{args.model}: {len(frames)} frames {w}x{h} via ONNX ({onnx_path})")
        depths, fx, fy, focal_source = run_moge2_onnx(frames, onnx_path, qnn_backend=args.qnn_backend)
    else:
        import torch

        device = pick_device(torch, args.device)
        print(f"{args.model}: {len(frames)} frames {w}x{h} on {device}")
        if args.model.startswith("moge2"):
            depths, fx, fy, focal_source = run_moge2(frames, device, MODELS[args.model], args.resolution_level)
        else:
            # DA3-Metric needs the focal length; reuse MoGe-2's estimate unless --hfov is given.
            moge = args.capture / "moge2.npz"
            if args.hfov:
                focal = (w / 2) / np.tan(np.radians(args.hfov) / 2)
                source = f"--hfov {args.hfov}"
            elif moge.exists():
                focal = float(np.load(moge)["fx"])
                source = "moge2 estimate"
            else:
                raise SystemExit("da3 needs a focal length: run moge2 first or pass --hfov")
            depths, fx, fy, focal_source = run_da3(frames, device, focal, source)
    elapsed = time.perf_counter() - t0

    depth = np.nanmedian(np.stack(depths), axis=0).astype(np.float32)
    out = args.output or (args.capture / f"{args.model}.npz")
    np.savez_compressed(out, depth=depth, fx=fx, fy=fy, points=points_from_depth(depth, fx, fy),
                        focal_source=focal_source, model=MODELS[args.model], seconds=elapsed)
    hfov = np.degrees(2 * np.arctan((w / 2) / fx))
    print(f"saved {out}  ({elapsed:.1f}s, focal {fx:.0f}px = {hfov:.1f} deg HFOV from {focal_source}, "
          f"depth {np.nanpercentile(depth, 5):.2f}-{np.nanpercentile(depth, 95):.2f} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
