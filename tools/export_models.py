#!/usr/bin/env python3
"""Export & prepare models for native RUBIK Pi 3 (Qualcomm QCS6490 HTP NPU) execution.

The Hexagon NPU requires static input shapes and (for full HTP speed) quantized weights.
Run this on your dev machine (or RUBIK Pi) to produce fixed-shape ONNX models:

    # 1. BlazeFace (.tflite -> .onnx, static 192x192 or 128x128)
    python tools/export_models.py blazeface --variant full

    # 2. MoGe-2 ViT-S / ViT-B / ViT-L -> fixed-shape .onnx (no PyTorch needed on board)
    .venvs/moge2/bin/python tools/export_models.py moge2 --variant vits --height 392 --width 518

    # 3. Optional: submit exported ONNX to Qualcomm AI Hub for QCS6490 HTP quantization
    python tools/export_models.py qai-hub --onnx assets/models/blaze_face_full_range.onnx --quantize w8a8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "assets" / "models"

MOGE2_IDS = {
    "vits": "Ruicheng/moge-2-vits-normal",
    "vitb": "Ruicheng/moge-2-vitb-normal",
    "vitl": "Ruicheng/moge-2-vitl-normal",
}


def export_blazeface(variant: str, output: Path | None) -> int:
    src = MODELS_DIR / f"blaze_face_{variant}_range.tflite"
    if not src.exists():
        raise SystemExit(f"{src} not found; run python tools/fetch_model.py first")
    dst = output or src.with_suffix(".onnx")
    cmd = [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(src), "--output", str(dst), "--opset", "17"]
    print("running:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print("\ntip: install tf2onnx in a conversion venv: pip install tf2onnx onnx", file=sys.stderr)
        return res.returncode
    print(f"exported {dst}  (set [vision] model_path = \"{dst.relative_to(ROOT)}\" in config/local.toml)")
    return 0


def export_moge2(variant: str, height: int, width: int, num_tokens: int, output: Path | None) -> int:
    import torch
    from moge.model.v2 import MoGeModel

    model_id = MOGE2_IDS[variant]
    dst = output or (MODELS_DIR / f"moge2_{variant}.onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"loading {model_id} ...")
    model = MoGeModel.from_pretrained(model_id).cpu().eval()

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner, tokens: int):
            super().__init__()
            self.inner = inner
            self.tokens = tokens

        def forward(self, image: torch.Tensor):
            out = self.inner(image, num_tokens=self.tokens)
            return out["points"], out["mask"]

    wrapper = _Wrapper(model, num_tokens).eval()
    dummy = torch.zeros(1, 3, height, width, dtype=torch.float32)
    print(f"exporting static {width}x{height} ONNX (num_tokens={num_tokens}) -> {dst} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(dst),
            opset_version=17,
            input_names=["image"],
            output_names=["points", "mask"],
            do_constant_folding=True,
        )
    print(f"exported {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return 0


def compile_qai_hub(onnx_path: Path, device_name: str, quantize: str, output: Path | None) -> int:
    try:
        import qai_hub as hub
    except ImportError as exc:
        raise SystemExit("qai-hub not installed (pip install qai-hub && qai-hub configure --api_token ...)") from exc

    if not onnx_path.exists():
        raise SystemExit(f"ONNX file not found: {onnx_path}")
    device = hub.Device(device_name)
    options = "--target_runtime onnx"
    if quantize != "fp16":
        options += f" --quantize_full_type {quantize}"
    print(f"submitting {onnx_path.name} to Qualcomm AI Hub for {device_name} ({options})...")
    job = hub.submit_compile_job(model=str(onnx_path), device=device, options=options)
    job.wait()
    if not job.get_status().success:
        raise SystemExit(f"AI Hub compile failed: {job.get_status()}")
    dst = output or onnx_path.with_name(f"{onnx_path.stem}_qcs6490_{quantize}.onnx")
    job.download_target_model(str(dst))
    print(f"downloaded {dst}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("blazeface", help="convert BlazeFace .tflite -> static .onnx")
    p_bf.add_argument("--variant", choices=["short", "full"], default="full")
    p_bf.add_argument("--output", type=Path)

    p_mg = sub.add_parser("moge2", help="export MoGe-2 (vits/vitb/vitl) -> static .onnx")
    p_mg.add_argument("--variant", choices=sorted(MOGE2_IDS), default="vits")
    p_mg.add_argument("--height", type=int, default=392, help="static input height (multiple of 14)")
    p_mg.add_argument("--width", type=int, default=518, help="static input width (multiple of 14)")
    p_mg.add_argument("--num-tokens", type=int, default=1200, help="ViT token budget (1200~level 5, 2500~level 9)")
    p_mg.add_argument("--output", type=Path)

    p_qh = sub.add_parser("qai-hub", help="compile/quantize ONNX via Qualcomm AI Hub for QCS6490")
    p_qh.add_argument("--onnx", type=Path, required=True)
    p_qh.add_argument("--device", default="RB3 Gen 2 (Proxy)", help="QCS6490 target device name in AI Hub")
    p_qh.add_argument("--quantize", choices=["fp16", "w8a8", "w8a16"], default="w8a8")
    p_qh.add_argument("--output", type=Path)

    args = ap.parse_args()
    if args.cmd == "blazeface":
        return export_blazeface(args.variant, args.output)
    if args.cmd == "moge2":
        return export_moge2(args.variant, args.height, args.width, args.num_tokens, args.output)
    return compile_qai_hub(args.onnx, args.device, args.quantize, args.output)


if __name__ == "__main__":
    sys.exit(main())
