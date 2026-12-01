#!/usr/bin/env bash
# Native Ubuntu 24.04 provisioning script for Thundercomm RUBIK Pi 3 (Qualcomm QCS6490).
#
# Usage:
#   ./setup_rubikpi.sh
#   ./setup_rubikpi.sh --ort-qnn-wheel /path/to/onnxruntime_qnn-*.whl
#   ./setup_rubikpi.sh --install-service
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORT_QNN_WHEEL=""
INSTALL_SERVICE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ort-qnn-wheel) ORT_QNN_WHEEL="${2:?missing wheel path}"; shift 2 ;;
    --install-service) INSTALL_SERVICE=1; shift ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "==> [1/6] Installing Ubuntu 24.04 system dependencies (ALSA, PortAudio, V4L2, FFmpeg)..."
sudo apt-get update -y
sudo apt-get install -y \
  libportaudio2 portaudio19-dev libsndfile1 \
  v4l-utils alsa-utils ffmpeg \
  python3-venv python3-dev curl

echo "==> [2/6] Configuring video/audio groups and real-time audio limits..."
sudo usermod -aG video,audio "$USER" || true
sudo tee /etc/security/limits.d/99-adaptive-sweet-spot.conf >/dev/null <<'EOF'
@audio   -  rtprio     95
@audio   -  memlock    unlimited
@audio   -  nice       -15
EOF

echo "==> [3/6] Ensuring uv and creating Python environment (.venv)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

cd "$ROOT"
uv venv .venv --python 3.12
# Install core + audio + RUBIK Pi headless vision/ONNX/LiteRT stack (no macOS pyobjc or heavy desktop deps)
VIRTUAL_ENV="$ROOT/.venv" uv pip install -e ".[audio,rubikpi,dev]"

if [[ -n "$ORT_QNN_WHEEL" ]]; then
  echo "==> Installing custom onnxruntime_qnn wheel for QCS6490 Hexagon HTP NPU..."
  VIRTUAL_ENV="$ROOT/.venv" uv pip uninstall onnxruntime || true
  VIRTUAL_ENV="$ROOT/.venv" uv pip install "$ORT_QNN_WHEEL"
fi

echo "==> [4/6] Fetching BlazeFace model weights..."
"$ROOT/.venv/bin/python" tools/fetch_model.py

if [[ ! -f "$ROOT/config/local.toml" ]]; then
  cp "$ROOT/config/rubikpi.toml.example" "$ROOT/config/local.toml"
  echo "    Created config/local.toml from config/rubikpi.toml.example"
fi

if [[ "$INSTALL_SERVICE" -eq 1 ]]; then
  echo "==> [5/6] Installing systemd service (adaptive-sweet-spot.service)..."
  sed -e "s|/home/ubuntu/adaptive-sweet-spot|$ROOT|g" \
      -e "s|User=ubuntu|User=$USER|g" \
      "$ROOT/deploy/adaptive-sweet-spot.service" \
      | sudo tee /etc/systemd/system/adaptive-sweet-spot.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable adaptive-sweet-spot.service
  echo "    Enabled! Start with: sudo systemctl start adaptive-sweet-spot"
else
  echo "==> [5/6] Skipping systemd install (pass --install-service to enable auto-start)."
fi

echo "==> [6/6] Hardware & QNN NPU diagnostic check:"
"$ROOT/.venv/bin/python" - <<'PY'
import sys
from vision.camera import linux_devices, camera_access_denied
from vision.detector import _find_qnn_lib
from dsp.player import list_devices

print("  Python:", sys.version.split()[0])
for lib in ("libQnnHtp.so", "libQnnTFLiteDelegate.so"):
    print(f"  QNN {lib}: {_find_qnn_lib(lib) or 'not found (CPU fallback)'}")
try:
    import onnxruntime as ort
    print("  ONNX Runtime providers:", ort.get_available_providers())
except ImportError:
    print("  ONNX Runtime: not installed")

denied = camera_access_denied()
if denied:
    print("  Camera warning:", denied)
devs = linux_devices() or []
print(f"  V4L2 capture cameras ({len(devs)}):", [(d["index"], d["name"]) for d in devs])
audio_out = [d for d in list_devices() if d["out"] >= 6]
print(f"  6+ ch audio outputs ({len(audio_out)}):", [(d["index"], d["name"], d["out"], d["hostapi"]) for d in audio_out])
PY

echo ""
echo "Done! Log out/in once if you were just added to video/audio groups, then run:"
echo "  $ROOT/.venv/bin/python tools/app.py --host 0.0.0.0 --port 8765 --no-browser"
