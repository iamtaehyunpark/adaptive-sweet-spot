# RUBIK Pi 3 Environment, Hardware, and Performance Report

Measured on `Thundercomm, Inc. RUBIK Pi 3` at repository commit `4215543`.

---

## 1. Device & OS Specifications

| Item | Value |
|---|---|
| Board | `Thundercomm, Inc. RUBIK Pi 3` (`/proc/device-tree/model`) |
| SoC | Qualcomm QCS6490 (Hexagon v68 / Adreno 643 / Kryo 670) |
| Architecture | `aarch64` |
| CPU | 8 cores: `policy0` (cores 0–3, Cortex-A55, `300.0 MHz – 1958.4 MHz`), `policy4` (cores 4–6, Cortex-A78, `691.2 MHz – 2400.0 MHz`), `policy7` (core 7, Cortex-A78, `691.2 MHz – 2707.2 MHz`) |
| CPU Governors (default → current) | `schedutil` → `performance` (`1958400`, `2400000`, `2707200` kHz; sysfs setting resets on reboot) |
| GPU Devfreq Device | `/sys/class/devfreq/3d00000.gpu` |
| GPU Frequencies | `315000000 450000000 550000000 608000000 700000000 812000000` Hz |
| GPU Governor (default → current) | `simple_ondemand` → `performance` (`812000000` Hz; sysfs setting resets on reboot) |
| Memory | `7.1 GiB` RAM, `0 B` swap |
| Root Filesystem | `/dev/sda3` (`112 GiB` total, `12 GiB` used, `96 GiB` available) |
| OS | `Ubuntu 24.04.5 LTS (Noble Numbat)` |
| Kernel | `Linux ubuntu 6.8.0-1090-qcom #95-Ubuntu SMP PREEMPT_DYNAMIC Wed Oct 14 19:21:31 UTC 2026 aarch64` |
| Display / Desktop | Wayland + XWayland (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`, GNOME), Firefox using `/dev/dri/renderD128` |

---

## 2. Device Nodes & System Packages

### Device Nodes
- `/dev/fastrpc-cdsp` (`crw-rw-r-- fastrpc:fastrpc`)
- `/dev/fastrpc-cdsp-secure` (`crw-r----- fastrpc:fastrpc`)
- `/dev/fastrpc-adsp-secure` (`crw-r----- fastrpc:fastrpc`)
- `/dev/dri/card0`, `/dev/dri/renderD128`
- `/dev/video0`, `/dev/video1`, `/dev/video32`, `/dev/video33`
- User `ubuntu` groups: `ubuntu adm cdrom sudo audio video plugdev dip lxd system` (plus `fastrpc` added via `usermod -aG fastrpc ubuntu`, effective on new login sessions)

### Installed System AI/Audio/Graphics Packages (`dpkg`)
- `qairt-libs=2.49.0-0ubuntu1~bpo24.04.2` (includes `/usr/lib/libQnnHtp.so`, `/usr/lib/libQnnGpu.so`, `/usr/lib/libQnnTFLiteDelegate.so`, `/usr/lib/libQnnHtpV68Stub.so`, etc.)
- `qairt-dsp-binaries=2.49.0-0ubuntu1~bpo24.04.2` (includes `/usr/share/qcom/qcm6490/Thundercomm/RB3gen2/dsp/cdsp/libQnnHtpV68Skel.so`)
- `qcom-fastrpc1=1.0.15+repack2`
- `qcom-adreno-cl1=1.855.6~1+repack1`
- `qcom-adreno-common1=1.855.6~1+repack1`
- `libportaudio2=19.6.0-1.2build3`
- `libsndfile1=1.2.2-1ubuntu5.24.04.2`

### Python Environments
- Python interpreter: `3.12.3`
- Main environment (`.venv`):
  - `adaptive-sweet-spot==0.1.0`
  - `ai-edge-litert==2.4.1`
  - `numpy==2.5.5`
  - `onnx==1.23.2`
  - `onnxruntime==1.32.0`
  - `onnxruntime-qnn==2.8.0` (bundles QNN `2.52.0`)
  - `opencv-python-headless==5.1.0.95`
  - `scipy==1.18.1`
  - `sounddevice==0.5.6`
  - `soundfile==0.14.0`
- Depth environment (`.venvs/moge2`):
  - `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`
  - `moge==3.0.0`, `utils3d-moge==1.7`, `pipeline==1.0.0`
  - `numpy==2.5.4`, `opencv-python-headless==5.1.0.95`, `onnx==1.23.2`, `onnxscript==0.7.2`

---

## 3. Connected Peripherals

### Camera (`/dev/video0`)
- Driver: `uvcvideo` (`6.8.12`), Card: `Acer A640: Acer A640`, Bus: `usb-0000:01:00.0-1`
- Pixel formats (`v4l2-ctl --list-formats-ext`):
  - `MJPG`: `3840x2160@30`, `2560x1440@{60,30}`, `1920x1080@{60,30}`, `1280x960@{60,30}`, `1280x720@{60,30}`, `1024x576@{60,30}`, `800x600@{60,30}`, `640x480@{60,30}`
  - `YUYV`: `640x480@30`, `640x360@30`
- Controls (`v4l2-ctl --list-ctrls`): `auto_exposure` (value `3`, Aperture Priority Mode), `exposure_time_absolute` (inactive when auto), `focus_automatic_continuous` (`1`), `autofocus` (`1`)
- Active capture mode: `1280x960`, `MJPG`, `60.000 fps`

### Audio (`sounddevice.query_devices()`)
- `0`: `qcs6490-rubikpi3-snd-card: - (hw:0,0)` (0 in, 2 out)
- `1`: `qcs6490-rubikpi3-snd-card: - (hw:0,1)` (0 in, 2 out)
- `2`: `qcs6490-rubikpi3-snd-card: - (hw:0,2)` (2 in, 0 out)
- `3`: `Acer A640: USB Audio (hw:1,0)` (2 in, 0 out) — webcam microphone only
- `4–10`: ALSA virtual/mixer devices (`sysdefault`, `default_playback`, `pipewire`, `dmix`, `default`)
- Configured `audio.device = "USB"` in `config/local.toml`; DSP currently reports `error: "no output device matching 'USB'"` (`running: false`) because no 6-channel USB DAC is connected.

---

## 4. Model Artifacts (`assets/models/`)

| File | Size | Precision / Format |
|---|---|---|
| `blaze_face_full_range.tflite` | `1.1 MB` (`1,083,786 B`) | FP32 TFLite (`192x192`, 2304 anchors) |
| `blaze_face_short_range.tflite` | `225 KB` (`229,746 B`) | FP32 TFLite (`128x128`, 896 anchors) |
| `moge2_vits.onnx` + `moge2_vits.onnx.data` | `1.5 MB` + `122 MB` | FP32 static ONNX (`1x3x392x518`, `num_tokens=1200`, opset 18, exported from `Ruicheng/moge-2-vits-normal`) |

---

## 5. Benchmarks & Measured Performance

### A. Raw Camera Read (`Camera.read()` with MJPG decode, no inference)
| Mode | Measured FPS | `read()` median | `read()` max |
|---|---|---|---|
| `1280x960 @ 30 fps` | `14.4 fps` | `68.7 – 68.9 ms` | `78.1 ms` |
| `1280x960 @ 60 fps` | `26.9 fps` | `35.9 ms` | — |
| `640x480 @ 60 fps` | `30.4 fps` | `33.6 ms` | — |

### B. Face Detection (`BlazeFace`) Benchmarks
Measured on `assets/captures/setup-20261202-014500/frames/000.png` (`1280x960`) or blank `1280x960` buffer:

| Model | Backend / Options | Input Region | Median / Measured Latency | Detection Result on Sample Frame |
|---|---|---|---|---|
| `blaze_face_full_range.tflite` | `mediapipe` (`1.2.3`, CPU) | `1280x960` full | `93.21 ms` (min `55.52 ms`) | 1 face |
| `blaze_face_full_range.tflite` | `mediapipe` (`1.2.3`, CPU) | `400x400` crop | `78.20 ms` (min `43.68 ms`) | — |
| `blaze_face_full_range.tflite` | `tflite:cpu` (LiteRT XNNPACK, 4 threads) | `1280x960` full | `35.01 ms` (real), `26.2–33.7 ms` (blank) | `0.83`, `[556.4, 132.0, 101.1, 101.1]` |
| `blaze_face_full_range.tflite` | `tflite:cpu` (LiteRT XNNPACK, 4 threads) | `400x400` crop | `28.8 ms` (min `19.2 ms`) | — |
| `blaze_face_short_range.tflite` | `tflite:cpu` (LiteRT XNNPACK, 4 threads) | `400x400` crop | `11.4 ms` (min `6.8 ms`) | — |
| `blaze_face_full_range.tflite` | `tflite:qnn-gpu` (`gpu_precision="0"`, `gpu_performance_mode="0"`) | `1280x960` full | `15.7 – 19.94 ms` (min `11.81 ms`) | `0.83`, `[556.4, 132.0, 101.1, 101.1]` |
| `blaze_face_full_range.tflite` | `tflite:qnn-gpu` (`gpu_precision="0"`, `gpu_performance_mode="1"`) | `1280x960` full | `13.72 ms` (min `10.22 ms`) | `0.83`, `[556.4, 132.0, 101.1, 101.1]` |
| `blaze_face_full_range.tflite` | `tflite:qnn-gpu` (`gpu_precision="2"` / FP16 default) | `1280x960` full | `11.5 ms` | `[]` (`max_logit = -0.469`) |
| `blaze_face_short_range.tflite` | `tflite:qnn-gpu` (`gpu_precision="2"` / FP16) | `400x400` crop | `5.33 ms` (min `2.14 ms`) | — |
| `blaze_face_full_range.tflite` | `tflite:qnn-htp` (`libQnnTFLiteDelegate.so`) | — | `30.64 – 46.40 ms` (CPU fallback) | Rejected by HTP (`SocModel doesn't support FP16`) |

### C. Depth Inference (`MoGe-2 ViT-S`) Benchmarks
Measured on `assets/captures/setup-20261202-014524` (`1280x960`):

| Method | Runtime / Provider | Frames | Load Time | Inference / Total Time | Output |
|---|---|---|---|---|---|
| `moge2-vits` (PyTorch) | `torch==2.15.0+cpu` (`level 5`) | `1` | — | `71.5 s` total | `focal 1077px (61.5° HFOV)`, `1.43–11.38 m` |
| `moge2_vits.onnx` | `CPUExecutionProvider` (`ORT 1.32`) | `1` | `1.17 s` | `16.59 s` infer | `(1, 392, 518, 3)` |
| `moge2_vits.onnx` | `QNNExecutionProvider` (`QnnGpu`, `ORT 1.32` + `onnxruntime-qnn 2.8.0`) | `1` | `9.55 s` | `3.86 s` infer (`14.8 s` CLI total) | `focal 1109px (60.0° HFOV)`, `0.40–3.05 m` |

### D. End-to-End Live App (`/api/events`) Progression

| Stage | State / Config | `camera_fps` | `detect_fps` | `infer_ms` | `latency_ms` | `app.py` CPU |
|---|---|---|---|---|---|---|
| Initial (`tflite:cpu`) | `search` (14 tiles `[1,2,3]`), single-thread `cam.read()` (`fps=30`) | `4.35` | `4.29` | `175.1 – 225.8 ms` | `191.6 – 249.5 ms` | `303%` |
| `tflite:qnn-gpu` (`prec=0`, `perf=0`) | `search` (14 tiles `[1,2,3]`), single-thread `cam.read()` (`fps=30`) | `2.47 – 5.17` | `3.48 – 5.17` | `145.3 – 184.3 ms` | `159.7 – 211.5 ms` | `64.3 – 107%` |
| + `_FrameReader` thread + `fps=60` + `search_levels=[1,2]` | `search` (5 tiles) | `21.9 – 27.0` | `10.8 – 13.6` | `58.0 – 70.3 ms` | `106.0 – 125.1 ms` | `81.8 – 92.7%` |
| + `gpu_performance_mode="1"` + A78 affinity (`4-7`) + GPU `performance` gov | `search` (5 tiles) | `24.47` | `13.34` | `64.4 ms` | `101.8 ms` | `67.0%` |
| + CPU `performance` gov (`policy0/4/7` max) | `track` (1 crop, face in view) | `28.41 – 28.73` | `19.14 – 19.23` | `8.50 – 9.25 ms` | `11.36 – 14.07 ms` | — |

Observed background desktop processes during live run (`ps`): `firefox` (`~76.6%` CPU rendering 3D point cloud of `301,107` points and MJPEG preview), `gnome-shell` (`~30.8%` CPU).

---

## 6. Observed QNN / NPU Runtime Behavior & Errors

1. **QNN HTP (`libQnnTFLiteDelegate.so`, `backend_type="htp"`):**
   - Initializes `/usr/lib/libQnnHtp.so` (`qairt-libs 2.49.0`) and completes graph preparation/sequencing, then fails op validation for every float layer in `blaze_face_full_range.tflite`:
     - `[1] <E> The SocModel doesn't support FP16`
     - `<E> QnnBackend_validateOpConfig failed 3110` / `error 0xc26`
   - Falls back to LiteRT XNNPACK CPU (`INFO: Created TensorFlow Lite XNNPACK delegate for CPU.`).
2. **ONNX Runtime QNN (`onnxruntime==1.32.0` + `onnxruntime-qnn==2.8.0`):**
   - `onnxruntime-qnn==2.8.0` uses ORT 2.x plugin EP (`onnxruntime_qnn.get_library_path()`) rather than auto-registering in `ort.get_available_providers()`; requires `ort.register_execution_provider_library(...)` and `SessionOptions.add_provider_for_devices(...)`.
   - `QnnHtp` (`onnxruntime_qnn.get_qnn_htp_path()`, QNN `2.52.0`) fails on `CreateDevice`:
     - With default `LD_LIBRARY_PATH`: `QNN_COMMON_ERROR_INCOMPATIBLE_BINARIES: Loaded libraries are of incompatible versions`
     - With `LD_LIBRARY_PATH` pointing to `onnxruntime_qnn`: `QNN_DEVICE_ERROR_INVALID_CONFIG: Invalid config values`
     - With system `/usr/lib/libQnnHtp.so` (`2.49.0`): `Unable to find a valid interface for /usr/lib/libQnnHtp.so`
   - `QnnGpu` (`onnxruntime_qnn.get_qnn_gpu_path()`) succeeds after installing `qcom-adreno-cl1`:
     - On `moge2_vits.onnx`, anti-aliased `Resize` (`Resize doesn't support anti-aliasing`) and `ReduceSum` (`error code 3110`) fall back to `CPUExecutionProvider`; remaining graph executes on `QNNExecutionProvider` (`3.86 s` infer).
3. **QNN GPU (`libQnnTFLiteDelegate.so`, `backend_type="gpu"`):**
   - Default `gpu_precision` (`"2"`, FP16) produces corrupted BlazeFace logits (`max_logit = -0.469`, 0 detections).
   - Setting `gpu_precision="0"` (FP32) matches CPU outputs identically (`score = 0.83`, `bbox = [556.4, 132.0, 101.1, 101.1]`).
   - Passing `gpu_kernel_repo_dir` yielded `init = 3640.8 ms` (run 1) and `5118.8 ms` (run 2) with `median = 19.09 ms` (vs `13.72 ms` without it and with `gpu_performance_mode="1"`).

---

## 7. Workspace Changes Applied During Investigation

- `config/__init__.py`, `tests/test_config.py`: Deep-merge `config/local.toml` (and explicit non-default config paths) onto `config/default.toml`.
- `config/local.toml`: Added `qnn_backend = "gpu"` under `[vision]` and `[depth]`, `fps = 60`, `search_levels = [1, 2]`.
- `config/camera.json`: `fps = 60` (`1280x960`).
- `vision/detector.py`: Added `create_onnx_session()` supporting ORT 2.x `onnxruntime_qnn` plugin registration; configured `_TFLiteBackend` (`gpu`) with `gpu_precision="0"` and `gpu_performance_mode="1"`.
- `tools/depth_infer.py`, `interface/setup.py`: Wired `create_onnx_session()` and `--qnn-backend` forwarding from `[depth]`.
- `interface/app.py`: Added `_FrameReader` background capture thread in `LiveTracker`.
- `tools/app.py`: Added `_tune_linux_performance()` pinning process affinity to upper half of CPU cores (`4–7`).
