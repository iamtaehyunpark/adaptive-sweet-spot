# RUBIK Pi 3 performance specification for Adaptive Sweet Spot

Optimize for the age and accuracy of the listener position when the corresponding audio reaches the DAC. During room setup, optimize time to a usable metric room estimate. These objectives select different models, precision settings and scheduling policies. Sections 1–7 below preserve the original board investigation. All targets and changes in this specification are proposed until reproduced on the deployed image.

## Starting configuration and release targets

Start live trials with the full-range BlazeFace TFLite model on QNN GPU, precision option `"0"`, performance mode `"1"`, a single tracking crop, search levels `[1, 2]` and the Acer camera requesting 1280×960 MJPG at 60 Hz. This combination provides a working reference. The board report measured about 28 delivered frames/s and 19 detections/s in tracking. It also measured a missed face with the faster FP16 setting. The HTP selection in `config/rubikpi.toml.example` requires a separately qualified model and runtime. Its sub-millisecond estimate is unverified for the shipped graph.

| Workload | First release gate on a warmed board | Measurement |
|---|---|---|
| Moving listener, face visible | At least 25 distinct delivered frames/s and 20 fresh fixes/s during continuous rapid motion. Host-frame-available to bridge send p95 ≤ 25 ms | Count unique camera sequence numbers and actual detector updates. Report motion-onset delay separately after idle |
| Listener leaves or returns | p95 ≤ 250 ms from first labeled visible frame to correct reacquisition across 100 entries | Include small faces, corners and motion. Count misses as failures and publish search coverage time |
| Physical steering | Proposed p95 motion-to-output ≤ 80 ms during continuous movement | Record a synchronized visible motion cue and DAC output on a shared acquisition clock. Use a known audio probe and detect the corresponding channel gain/delay change |
| Six-channel playback | Zero output underflows in a 30-minute mixed-load run at 48 kHz. At 128 samples, p99 callback compute ≤ 1.33 ms | Block deadline is 2.67 ms. Record worst case, callback count, device latency, channel mapping and late callbacks |
| Setup depth | First target ≤ 5 s warm per frame and ≤ 20 s cold for one usable frame, including export of the result | Report total time for the configured multi-frame capture too. Check metric scale and field of view against labels |

Choose the fastest candidate that passes quality, audio and sustained-load gates for its workload. Keep idle adaptive detection enabled and score stationary jitter independently. Failure of a proposed gate calls for a measured bottleneck and a documented operating limit. The historical live measurements lacked a six-channel DAC and cannot qualify the combined system.

## Compute placement and runtime qualification

| Engine | Initial work assignment | Experiment that earns a change |
|---|---|---|
| Kryo A78 / A55 | Reserve scheduling headroom for PortAudio and frame ingestion. Start lightweight web, metrics and background jobs on efficiency cores where allowed | Compare default scheduling, existing upper-half affinity in `tools/app.py`, and per-thread placement. Inspect each worker's effective affinity after creation. Sweep CPU inference thread counts 1, 2 and 4 with BLAS/OpenCV pools capped to avoid nested workers |
| Adreno GPU | Live FP32 face inference. Reuse one interpreter across frames. Run static MoGe ONNX on GPU during setup | Profile precision per graph, first invocation, warm kernels, staging copies and partitions. Compare simultaneous depth and tracking against serialized operation |
| Hexagon HTP | Candidate for fixed-shape quantized face and future dense vision/audio networks | Start with an image-matched vendor INT8 example on the service account. Then compile the application graph, verify delegated operations, compare full outputs and measure the complete pipeline |
| Spectra ISP, video engines | Explore ISP scaling/color conversion on a supported CSI sensor. Probe actual codec support for any compressed stream | Current UVC MJPG input needs its own decode benchmark. Enumerate camera formats, installed GStreamer elements and negotiated caps. Prove buffer import and codec support before budgeting a hardware path |
| Shared RAM and storage | Preallocate active tensors and audio buffers. Keep only useful sessions resident and load calibration assets off the live path | Record peak RSS per worker, system available memory, faults and memory pressure during setup, viewer use and model switches. Evict idle depth sessions if live deadlines or memory headroom suffer |

The board combines heterogeneous CPU cores, GPU, ISP, video hardware and shared memory. Thundercomm lists integer HTP and floating-point GPU paths for the QCS6490 TFLite workflow. The Ubuntu guide demonstrates explicit delegate selection and the QCS6490 proxy compile target. Qualify each artifact on the actual board image. [Board specifications](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.1.0/quick-start/) · [AI developer workflow](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.1.2/ai-developer-workflow/) · [Ubuntu deployment guide](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.0.0-u/Application%20Development%20and%20Execution%20Guide/Building%20AI%20Models/qualcomm_ai_hub/)

### Admission procedure for each model

1. Record the artifact digest, source revision, runtime and delegate versions, input shapes/layout/ranges, output meanings, preprocessing, calibration data revision and CPU reference outputs. A replacement detector must provide the eye landmarks used for head pose and distance, or account for a second landmark model in every timing.
2. Export batch-one static shapes for interactive inference. Benchmark CPU FP32 first, GPU FP32/FP16 separately, then vendor-supported quantized HTP artifacts. Fit quantization scales on representative near/far faces, low light, empty rooms and real tracking crops. Keep evaluation clips disjoint. Bind integer input/output scales and zero points to the artifact.
3. Inspect graph placement and per-partition times. Count tensor transfers and synchronizations. Compare a partially delegated graph with CPU-only. A successful session constructor is insufficient evidence of acceleration. On this image, isolate system LiteRT/QAIRT from the ORT plugin's bundled QNN libraries. Match host backend, stub and DSP skeleton versions before debugging unsupported operators.
4. Test golden tensors before and after decode. Compare recall at the same false-positive rate, eye midpoint/IPD error, yaw, metric position and stationary jitter. Proposed limits are ≤ 1 percentage point recall loss and ≤ 10% increase in p95 position error relative to the reference on the same labeled clips. Also check the configured physical position tolerance. Reject a fast graph that fails any gate.
5. Cache accepted choices by model hash, shape, precision, board image and runtime version. Invalidate compiled contexts on mismatch. At startup run a known-input probe, expose requested and effective placement plus fallback reason, and use the last qualified backend or CPU on failure. In benchmark mode fail a requested accelerator run if required partitions fell back.
6. For future segmentation or pose models measure output resize, mask readback and landmark decode. For streaming audio models measure windowing delay, hop deadline and state continuity. For optional autoregressive models measure first-token latency, steady tokens/s and peak KV-cache memory at the supported context limit. Run best-effort workloads in bounded workers and admit them only after contention testing. Publish unsupported shapes/operators and the validated CPU path for each model family.

## Live pipeline changes in priority order

1. **Capture freshness.** Instrument the existing `_FrameReader` in `interface/app.py`. Carry camera sequence, driver timestamp and clock domain when available, host read completion, dequeue and bridge-send time. Count overwritten frames, duplicates and adaptive skips separately. Preserve a single latest-frame slot with explicit ownership until consumers release each buffer. On camera restart, discard pending frames and reset time-dependent state.
2. **Camera and preprocessing.** Compare 640×480 YUYV/30, 640×480 MJPG/60 and 1280×960 MJPG/60 at equal lighting. Record negotiated mode, exposure, USB throughput, decode-only CPU time and distant-face recall. Scale/crop directly into reusable model input where supported. Keep one transform for letterbox, crop origin and orientation and invert it for every landmark. Validate calibration after resolution or aspect changes. Time each copy before introducing DMA-BUF sharing and include fence waits in that comparison.
3. **Search and track.** In `vision/tracker.py` bound search work per frame. Try one full-frame pass followed by rotating finer tiles on fresh frames until acquired. Log worst-case revisit interval for every tile. In tracking, compare the full-range crop against the short-range graph using distance-stratified clips. Keep `vision/rate.py` motion wake-up and measure the age of the last actual observation during skips. Expire stale fixes on loss. Compare alternatives on listener identity continuity, first detection and jitter.
4. **Preview and browser.** In `interface/app.py` move preview resize/JPEG to a rate-limited consumer with one pending frame. Encode once for all clients, skip encoding when nobody subscribes and drop a stale preview under pressure. Decimate the setup point cloud for interactive display while retaining metric data at full resolution. Compare headless, remote viewer and local Firefox with identical clips. Include compositor CPU/GPU load.
5. **Audio.** Instrument the PortAudio callback in `dsp/player.py` with preallocated counters. Move file I/O, source setup, UI meters and expensive target recomputation out of the deadline path where profiling justifies it. Publish coherent control snapshots and swap them at block boundaries. Preserve gain/delay smoothing, filter history and channel order. Preallocate scratch for `dsp/engine.py` and delay lines, then profile a native vectorized kernel only for remaining hotspots. Compare 128 and 256 frames with physical loopback, playback plus tracking, virtual stereo and true six-channel output. Validate transitions during listener loss and device changes.

## Depth and room setup

Use one setup worker owned by `interface/setup.py`. Compare a persistent warm session to the existing process lifetime, including startup, resident memory and cancellation. For a burst of three frames, load once, reuse tensors and release large intermediates after each frame. On GPU contention, yield between frames or defer setup until live work ends. Report setup wall time including capture, model load, inference, metric reconstruction and file output.

The measured GPU ONNX and PyTorch runs returned substantially different distance ranges. Use `tools/depth_bench.py` capture, annotate and evaluate on identical frames with tape-measured distances spanning the room. Check focal length, valid pixel fraction, signed depth bias and p95 absolute distance error by range. Require no more than 10% regression in p95 absolute error against the approved reference and agreement with the installation's speaker-placement tolerance before promoting an export. Profile CPU partitions for Resize and ReduceSum. Try equivalent export rewrites or smaller static token grids one at a time and repeat the geometry checks after each change.

## Benchmark protocol and rollout

- Snapshot the git revision, model hashes, merged configuration, camera/audio device names, OS, firmware/runtime packages, governor, affinity, cooling and ambient temperature. Enumerate with `v4l2-ctl --list-formats-ext`, `uv run python tools/dsp.py --list-devices` and `lscpu -e`. Record actual clocks and thermal zones periodically throughout the run.
- Use deterministic replay for model and tracker comparisons and a separate live run for sensor, scheduling and DAC measurements. Record cold process launch separately. Warm each backend for 50 invokes, then collect at least 1,000 timed invokes across three independent runs. Report p50/p95/p99, worst case and sample counts per state. Synchronize asynchronous device work at output consumption. Time capture-to-send and motion-to-DAC independently of the existing UI latency field.
- Run the matrix incrementally: camera only, detector replay, live search, rapid motion tracking, audio only, combined audio/vision, combined with preview, then combined with setup requested. Repeat the worst passing combination for 30 minutes. Sample temperatures, throttling, memory, per-thread CPU and wall power if a meter is available. Compare the first and last five minutes. Prefer the profile with the lowest sustained p95 output age among those passing all gates.
- Deliver instrumentation and baseline first, then camera/search/preview improvements, then provider qualification and audio tuning. Promote each change independently after running the relevant existing tracker, rate, spatial, head-pose, DSP, bridge and RUBIK Pi tests. Exercise the normal webapp and systemd service with the service user's device permissions. Verify graceful degradation after accelerator initialization failure, camera disconnect and a slow viewer.
- Store raw timings, accuracy summaries and effective configuration per run. For Homemade use `HOMEMADE_OUTPUT_DIR` (fallback `./outputs`) and emit artifact records for completed reports. Keep the desktop defaults portable. Promote validated choices via board-specific overrides and retain the previous model/profile pair for rollback. Any new launcher argument requires a matching manifest input.

## Historical board evidence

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
