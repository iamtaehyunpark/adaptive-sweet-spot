# 5.1 Multichannel Player & Spatial Audio Upgrades

Reviewed against the implementation on 2026-11-12. This document describes implemented behavior, its limits, and the remaining hardware acceptance checks.

## 1. Purpose and scope

Make mono/stereo playback useful on physical 5.1 speakers, add file transport and speaker diagnostics, and offer alternative object-panning and room effects in both Static and Follow modes.

Using every speaker is an optional presentation choice, rather than a measure of localization accuracy. Pairwise VBAP deliberately uses one or two mains for a focused source. The wider algorithms trade some focus for broader coverage.

The renderer remains **horizontal 5.1**. Object height affects Euclidean distance and an optional brightness cue; it does not provide independently controlled elevation or a measured HRTF. Treat height/depth effects as perceptual approximations pending listening tests.

## 2. Playback and routing

### Supported sources and formats

- Internal channel order: **FL, FR, FC, LFE, SL, SR**.
- Files accept mono, stereo, or six channels. Mono maps to FC; stereo maps to FL/FR. Six-channel files must already use the internal order: channel masks and codec-specific layouts are not automatically remapped.
- Empty files and other channel counts are rejected rather than silently treating quad/7.1 channels as 5.1.
- Recognized extensions: `.wav`, `.flac`, `.aiff`, `.aif`, `.ogg`, `.mp3`, `.caf`, `.au`. Actual decoding depends on the installed soundfile/libsndfile build; an extension alone does not guarantee support.
- Live input uses six channels when available, otherwise stereo or mono. Mono input uses the same FC mapping as files. Device channel order must be checked with the speaker tests.
- Files play at their native sample rate, reopening the device when needed. There is no sample-rate conversion; unsupported device rates can still fail.

### Upmixing

`Upmixer` in [dsp/filters.py](../dsp/filters.py) applies only to mono/stereo file and live-input sources:

| Mode | Behavior |
| --- | --- |
| `off` | Preserve mono FC or stereo FL/FR routing. |
| `surround` (default) | Fixed mid/side matrix to the fronts/center, plus delayed and filtered surrounds. |
| `all` | Copy left/right to front and surround pairs; derive center from their average. |

`surround` uses a 15 ms surround delay and nominal 7 kHz low-pass. Its surround feeds contain both side energy and some original left/right signal, so correlated mono can reach the surrounds. This is a fixed matrix, not adaptive steering or source separation. Some content can naturally cancel in particular channels.

### Subwoofer feed

`BassManager` adds an 80 Hz, second-order Butterworth low-pass sum of the five mains to the LFE output:

- `auto` (default): enabled for sources without a dedicated LFE feed. Six-channel file/input sources are assumed to carry LFE; the channel's actual content is not inspected.
- `on`: also add derived bass to existing LFE, including test sources.
- `off`: preserve the original LFE feed only.

This is **bass augmentation**, not a full crossover: the mains remain full range. It does not implement cinema LFE gain calibration or a high-pass for small speakers. Receiver bass management can duplicate this feed. The sum is scaled by `1/sqrt(5)`, which does not guarantee peak headroom for correlated signals. Keep master headroom; the final output clips to [-1, 1], rather than using a transparent limiter.

### File transport and upload

[FileSource](../dsp/sources.py) reads ahead on a worker thread and exposes pause, seek, loop, position, duration, and playback-end status. End status follows consumption of buffered audio. Disabling loop discards prefetched repeats and refills from the audible playhead. Seek can reach the exact end; Play restarts an ended file from zero.

`POST /api/audio/upload` accepts a raw audio body and a percent-encoded UTF-8 `X-Filename`. The server limits uploads to **128 MiB**, checks the audio header/frame count/channel count with soundfile, sanitizes the basename, and adds a unique suffix so existing files remain intact. It saves accepted media in `assets/audio`; users manage persistent media there. This header check does not decode every frame in advance.

The Sound tab provides an always-available **+ File** button, a file selector, Play/Pause, a seek bar, elapsed/duration display, and a loop toggle. Network/upload failures are reported in the UI. Playback position is the consumed source position, excluding downstream delay/device latency; pause and seek may leave a short effect/delay tail.

### Speaker controls

Each speaker row exposes single-speaker test, mute, and solo. Mute takes precedence over solo. These operate on logical channels before virtual rendering/downmix; they identify physical speakers only in direct six-channel output mode. In `auto` bass mode the single-speaker and identify tests remain isolated from derived bass, apart from short existing filter/delay tails. Forced `on` bass mode can feed the subwoofer during a main-speaker test.

The control API also accepts per-speaker `trim` (clamped to ±12 dB) and `channel_map`. The latter applies only to direct six-channel output and follows NumPy indexing: `output[:, j] = logical[:, channel_map[j]]`. These are API controls, not per-row UI editors, and are not persisted by this change.

## 3. Object panning and room effects

### Panning algorithms

[dsp/panner.py](../dsp/panner.py) offers:

| Mode | Implementation and tradeoff |
| --- | --- |
| `allrad` (default) | Second-order circular harmonics, sampled onto a 16-direction virtual ring and mapped to physical mains with VBAP. Separate low/high gain vectors. |
| `mdap` | Sum five VBAP directions across a spread-controlled arc, then normalize. Zero spread reduces to VBAP. |
| `dbap` | Blend VBAP with normalized angular Gaussian weights over all mains. This is angular spread, not conventional distance-based DBAP. |
| `vbap` | Horizontal pairwise panning; spread has no effect. |

All modes leave LFE to bass augmentation and use 3D object distance for level, with reference 1.5 m and gain clamped to 0.25–2.0. Follow keeps the object's seat-relative offset relative to the listener and rotates it with head yaw. Static/Bypass keep it fixed in room coordinates and pan relative to the seat.

The `allrad` implementation is **AllRAD-inspired**, rather than a verified reference decoder. Its low band retains signed basic-decoder lobes; its high band applies second-order max-rE weights and clips negative virtual-ring lobes. Clipping and independent gain normalization alter the theoretical decoder properties. No test currently proves exact velocity-vector reconstruction, optimal energy vectors, or direction-invariant acoustic loudness on irregular arrays. Reference AllRAD assesses layout-dependent energy and source width; see the [IEM AllRADecoder guide](https://plugins.iem.at/docs/allradecoder/).

`DualBandCrossover` uses a nominal 700 Hz second-order low-pass and residual `high = input - low`. They reconstruct the input when the same gains are applied to both. This is not a brick-wall frequency division or a matched Linkwitz–Riley crossover; different pan gains can change the spectral response around crossover.

### Optional spatial effects

- **Directional micro-delays** (`haas_pan`, default **false**): up to 1.5 ms across mains before the steering engine. Available in the Sound tab for A/B testing. Treat this as an artistic effect: adding inter-speaker timing offsets can change timbre and localization, so it is not assumed to improve the coherent decoder. Precedence depends on stimulus and delay; see [The Precedence Effect in Sound Localization](https://pmc.ncbi.nlm.nih.gov/articles/PMC4310855/).
- **Height / distance EQ** (`elevation_eq`, default true): object-only high-shelf shaping around 5 kHz, with up to ±3 dB from elevation and up to 6 dB attenuation beyond 1.5 m. The UI toggle controls both parts. This is a brightness heuristic, not a pinna model or physical air-absorption simulation.
- **Early reflections** (`room_reverb`, default 0.15, range 0–0.5): one fixed delayed reflection per main, at 11.3–29.9 ms with a nominal 4.5 kHz low-pass. Delay/sign differences provide an ambience bed, but do not guarantee decorrelation. The taps do not follow measured room geometry. Their level is independent of direct distance gain, so distant objects have a greater relative wet contribution.
- **Virtual surround** adds a speaker-elevation shelf in addition to its existing headphone cues. This models virtual speaker elevation; it does not reconstruct the original object's elevation after panning.

Filter histories continue advancing while the object effects are bypassed, preventing old reflection/filter content from returning when re-enabled. Most gain/delay changes ramp or slew, but bypass toggles, seek, mute, and solo are not guaranteed click-free.

## 4. Review fixes

The review added regression coverage and corrected:

1. Stereo upmix asymmetry caused by reading a NumPy view after overwriting FL.
2. Silent/incorrect mono live-input upmix caused by writing mono into FL instead of FC.
3. Premature file-end reporting, stale prefetched loops after disabling loop, and inability to seek to the exact end.
4. Empty-file looping and ambiguous multichannel truncation/routing.
5. A source-swap race that could close a file while the audio callback was reading it; source reads and swaps now share the player lock.
6. Stale reflection, EQ, and crossover histories when changing effects/panning modes.
7. Overwriting uploads, accepting arbitrary bytes by extension alone, Unicode filename header failures, and missing network-error handling.
8. An inaccessible first-upload path and missing replay behavior after playback ends.
9. Unqualified 3D/AllRAD claims, stale verification counts, and machine-specific document links.

No launcher CLI arguments changed, so `homemade.toml` requires no changes.

## 5. Verification and acceptance

Automated review checks:

- Initial full suite before review fixes: `uv run pytest -q` — **95 passed**.
- Focused DSP and upload suite: `uv run pytest tests/test_dsp.py tests/test_audio_upload.py -q` — **48 passed**.
- Final full suite after review fixes: `uv run pytest -q` — **111 passed**.
- JavaScript syntax: `node --check interface/web/app.js`.
- Patch whitespace: `git diff --check`.

Coverage includes stereo mirror symmetry, mono live routing in every upmix mode, playback EOF versus read-ahead EOF, loop changes, seeking/replay, unsupported files, upload validation and preservation, Unicode names, and reflection bypass history, alongside the existing DSP checks.

Physical speaker listening, device rate changes, and interactive browser transport still require acceptance testing; automated checks do not establish perceptual 3D accuracy. Suggested checks:

1. Select direct Speakers rendering on a six-channel device. Test each speaker at low volume and confirm channel order before applying upmixing.
2. Compare mono, correlated stereo, wide stereo, and native six-channel files with upmix off/surround/all. Native six-channel files should bypass upmixing.
3. Compare subwoofer auto/on/off with receiver bass processing accounted for; check headroom with correlated bass and positive trims.
4. Upload, pause/resume, seek to start/end, disable loop near EOF, replay after EOF, and switch among files at supported sample rates.
5. Orbit the object in Static and Follow, then vary height and distance. Compare VBAP with the wider modes, and toggle micro-delays/EQ/reflections individually. Listen for coloration, image jumps, and unwanted tails.
6. Monitor clipping and xruns on the target hardware. The Python callback still allocates arrays and recomputes decoder geometry; there is no hard real-time performance guarantee. Decoder caching and measured localization/frequency-response sweeps are useful next improvements.
