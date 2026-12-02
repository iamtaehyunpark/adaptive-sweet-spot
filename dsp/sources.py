"""6-channel audio sources (channel order FL, FR, FC, LFE, SL, SR).

Test signals for the milestones:

* ``identify``  pink noise on one speaker at a time (FL, FC, FR, SR, SL, LFE) - wiring
                and level check; ``current`` names the active speaker.
* ``center``    the same (correlated) pink noise on all five mains: when the delays
                and levels are right, it fuses into one image at your head.
* ``front``     the same noise on FL + FR: a phantom center, the most sensitive test -
                moving 10 cm sideways pulls it into the nearer speaker without steering.
* ``surround``  the same on SL + SR.
* ``clicks``    an impulse on every main every 0.5 s - for measuring alignment with a
                microphone at the listening position.
* ``file``      a WAV/FLAC file (6-ch in WAV order; stereo -> FL/FR, mono -> FC), looped.
* ``object``    one mono sound placed anywhere in the room, panned over the speakers
                (dsp/panner.py): noise bursts (easiest to localize), steady noise, or a
                file mixed down to mono.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from pathlib import Path

import numpy as np

CHANNELS = 6
FL, FR, FC, LFE, SL, SR = range(6)
MAINS = [FL, FR, FC, SL, SR]
NAMES = ["FL", "FR", "FC", "LFE", "SL", "SR"]
IDENTIFY_ORDER = [FL, FC, FR, SR, SL, LFE]
TEST_KINDS = ["identify", "speaker", "center", "front", "surround", "clicks"]
AUDIO_EXTS = (".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3", ".caf", ".au")
NOISE_RMS = 10 ** (-20 / 20)  # -20 dBFS


def pink_noise(n: int, fs: int, seed: int = 1, lowpass_hz: float | None = None) -> np.ndarray:
    """Seamlessly looping pink noise (1/f spectrum shaped in the frequency domain)."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    shape = np.zeros_like(f)
    band = f >= 20
    shape[band] = 1 / np.sqrt(f[band])
    if lowpass_hz:
        shape[f > lowpass_hz] = 0
    x = np.fft.irfft(spec * shape, n)
    return (x * NOISE_RMS / x.std()).astype(np.float32)


class Silence:
    name = "off"

    def read(self, n: int) -> np.ndarray:
        return np.zeros((n, CHANNELS), np.float32)

    def info(self) -> dict:
        return {}


class TestSignal:
    def __init__(self, kind: str, fs: int, step_s: float = 1.5, gap_s: float = 0.4, speaker: str | None = None):
        if kind not in TEST_KINDS:
            raise ValueError(f"unknown test signal {kind!r}")
        self.name = kind
        self.fs = fs
        self.noise = pink_noise(fs * 8, fs)
        self.bass = pink_noise(fs * 8, fs, seed=2, lowpass_hz=120) if kind in ("identify", "speaker") else None
        self.pos = 0
        self.step = int(step_s * fs)
        self.gap = int(gap_s * fs)
        self.speaker = speaker if speaker in NAMES else "FL"
        self.current: str | None = self.speaker if kind == "speaker" else None

    def _loop(self, src: np.ndarray, n: int) -> np.ndarray:
        idx = (self.pos + np.arange(n)) % len(src)
        return src[idx]

    def read(self, n: int) -> np.ndarray:
        out = np.zeros((n, CHANNELS), np.float32)
        kind = self.name
        if kind == "identify":
            period = self.step + self.gap
            slot = (self.pos // period) % len(IDENTIFY_ORDER)
            ch = IDENTIFY_ORDER[slot]
            t = (self.pos + np.arange(n)) % period
            on = (t < self.step).astype(np.float32)
            src = self.bass if ch == LFE else self.noise
            out[:, ch] = self._loop(src, n) * on
            self.current = NAMES[ch]
        elif kind == "speaker":
            ch = NAMES.index(self.speaker)
            src = self.bass if ch == LFE else self.noise
            out[:, ch] = self._loop(src, n)
            self.current = self.speaker
        elif kind == "clicks":
            t = (self.pos + np.arange(n)) % (self.fs // 2)
            out[t == 0, :] = 0.5
            out[:, LFE] = 0
        else:
            chans = {"center": MAINS, "front": [FL, FR], "surround": [SL, SR]}[kind]
            x = self._loop(self.noise, n)
            for c in chans:
                out[:, c] = x
        self.pos += n
        return out

    def info(self) -> dict:
        return {"current": self.current} if self.name in ("identify", "speaker") else {}


class FileSource:
    """Streams a sound file from a reader thread (no disk access in the audio callback).

    When ``target_fs`` is provided and differs from the file's native sample rate, chunks
    are polyphase-resampled on the background reader thread so the audio stream never has
    to stop/reopen or fail on DACs that only accept 48 kHz.
    """

    CHUNK = 4096

    def __init__(self, path: str | Path, loop: bool = True, start_s: float = 0.0,
                 target_fs: int | None = None):
        import soundfile as sf

        self.path = Path(path)
        self.name = "file"
        self._file = sf.SoundFile(str(self.path))
        self.file_rate = int(self._file.samplerate)
        self.fs = int(target_fs) if target_fs else self.file_rate
        g = math.gcd(self.fs, self.file_rate)
        self._up = self.fs // g
        self._down = self.file_rate // g
        self._resample = self._up != self._down
        self.file_channels = self._file.channels
        self._file_frames = int(self._file.frames)
        if self._file_frames == 0 or self.file_channels not in (1, 2, 6):
            self._file.close()
            raise ValueError("audio must be non-empty mono, stereo, or 6-channel 5.1 (FL FR FC LFE SL SR)")
        self.duration_s = self._file_frames / self.file_rate
        self.total_frames = int(round(self._file_frames * self.fs / self.file_rate)) if self._resample else self._file_frames
        self.start_s = max(0.0, min(float(start_s), max(0.0, self.duration_s - 0.1)))
        start_file_frame = int(self.start_s * self.file_rate)
        self._file.seek(start_file_frame)
        self.position_frames = int(round(self.start_s * self.fs))
        self._seek_frame: int | None = None
        self._loop = bool(loop)
        self.paused = False
        self._chunks: deque = deque()
        self._buffered = 0
        self._lock = threading.Lock()
        self._need = threading.Event()
        self._need.set()
        self._running = True
        self.ended = False
        self._eof = False
        self._thread = threading.Thread(target=self._reader, daemon=True, name="FileSource")
        self._thread.start()

    def _to6(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), CHANNELS), np.float32)
        c = x.shape[1]
        if c == 1:
            out[:, FC] = x[:, 0]
        elif c == 2:
            out[:, FL], out[:, FR] = x[:, 0], x[:, 1]
        else:
            out[:, :min(c, CHANNELS)] = x[:, :CHANNELS]
        return out

    def seek(self, seconds: float) -> None:
        if not np.isfinite(seconds):
            raise ValueError("seek position must be finite")
        frame = min(self.total_frames, int(max(0.0, float(seconds)) * self.fs))
        with self._lock:
            self._seek_locked(frame)
        self._need.set()

    def _seek_locked(self, frame: int) -> None:
        self._seek_frame = frame
        self.position_frames = frame
        self._chunks.clear()
        self._buffered = 0
        self.ended = False
        self._eof = False

    @property
    def loop(self) -> bool:
        return self._loop

    @loop.setter
    def loop(self, enabled: bool) -> None:
        with self._lock:
            if bool(enabled) == self._loop:
                return
            self._loop = bool(enabled)
            # Read-ahead may already contain the next loop. Refill from the audible
            # playhead so turning loop off actually stops at the next end.
            self._seek_locked(self.position_frames)
        self._need.set()

    def _reader(self) -> None:
        resample_poly = None
        if self._resample:
            from scipy.signal import resample_poly
        while self._running:
            self._need.wait(0.2)
            self._need.clear()
            while self._running and self._buffered < self.fs:  # keep ~1 s buffered
                with self._lock:
                    seek_to = self._seek_frame
                    self._seek_frame = None
                if seek_to is not None:
                    src_frame = min(self._file_frames, int(round(seek_to * self.file_rate / self.fs))) \
                        if self._resample else min(self._file_frames, seek_to)
                    self._file.seek(src_frame)
                x = self._file.read(self.CHUNK, dtype="float32", always_2d=True)
                if len(x) > 0:
                    chunk = self._to6(x)
                    if self._resample:
                        chunk = resample_poly(chunk, self._up, self._down, axis=0).astype(np.float32)
                else:
                    chunk = None
                with self._lock:
                    if self._seek_frame is not None:
                        continue  # discard stale read if seek happened concurrently
                    if chunk is None:
                        if not self.loop:
                            self._eof = True
                            self.ended = self._buffered == 0
                            break
                        self._file.seek(0)
                        continue
                    self._chunks.append(chunk)
                    self._buffered += len(chunk)

    def read(self, n: int) -> np.ndarray:
        out = np.zeros((n, CHANNELS), np.float32)
        if self.paused:
            return out
        filled = 0
        with self._lock:
            while filled < n and self._chunks:
                c = self._chunks[0]
                take = min(n - filled, len(c))
                out[filled:filled + take] = c[:take]
                filled += take
                if take == len(c):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = c[take:]
            self._buffered -= filled
            self.ended = self._eof and self._buffered == 0
            if filled > 0:
                self.position_frames = (self.position_frames + filled) % self.total_frames if self.loop \
                    else min(self.position_frames + filled, self.total_frames)
        if self._buffered < self.fs // 2:
            self._need.set()
        return out

    def info(self) -> dict:
        return {"file": self.path.name, "file_channels": self.file_channels, "file_rate": self.file_rate,
                "start_s": self.start_s, "position_s": round(self.position_frames / self.fs, 2),
                "duration_s": round(self.duration_s, 2), "paused": self.paused, "loop": self.loop,
                "ended": self.ended}

    def close(self) -> None:
        self._running = False
        self._need.set()
        self._thread.join()
        self._file.close()


OBJECT_SIGNALS = ["bursts", "noise", "file"]


class ObjectSource:
    """A mono signal panned to 6 channels; the player sets the per-channel gains each
    block (ramped across the block, so moving the object never clicks)."""

    name = "object"

    def __init__(self, fs: int, signal: str = "bursts", file: str | Path | None = None, start_s: float = 0.0):
        if signal not in OBJECT_SIGNALS:
            raise ValueError(f"object signal must be one of {OBJECT_SIGNALS}")
        self.signal = signal
        self.fs = fs
        self.pos = 0
        self.noise = pink_noise(fs * 8, fs, seed=3) * 2.0  # -14 dBFS: a single source, not 5
        self.file = FileSource(file, start_s=start_s, target_fs=fs) if signal == "file" else None
        if self.file is not None:
            self.fs = self.file.fs
        self.gains = np.zeros(CHANNELS)
        self._target = np.zeros(CHANNELS)
        self.gains_low = np.zeros(CHANNELS)
        self._target_low: np.ndarray | None = None
        from .delay import DelayBank
        from .filters import DualBandCrossover, EarlyReflections, SpatialCueFilter

        self._delays = DelayBank(CHANNELS, 0.01, self.fs)
        self._cue = SpatialCueFilter(self.fs)
        self._early = EarlyReflections(self.fs)
        self._xover = DualBandCrossover(self.fs, 700.0)
        self.distance_m = 1.5
        self.elev_deg = 0.0
        self.room_mix = 0.0
        self.elevation_eq = True

    def set_gains(self, gains: np.ndarray) -> None:
        self._target = np.asarray(gains, dtype=float)
        self._target_low = None

    def set_spatial(self, gains: np.ndarray, delays_s: np.ndarray | None = None,
                    distance_m: float = 1.5, elev_deg: float = 0.0,
                    room_mix: float = 0.15, elevation_eq: bool = True,
                    gains_low: np.ndarray | None = None) -> None:
        self._target = np.asarray(gains, dtype=float)
        self._target_low = None if gains_low is None else np.asarray(gains_low, dtype=float)
        if delays_s is not None:
            self._delays.set_target(delays_s)
        else:
            self._delays.set_target(np.zeros(CHANNELS))
        self.distance_m = float(distance_m)
        self.elev_deg = float(elev_deg)
        self.room_mix = float(room_mix)
        self.elevation_eq = bool(elevation_eq)

    def _mono(self, n: int) -> np.ndarray:
        if self.file is not None:
            x = self.file.read(n)
            return x.sum(axis=1) / max(1, self.file.file_channels) ** 0.5
        idx = (self.pos + np.arange(n)) % len(self.noise)
        x = self.noise[idx]
        if self.signal == "bursts":  # 250 ms bursts every 0.5 s, 10 ms ramps
            t = ((self.pos + np.arange(n)) % (self.fs // 2)) / self.fs
            env = np.clip(np.minimum(t, 0.25 - t) / 0.01, 0, 1)
            x = x * env
        return x

    def read(self, n: int) -> np.ndarray:
        mono = self._mono(n)
        self.pos += n
        cued = self._cue.process(mono, self.distance_m, self.elev_deg)
        dry = cued if self.elevation_eq else mono
        ramp = np.arange(1, n + 1)[:, None] / n
        g = self.gains + (self._target - self.gains) * ramp
        self.gains = self._target.copy()
        low, high = self._xover.split(dry)  # keep filter history current in every pan mode
        if self._target_low is not None:
            g_low = self.gains_low + (self._target_low - self.gains_low) * ramp
            self.gains_low = self._target_low.copy()
            panned = (low[:, None] * g_low + high[:, None] * g).astype(np.float32)
        else:
            self.gains_low = self.gains.copy()
            panned = (dry[:, None] * g).astype(np.float32)
        y = self._delays.process(panned, 0.002)
        y = y + self._early.process(mono, self.room_mix)
        return y

    def info(self) -> dict:
        info = {"signal": self.signal}
        if self.file is not None:
            info.update(self.file.info())
        return info

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
