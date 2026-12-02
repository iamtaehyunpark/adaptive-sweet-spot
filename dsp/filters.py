"""Click-free per-channel high shelf (off-axis treble correction).

A first-order shelf written as ``x + (g - 1) * highpass(x)``: the high-pass filter is
fixed, only the gain g changes, ramped per sample - so changing the boost can never
cause zipper noise (unlike recomputing biquad coefficients on the fly).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, lfilter, sosfilt


class ShelfBank:
    def __init__(self, channels: int, corner_hz: float, sample_rate: int):
        # first-order high-pass (bilinear transform)
        k = math.tan(math.pi * corner_hz / sample_rate)
        a1 = (k - 1) / (k + 1)
        b0 = 1 / (1 + k)
        self.b = np.array([b0, -b0])
        self.a = np.array([1.0, a1])
        self.zi = np.zeros((1, channels))
        self.gain = np.ones(channels)  # linear high-frequency gain, current

    def process(self, x: np.ndarray, target_db: np.ndarray) -> np.ndarray:
        target = 10 ** (np.asarray(target_db) / 20)
        hp, self.zi = lfilter(self.b, self.a, x, axis=0, zi=self.zi)
        n = len(x)
        ramp = np.arange(1, n + 1)[:, None] / n
        g = self.gain + (target - self.gain) * ramp
        self.gain = target
        if np.allclose(g, 1.0):
            return x
        return (x + (g - 1) * hp).astype(np.float32)


class BassManager:
    """Add low-passed mains to LFE; mains remain full range (bass augmentation)."""

    def __init__(self, sample_rate: int, crossover_hz: float = 80.0):
        self.fs = sample_rate
        self.sos = butter(2, crossover_hz / (0.5 * sample_rate), btype="lowpass", output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        self.zi[:] = 0.0

    def process(self, x: np.ndarray, mains_idx=(0, 1, 2, 4, 5), lfe_idx: int = 3) -> np.ndarray:
        """Route <crossover_hz energy from mains into LFE without mutating ``x``."""
        y = x.copy()
        mono_mains = y[:, mains_idx].sum(axis=1) * (1.0 / math.sqrt(len(mains_idx)))
        lp, self.zi = sosfilt(self.sos, mono_mains.astype(np.float64), zi=self.zi)
        y[:, lfe_idx] = y[:, lfe_idx] + lp.astype(np.float32)
        return y


UPMIX_MODES = ("off", "surround", "all")


class Upmixer:
    """Stereo / mono -> 5.1 upmixer (active Mid-Side matrix with delayed, filtered surrounds)."""

    def __init__(self, sample_rate: int, surround_delay_ms: float = 15.0, surround_lp_hz: float = 7000.0):
        self.fs = sample_rate
        self.delay_samples = max(1, int(round(surround_delay_ms * 0.001 * sample_rate)))
        self._buf = np.zeros((self.delay_samples, 2), dtype=np.float32)
        self.sos = butter(1, min(surround_lp_hz, 0.45 * sample_rate) / (0.5 * sample_rate),
                          btype="lowpass", output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2, 2), dtype=np.float64)

    def reset(self) -> None:
        self._buf[:] = 0.0
        self.zi[:] = 0.0

    def process(self, x: np.ndarray, in_channels: int, mode: str = "surround") -> np.ndarray:
        """Upmix 1-ch or 2-ch audio inside a 6-ch buffer (FL=0, FR=1, FC=2, LFE=3, SL=4, SR=5)."""
        if mode == "off" or in_channels >= 3 or mode not in UPMIX_MODES:
            return x
        y = x.copy()
        if in_channels == 1:
            # FileSource puts 1ch in FC (idx 2); treat as mono center
            m = y[:, 2]
            l = m * 0.7071
            r = m * 0.7071
        else:
            # Copies matter: assigning FL below must not alter the input used for FR.
            l = y[:, 0].copy()
            r = y[:, 1].copy()

        if mode == "all":
            y[:, 0] = l
            y[:, 1] = r
            y[:, 2] = 0.5 * (l + r)
            y[:, 4] = l
            y[:, 5] = r
            return y

        # mode == "surround": active Mid-Side matrix
        mid = 0.5 * (l + r)
        side = 0.5 * (l - r)
        y[:, 2] = 0.7071 * mid
        y[:, 0] = 0.85 * l - 0.15 * r
        y[:, 1] = 0.85 * r - 0.15 * l

        surr = np.stack([0.65 * side + 0.25 * l, -0.65 * side + 0.25 * r], axis=1).astype(np.float32)
        combined = np.concatenate([self._buf, surr], axis=0)
        delayed = combined[:len(surr)]
        self._buf = combined[len(surr):]
        filtered, self.zi = sosfilt(self.sos, delayed.astype(np.float64), axis=0, zi=self.zi)
        y[:, 4] = filtered[:, 0].astype(np.float32)
        y[:, 5] = filtered[:, 1].astype(np.float32)
        return y


class SpatialCueFilter:
    """Mono air-absorption + elevation spectral cue filter (click-free per-sample ramp)."""

    def __init__(self, sample_rate: int, corner_hz: float = 5000.0):
        k = math.tan(math.pi * min(corner_hz, 0.45 * sample_rate) / sample_rate)
        a1 = (k - 1) / (k + 1)
        b0 = 1 / (1 + k)
        self.b = np.array([b0, -b0])
        self.a = np.array([1.0, a1])
        self.zi = np.zeros(1)
        self.gain = 1.0

    def reset(self) -> None:
        self.zi[:] = 0.0
        self.gain = 1.0

    def process(self, x: np.ndarray, distance_m: float = 1.5, elev_deg: float = 0.0) -> np.ndarray:
        air_db = max(-6.0, -1.2 * max(0.0, distance_m - 1.5))
        elev_db = 3.0 * max(-1.0, min(1.0, elev_deg / 45.0))
        target = 10 ** ((air_db + elev_db) / 20.0)
        hp, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        n = len(x)
        ramp = np.arange(1, n + 1) / n
        g = self.gain + (target - self.gain) * ramp
        self.gain = target
        return (x + (g - 1.0) * hp).astype(np.float32)


class EarlyReflections:
    """Fixed delayed reflection bed across mains (FL, FR, FC, SL, SR)."""

    TAPS_MS = (11.3, 15.7, 19.1, 24.3, 29.9)
    MAINS = (0, 1, 2, 4, 5)

    def __init__(self, sample_rate: int, lp_hz: float = 4500.0):
        self.fs = sample_rate
        self.delays = [max(1, int(round(ms * 0.001 * sample_rate))) for ms in self.TAPS_MS]
        self.max_d = max(self.delays) + 1
        self.hist = np.zeros(self.max_d, dtype=np.float32)
        self.sos = butter(1, min(lp_hz, 0.45 * sample_rate) / (0.5 * sample_rate),
                          btype="lowpass", output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        self.hist[:] = 0.0
        self.zi[:] = 0.0

    def process(self, mono: np.ndarray, mix: float = 0.15) -> np.ndarray:
        """Return (n, 6) early-reflection bed for a mono source."""
        n = len(mono)
        out = np.zeros((n, 6), dtype=np.float32)
        # Advance history even while bypassed, so enabling the effect cannot replay
        # reflections from an earlier point in the source.
        lp, self.zi = sosfilt(self.sos, mono.astype(np.float64), zi=self.zi)
        buf = np.concatenate([self.hist, lp.astype(np.float32)])
        signs = (1.0, -1.0, 1.0, -1.0, 1.0)
        gains = (0.38, 0.36, 0.30, 0.34, 0.32)
        for ch, d, sgn, g in zip(self.MAINS, self.delays, signs, gains):
            start = self.max_d - d
            out[:, ch] = buf[start:start + n] * (sgn * g * mix)
        self.hist = buf[-self.max_d:]
        return out


class DualBandCrossover:
    """Complementary 700 Hz low/high splitter (low + high == x) for dual-band AllRAD."""

    def __init__(self, sample_rate: int, crossover_hz: float = 700.0, channels: int = 1):
        self.channels = channels
        self.sos = butter(2, min(crossover_hz, 0.45 * sample_rate) / (0.5 * sample_rate),
                          btype="lowpass", output="sos")
        shape = (self.sos.shape[0], 2) if channels == 1 else (self.sos.shape[0], 2, channels)
        self.zi = np.zeros(shape, dtype=np.float64)

    def reset(self) -> None:
        self.zi[:] = 0.0

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp, self.zi = sosfilt(self.sos, x.astype(np.float64), axis=0, zi=self.zi)
        low = lp.astype(np.float32)
        high = (x - low).astype(np.float32)
        return low, high
