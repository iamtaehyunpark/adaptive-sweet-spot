"""Sound object panning: one mono source at a position in the room -> 5.1 channel gains.

Supports AllRAD-inspired dual-band circular decoding, MDAP, and:
* 2D VBAP (Pulkki 1997) over the five mains (``spread=0``): sharp pair-wise panning
  between the two speakers bracketing the object's direction.
* Spread / all-speaker panning (``spread > 0``): smoothly distributes energy across all
  five mains based on angular proximity (DBAP / raised-cosine), blending from sharp VBAP
  at 0 to wide all-speaker envelopment at 1.

Directions are taken from where the speakers actually stand as seen from the reference
(the listener in Follow mode, else the seat) - so the object keeps its direction when
the listener moves. Level follows the object's distance (1/d, re-referenced to REF_M,
clamped). The LFE gets nothing here (bass management handles subwoofer routing).
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import Layout

REF_M = 1.5                 # object distance rendered at unity gain
GAIN_RANGE = (0.25, 2.0)    # distance gain limits (-12 .. +6 dB)
PAN_MODES = ("allrad", "mdap", "dbap", "vbap")


def _vbap_unit(mains: np.ndarray, az: np.ndarray, target: float, n_spk: int) -> np.ndarray:
    """Unit-norm 2D VBAP gains over sorted ``mains`` at azimuths ``az``."""
    gains = np.zeros(n_spk)
    n = len(mains)
    for k in range(n):
        a, b = az[k], az[(k + 1) % n]
        span = (b - a) % (2 * math.pi) or 2 * math.pi
        off = (target - a) % (2 * math.pi)
        if off <= span + 1e-9:
            base = np.array([[math.sin(a), math.cos(a)], [math.sin(b), math.cos(b)]])
            p = np.array([math.sin(target), math.cos(target)])
            g = np.linalg.solve(base.T, p) if abs(np.linalg.det(base)) > 1e-6 else np.array([1.0, 0.0])
            g = np.clip(g, 0, None)
            g /= max(np.linalg.norm(g), 1e-9)
            gains[mains[k]], gains[mains[(k + 1) % n]] = g
            break
    return gains


def _sorted_mains(layout: Layout, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mains = np.where(~layout.lfe)[0]
    az = np.array([math.atan2(*(layout.positions[i][:2] - ref[:2])) for i in mains])
    order = np.argsort(az)
    return mains[order], az[order]


def vbap_gains(layout: Layout, reference, obj) -> np.ndarray:
    """Per-speaker gains (layout order) placing a source at ``obj`` as heard from ``reference``."""
    ref = np.asarray(reference, dtype=float)
    mains, az = _sorted_mains(layout, ref)
    v = np.asarray(obj, dtype=float) - ref
    dist = float(np.linalg.norm(v))
    horiz = float(np.hypot(v[0], v[1]))
    target = math.atan2(v[0], v[1]) if horiz > 1e-6 else 0.0
    gains = _vbap_unit(mains, az, target, len(layout.names))
    distance_gain = float(np.clip(REF_M / max(dist, 0.05), *GAIN_RANGE))
    return gains * distance_gain


def mdap_gains(layout: Layout, reference, obj, spread: float = 0.35) -> np.ndarray:
    """Multiple Direction Amplitude Panning (Pulkki 1999): K virtual VBAP vectors across an arc."""
    spread = float(np.clip(spread, 0.0, 1.0))
    if spread <= 1e-4:
        return vbap_gains(layout, reference, obj)
    ref = np.asarray(reference, dtype=float)
    mains, az = _sorted_mains(layout, ref)
    v = np.asarray(obj, dtype=float) - ref
    dist = float(np.linalg.norm(v))
    horiz = float(np.hypot(v[0], v[1]))
    target = math.atan2(v[0], v[1]) if horiz > 1e-6 else 0.0

    half_arc = spread * (math.pi * 0.5)
    gains = np.zeros(len(layout.names))
    for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
        gains += _vbap_unit(mains, az, target + k * half_arc, len(layout.names))
    norm = float(np.linalg.norm(gains))
    if norm > 1e-9:
        gains /= norm
    distance_gain = float(np.clip(REF_M / max(dist, 0.05), *GAIN_RANGE))
    return gains * distance_gain


_ALLRAD_M = 16
_ALLRAD_PHI = np.linspace(0.0, 2 * math.pi, _ALLRAD_M, endpoint=False)
# 2nd-order 2D Ambisonic basis at M virtual speakers: [1/sqrt(2), cos, sin, cos2, sin2]
_ALLRAD_B = np.column_stack([
    np.full(_ALLRAD_M, 1.0 / math.sqrt(2)),
    np.cos(_ALLRAD_PHI), np.sin(_ALLRAD_PHI),
    np.cos(2 * _ALLRAD_PHI), np.sin(2 * _ALLRAD_PHI),
])
# Max-rE weights for 2D order N=2: a_m = cos(m * pi / (2*(N+1)))
_MAX_RE_W = np.array([1.0, math.cos(math.pi / 6), math.cos(math.pi / 6),
                      math.cos(math.pi / 3), math.cos(math.pi / 3)])


def _allrad_vbap_matrix(mains: np.ndarray, az: np.ndarray, n_spk: int) -> np.ndarray:
    """(M, n_spk) VBAP mapping from the uniform virtual ring to the physical speakers."""
    return np.array([_vbap_unit(mains, az, float(phi), n_spk) for phi in _ALLRAD_PHI])


def allrad_gains(layout: Layout, reference, obj, spread: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """AllRAD-inspired dual-band gains: ``(g_low_basic, g_high_weighted)``.

    Encodes the object into 2nd-order 2D Ambisonics, decodes onto a uniform 16-speaker
    virtual ring (signed basic low band, clipped max-rE-weighted high band), and pans
    the virtual ring onto the actual irregular 5.1 layout via VBAP. Clipping and
    normalization mean exact theoretical rV/rE properties are not guaranteed.
    """
    spread = float(np.clip(spread, 0.0, 1.0))
    ref = np.asarray(reference, dtype=float)
    mains, az = _sorted_mains(layout, ref)
    v = np.asarray(obj, dtype=float) - ref
    dist = float(np.linalg.norm(v))
    horiz = float(np.hypot(v[0], v[1]))
    target = math.atan2(v[0], v[1]) if horiz > 1e-6 else 0.0
    distance_gain = float(np.clip(REF_M / max(dist, 0.05), *GAIN_RANGE))

    # VBAP matrix for the M virtual speakers -> physical speakers
    vbap_mat = _allrad_vbap_matrix(mains, az, len(layout.names))
    enc = np.array([1.0 / math.sqrt(2), math.cos(target), math.sin(target),
                    math.cos(2 * target), math.sin(2 * target)])
    # Optional order-taper from spread: higher spread softens order-2 sharpness
    order_taper = np.array([1.0, 1.0 - 0.35 * spread, 1.0 - 0.35 * spread,
                            1.0 - 0.85 * spread, 1.0 - 0.85 * spread])

    w_low = (_ALLRAD_B @ (enc * order_taper)) / _ALLRAD_M
    w_high = (_ALLRAD_B @ (enc * _MAX_RE_W * order_taper)) / _ALLRAD_M
    # Clip high-band negative lobes; normalize after mapping. Keep low band signed.
    w_high = np.clip(w_high, 0.0, None)

    g_low = w_low @ vbap_mat
    g_high = w_high @ vbap_mat
    for g in (g_low, g_high):
        n = float(np.linalg.norm(g))
        if n > 1e-9:
            g *= distance_gain / n
    return g_low, g_high


def spatial_gains(layout: Layout, reference, obj, spread: float = 0.0) -> np.ndarray:
    """Per-speaker gains with configurable ``spread`` (0 = sharp VBAP, >0 = all-speaker DBAP)."""
    spread = float(np.clip(spread, 0.0, 1.0))
    sharp = vbap_gains(layout, reference, obj)
    if spread <= 1e-4:
        return sharp

    ref = np.asarray(reference, dtype=float)
    mains = np.where(~layout.lfe)[0]
    if len(mains) == 0:
        return sharp

    v = np.asarray(obj, dtype=float) - ref
    dist = float(np.linalg.norm(v))
    horiz = float(np.hypot(v[0], v[1]))
    target = math.atan2(v[0], v[1]) if horiz > 1e-6 else 0.0
    az = np.array([math.atan2(*(layout.positions[i][:2] - ref[:2])) for i in mains])
    # Angular difference wrapped to [-pi, pi]
    diff = (az - target + math.pi) % (2 * math.pi) - math.pi
    # Raised-cosine / Gaussian-like weighting over all mains; exponent shrinks as spread grows
    sigma = 0.35 + 1.8 * spread
    w = np.exp(-0.5 * (diff / sigma) ** 2)
    w /= max(float(np.linalg.norm(w)), 1e-9)

    wide = np.zeros(len(layout.names))
    wide[mains] = w * float(np.clip(REF_M / max(dist, 0.05), *GAIN_RANGE))

    # Smoothly crossfade between sharp VBAP and all-speaker distribution (power-preserving)
    g = (1.0 - spread) * sharp + spread * wide
    norm_s = float(np.linalg.norm(sharp))
    norm_g = float(np.linalg.norm(g))
    if norm_g > 1e-9 and norm_s > 1e-9:
        g *= norm_s / norm_g
    return g


def elevation_deg(reference, obj) -> float:
    """Elevation angle in degrees [-90, 90] of ``obj`` relative to ``reference``."""
    v = np.asarray(obj, dtype=float) - np.asarray(reference, dtype=float)
    horiz = float(np.hypot(v[0], v[1]))
    return math.degrees(math.atan2(float(v[2]), max(horiz, 1e-6)))


def object_delays(layout: Layout, reference, obj, max_haas_s: float = 0.0015) -> np.ndarray:
    """Precedence (Haas) micro-delays (seconds, layout order) reinforcing object direction.

    Speakers aligned with the object's direction fire first (0 s); opposite speakers
    lag by up to ``max_haas_s`` (default 1.5 ms). This optional effect can change
    coloration and localization; it is not an acoustic propagation model.
    """
    ref = np.asarray(reference, dtype=float)
    v = np.asarray(obj, dtype=float)[:2] - ref[:2]
    horiz = float(np.hypot(*v))
    delays = np.zeros(len(layout.names))
    if horiz <= 1e-6 or max_haas_s <= 0:
        return delays
    u_obj = v / horiz
    mains = np.where(~layout.lfe)[0]
    if len(mains) == 0:
        return delays
    for i in mains:
        sv = layout.positions[i][:2] - ref[:2]
        sh = max(float(np.hypot(*sv)), 1e-6)
        cos = float(np.clip(np.dot(sv / sh, u_obj), -1.0, 1.0))
        delays[i] = max_haas_s * 0.5 * (1.0 - cos)
    delays[mains] -= delays[mains].min()
    return delays


def scene_matrices(layout: Layout, reference, virtual_positions: np.ndarray,
                   pan_mode: str = "allrad", spread: float = 0.35) -> tuple[np.ndarray | None, np.ndarray]:
    """Unit-norm (n_mains, n_mains) panning matrices mapping virtual main speakers onto
    the physical mains as heard from ``reference``.

    Returns ``(M_low, M_high)`` where ``M_low`` is ``None`` unless ``pan_mode == 'allrad'``.
    Row ``r`` contains the physical main speaker gains for virtual main ``r`` (ordered by
    ``np.where(~layout.lfe)[0]``).
    """
    ref = np.asarray(reference, dtype=float)
    mains_idx = np.where(~layout.lfe)[0]
    n_m = len(mains_idx)
    if n_m == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return (empty, empty) if pan_mode == "allrad" else (None, empty)

    spread = float(np.clip(spread, 0.0, 1.0))
    n_spk = len(layout.names)
    sorted_m, sorted_az = _sorted_mains(layout, ref)
    vpos = np.asarray(virtual_positions, dtype=float)
    vecs = vpos[:, :2] - ref[:2]
    horiz = np.hypot(vecs[:, 0], vecs[:, 1])
    targets = np.where(horiz > 1e-6, np.arctan2(vecs[:, 0], vecs[:, 1]), 0.0)

    if pan_mode == "allrad":
        vbap_mat = _allrad_vbap_matrix(sorted_m, sorted_az, n_spk)[:, mains_idx]  # (16, n_m)
        order_taper = np.array([1.0, 1.0 - 0.35 * spread, 1.0 - 0.35 * spread,
                                1.0 - 0.85 * spread, 1.0 - 0.85 * spread])
        enc = np.column_stack([
            np.full(n_m, 1.0 / math.sqrt(2)),
            np.cos(targets), np.sin(targets),
            np.cos(2 * targets), np.sin(2 * targets),
        ])
        w_low = ((enc * order_taper) @ _ALLRAD_B.T) / _ALLRAD_M
        w_high = np.clip(((enc * (_MAX_RE_W * order_taper)) @ _ALLRAD_B.T) / _ALLRAD_M, 0.0, None)
        m_low = w_low @ vbap_mat
        m_high = w_high @ vbap_mat
        for mat in (m_low, m_high):
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-9
            mat[valid] /= norms[valid]
        return m_low.astype(np.float32), m_high.astype(np.float32)

    m_high = np.zeros((n_m, n_m), dtype=np.float64)
    if pan_mode == "vbap" or (pan_mode in ("mdap", "dbap") and spread <= 1e-4):
        for r, tgt in enumerate(targets):
            m_high[r] = _vbap_unit(sorted_m, sorted_az, float(tgt), n_spk)[mains_idx]
    elif pan_mode == "mdap":
        half_arc = spread * (math.pi * 0.5)
        for r, tgt in enumerate(targets):
            g = np.zeros(n_spk)
            for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
                g += _vbap_unit(sorted_m, sorted_az, float(tgt) + k * half_arc, n_spk)
            gm = g[mains_idx]
            norm = float(np.linalg.norm(gm))
            m_high[r] = gm / norm if norm > 1e-9 else gm
    else:  # dbap
        az_mains = np.array([math.atan2(*(layout.positions[i][:2] - ref[:2])) for i in mains_idx])
        sigma = 0.35 + 1.8 * spread
        for r, tgt in enumerate(targets):
            sharp = _vbap_unit(sorted_m, sorted_az, float(tgt), n_spk)[mains_idx]
            diff = (az_mains - float(tgt) + math.pi) % (2 * math.pi) - math.pi
            w = np.exp(-0.5 * (diff / sigma) ** 2)
            w /= max(float(np.linalg.norm(w)), 1e-9)
            g = (1.0 - spread) * sharp + spread * w
            norm = float(np.linalg.norm(g))
            m_high[r] = g / norm if norm > 1e-9 else g
    return None, m_high.astype(np.float32)


class SceneSteerer:
    """Click-free multichannel spatial scene steerer (AllRAD / MDAP / DBAP / VBAP + Room 3D + Haas).

    Applies the same spatial DSP pipeline as ObjectSource to any multichannel source
    (file, live input, phantom front, center, surround): re-pans the virtual 5.1 stage
    onto the physical speakers as the listener moves and turns their head.
    """

    def __init__(self, sample_rate: int, n_mains: int = 5, channels: int = 6):
        from .delay import DelayBank
        from .filters import DualBandCrossover, EarlyReflections

        self.fs = sample_rate
        self.channels = channels
        self.n_mains = n_mains
        self.xover = DualBandCrossover(sample_rate, 700.0, channels=max(1, n_mains))
        self.delays = DelayBank(channels, 0.01, sample_rate)
        self.early = EarlyReflections(sample_rate)
        self._m_high: np.ndarray | None = None
        self._m_low: np.ndarray | None = None

    def reset(self) -> None:
        self.xover.reset()
        self.early.reset()
        self.delays.set_target(np.zeros(self.channels))
        self.delays.jump()
        self._m_high = None
        self._m_low = None

    def _ensure_mains(self, n_mains: int) -> None:
        if n_mains != self.n_mains:
            from .filters import DualBandCrossover

            self.n_mains = n_mains
            self.xover = DualBandCrossover(self.fs, 700.0, channels=max(1, n_mains))
            self._m_high = None
            self._m_low = None

    def process(self, x: np.ndarray, mains_ch: np.ndarray,
                m_high: np.ndarray, m_low: np.ndarray | None = None,
                delays_s: np.ndarray | None = None, room_mix: float = 0.0) -> np.ndarray:
        """Steer 6-channel block ``x`` through smoothed panning matrices, Haas delays, and early reflections."""
        n = len(x)
        n_m = len(mains_ch)
        if n_m == 0:
            return x
        self._ensure_mains(n_m)
        x_m = x[:, mains_ch]
        low, high = self.xover.split(x_m)

        if self._m_high is None or self._m_high.shape != m_high.shape:
            self._m_high = m_high.copy()
            self._m_low = m_low.copy() if m_low is not None else m_high.copy()

        ramp = np.arange(1, n + 1, dtype=np.float32)[:, None] / n
        if m_low is not None:
            prev_low = self._m_low if self._m_low is not None else self._m_high
            out_low = (low @ prev_low) * (1.0 - ramp) + (low @ m_low) * ramp
            out_high = (high @ self._m_high) * (1.0 - ramp) + (high @ m_high) * ramp
            y_m = out_low + out_high
            self._m_low = m_low.copy()
        else:
            y_m = (x_m @ self._m_high) * (1.0 - ramp) + (x_m @ m_high) * ramp
            self._m_low = m_high.copy()
        self._m_high = m_high.copy()

        y = x.copy()
        y[:, mains_ch] = y_m.astype(np.float32)

        if delays_s is not None:
            self.delays.set_target(delays_s)
        else:
            self.delays.set_target(np.zeros(self.channels))
        if delays_s is not None or np.any(self.delays.current > 1e-6):
            y = self.delays.process(y, 0.002)

        mono = (x_m.sum(axis=1) / math.sqrt(n_m)).astype(np.float32)
        y = y + self.early.process(mono, room_mix)
        return y
