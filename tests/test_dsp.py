import math

import numpy as np
import pytest

from dsp.delay import BASE, DelayBank
from dsp.engine import SteeringEngine
from dsp.filters import ShelfBank
from dsp.geometry import Layout, clamp_listener, steering
from dsp.listener import ListenerFilter, OneEuro

FS = 48000
C = 343.0
SPEAKERS = [
    {"name": "FL", "channel": 0, "azimuth_deg": -30, "distance_m": 2.0, "height_m": 0.0},
    {"name": "FR", "channel": 1, "azimuth_deg": 30, "distance_m": 2.0, "height_m": 0.0},
    {"name": "FC", "channel": 2, "azimuth_deg": 0, "distance_m": 2.2, "height_m": 0.0},
    {"name": "LFE", "channel": 3, "azimuth_deg": 20, "distance_m": 2.2, "height_m": -0.8, "lfe": True},
    {"name": "SL", "channel": 4, "azimuth_deg": -110, "distance_m": 1.5, "height_m": 0.0},
    {"name": "SR", "channel": 5, "azimuth_deg": 110, "distance_m": 1.8, "height_m": 0.0},
]
DCFG = {"slew": 0.002, "offaxis_eq": False, "max_delay_s": 0.04}


def arrivals(engine, listener, n=FS // 2):
    """Play one (smooth, band-limited) pulse on every channel, propagate it through the
    air to ``listener``: returns (arrival time in samples, amplitude) per speaker."""
    t = np.arange(n)
    pulse = np.exp(-0.5 * ((t - 200) / 4.0) ** 2).astype(np.float32)
    x = np.repeat(pulse[:, None], 6, axis=1)
    y = np.concatenate([engine.process(x[i:i + 128]) for i in range(0, n, 128)])
    out = []
    for i, ch in enumerate(engine.layout.channels):
        d = np.linalg.norm(np.asarray(listener) - engine.layout.positions[i])
        sig = y[:, ch]
        centroid = float((t * sig).sum() / sig.sum())  # sub-sample pulse position
        out.append((centroid + d / C * FS, float(sig.sum()) / d))
    return np.array(out)


def settled_engine(listener, mode="tracking"):
    eng = SteeringEngine(SPEAKERS, FS, DCFG, C)
    eng.set_mode(mode)
    eng.set_listener(listener)
    eng._update_targets()
    eng.delays.jump()
    eng.gain = eng._target_gain.copy()
    return eng


@pytest.mark.parametrize("listener", [(0, 0, 0), (0.3, 0, 0), (-0.4, 0.3, 0.1), (0.2, -0.5, 0)])
def test_sound_from_all_speakers_arrives_together_and_equally_loud(listener):
    eng = settled_engine(listener)
    arr = arrivals(eng, listener)
    t, amp = arr[:, 0], arr[:, 1]
    assert t.max() - t.min() < 0.05  # samples (1 us): all channels aligned at the listener: all channels aligned at the listener
    mains = ~eng.layout.lfe
    assert 20 * np.log10(amp[mains].max() / amp[mains].min()) < 0.1  # dB


def test_without_steering_an_offset_listener_is_misaligned():
    listener = (0.3, 0, 0)
    t = arrivals(settled_engine(listener, "bypass"), listener)[:, 0]
    assert t.max() - t.min() > 10  # samples


def test_arrival_time_is_constant_while_the_listener_moves():
    # fixed reference distance: no Doppler for the listener
    a = arrivals(settled_engine((0, 0, 0)), (0, 0, 0))[:, 0].mean()
    b = arrivals(settled_engine((0.5, 0.4, 0)), (0.5, 0.4, 0))[:, 0].mean()
    assert abs(a - b) < 0.05


def test_fractional_delay_is_accurate():
    bank = DelayBank(1, 0.01, FS)
    bank.set_target(np.array([10.37 / FS]))
    bank.jump()
    f = 1000.0
    t = np.arange(4096)
    y = bank.process(np.sin(2 * math.pi * f * t / FS)[:, None].astype(np.float32), 0.002)[:, 0]
    expected = np.sin(2 * math.pi * f * (t - 10.37 - BASE) / FS)
    assert np.abs(y[200:] - expected[200:]).max() < 1e-3


def test_delay_change_is_slew_limited_and_click_free():
    bank = DelayBank(1, 0.02, FS)
    bank.set_target(np.array([0.010]))  # 10 ms jump requested
    x = np.sin(2 * math.pi * 440 * np.arange(FS) / FS).astype(np.float32)[:, None]
    y = np.concatenate([bank.process(x[i:i + 128], 0.002) for i in range(0, FS, 128)])[:, 0]
    assert bank.current_s[0] == pytest.approx(0.002, rel=0.01)  # 1 s at 0.002 s/s
    # no discontinuities: sample-to-sample change stays within a 440 Hz sine's slope
    assert np.abs(np.diff(y)).max() < 2 * math.pi * 440 / FS * 1.01


def test_level_compensation_never_boosts():
    st = steering(Layout.from_config(SPEAKERS), (0.4, 0.2, 0))
    assert (st.gain_db <= 1e-9).all()


def test_offaxis_shelf_grows_with_angle():
    lay = Layout.from_config(SPEAKERS)
    on = steering(lay, (0, 0, 0), offaxis_max_db=3.0)
    off = steering(lay, (0.6, 0, 0), offaxis_max_db=3.0)
    assert np.allclose(on.shelf_db, 0, atol=1e-6)
    assert off.shelf_db.max() > 1.0 and off.shelf_db.max() <= 3.0
    assert off.shelf_db[lay.lfe].max() == 0


def test_shelf_boosts_treble_only():
    bank = ShelfBank(1, 3000, FS)
    t = np.arange(FS // 4)

    def gain(f):
        x = np.sin(2 * math.pi * f * t / FS).astype(np.float32)[:, None]
        bank.process(x[:512], np.array([6.0]))  # settle the gain ramp
        y = bank.process(x, np.array([6.0]))
        return 20 * np.log10(y[2000:].std() / x[2000:].std())

    assert abs(gain(100)) < 0.3
    assert gain(15000) > 5.0


def test_listener_clamped_to_max_offset():
    p = clamp_listener((3.0, 4.0, 0.0), 1.5)
    assert np.hypot(p[0], p[1]) == pytest.approx(1.5)


def test_one_euro_smooths_jitter_and_follows_moves():
    rng = np.random.default_rng(0)
    f = OneEuro(0.5, 2.0)
    still = [f(np.array([0.0, 0.0, 0.0]) + rng.normal(0, 0.02, 3), i / 10) for i in range(100)]
    assert np.std([p[0] for p in still[20:]]) < 0.01  # 2 cm jitter -> < 1 cm
    for i in range(100, 130):  # move 1 m/s for 0.3 s
        p = f(np.array([(i - 100) / 10 * 1.0, 0, 0]), i / 10)
    assert p[0] > 2.0  # follows (2.9 m), lag < 1 m


def test_listener_filter_predicts_and_holds_when_lost():
    from interface.bridge import ListenerMessage

    lf = ListenerFilter(0.5, 2.0, predict=True, max_predict_s=0.1)
    for i in range(30):
        lf.update(ListenerMessage(i + 1, i / 30, True, i / 30 * 0.5, 0, 0, 0, 0.9))  # 0.5 m/s to the right
    t_last = 29 / 30
    assert lf.position(t_last + 0.05)[0] > lf.position(t_last)[0]
    lf.update(ListenerMessage(31, t_last + 0.03, False, 0.5, 0, 0, 0, 0.0))
    assert lf.position(t_last + 0.1)[0] == pytest.approx(lf.filter.x[0])


def test_control_roundtrip():
    from dsp.control import ControlServer, DspClient

    class FakePlayer:
        def __init__(self):
            self.kw = {}

        def status(self):
            return {"mode": self.kw.get("mode", "static")}

        def set(self, **kw):
            self.kw.update(kw)

    server = ControlServer(FakePlayer(), port=0)
    client = DspClient(port=server.sock.getsockname()[1], timeout=1.0)
    try:
        assert client.request("status")["mode"] == "static"
        assert client.request("set", mode="tracking")["mode"] == "tracking"
        assert client.request("bogus")["ok"] is False
    finally:
        client.close()
        server.close()
    assert DspClient(port=1, timeout=0.1).request("status") is None


def _phantom_lag(mode, listener):
    """Interaural lag (samples, + = right ear first) of the FL+FR phantom center,
    virtual surround after the engine."""
    from dsp.sources import TestSignal
    from dsp.virtual import VirtualSurround

    eng = settled_engine(listener, mode)
    virt = VirtualSurround(eng.layout, FS)
    src = TestSignal("front", FS)
    out = np.concatenate([virt.process(eng.process(src.read(128)), listener) for _ in range(FS // 128)])
    left, right = out[FS // 4:, 0], out[FS // 4:, 1]
    lags = np.arange(-40, 41)
    xc = [np.dot(left[50:-50], np.roll(right, k)[50:-50]) for k in lags]
    return int(lags[int(np.argmax(xc))])  # roll(right, k) matches left: right leads by k


def test_virtual_surround_off_center_pulls_image_and_follow_recenters():
    from dsp.virtual import EAR_M

    listener = (0.4, 0.0, 0.0)  # 40 cm right: FR is nearer
    assert abs(_phantom_lag("static", (0, 0, 0))) <= 1       # at the seat: centered
    pulled = _phantom_lag("static", listener)
    assert pulled > 5                                         # off-center: right ear first (image pulled into FR)
    # Follow: aligned at the head, the phantom sits midway between FL and FR as seen from
    # the new spot (they are no longer symmetric: -39 / +19 deg -> about -10 deg)
    lay = Layout.from_config(SPEAKERS)
    az = [math.atan2(*(lay.positions[i][:2] - np.array(listener[:2]))) for i in (0, 1)]
    t = np.mean(az)
    expected = math.copysign(EAR_M * (abs(t) + math.sin(abs(t))), t) / C * FS  # Woodworth ITD
    follow = _phantom_lag("tracking", listener)
    assert abs(follow - expected) <= 1.5
    assert abs(pulled - expected) > 8


def test_virtual_itd_matches_a_real_head():
    from dsp.virtual import VirtualSurround

    side = Layout.from_config([{"name": "X", "channel": 0, "azimuth_deg": 90, "distance_m": 2.0, "height_m": 0}])
    d, _, shelf = VirtualSurround(side, FS)._targets((0, 0, 0))
    assert (d[0] - d[1]) * 1000 == pytest.approx(0.66, abs=0.03)  # ms, right ear first
    assert shelf[0] < -9 and shelf[1] == 0  # shadow at the far (left) ear only


def test_virtual_speaker_directivity_cancels_the_engine_offaxis_eq():
    from dsp.virtual import REAR_DB, VirtualSurround

    lay = Layout.from_config(SPEAKERS)
    listener = (0.5, 0.2, 0.0)
    eq = steering(lay, listener, offaxis_max_db=3.0).shelf_db
    _, _, shelf = VirtualSurround(lay, FS, offaxis_db=3.0)._targets(listener)
    head_avg = (shelf[0::2] + shelf[1::2]) / 2  # remove the head shadow (it differs per ear)
    shadow_avg = []
    for i in range(len(lay.names)):
        v = lay.positions[i] - np.array(listener)
        side = v[0] / np.linalg.norm(v[:2])
        front = v[1] / np.linalg.norm(v[:2])
        rear = REAR_DB * max(0.0, -front) if not lay.lfe[i] else 0.0
        shadow_avg.append(-10.0 * math.sin(math.asin(min(abs(side), 1))) / 2 + rear)
    directivity = head_avg[lay.channels] - np.array(shadow_avg)
    assert np.allclose(directivity + eq, 0, atol=0.01)  # EQ boost == simulated treble loss


def test_vbap_puts_the_object_on_the_right_speakers():
    from dsp.panner import vbap_gains

    lay = Layout.from_config(SPEAKERS)
    names = lay.names
    g = vbap_gains(lay, (0, 0, 0), lay.positions[names.index("FR")] * 0.75)  # at FR, 1.5 m
    assert g[names.index("FR")] == pytest.approx(1.0, abs=1e-6)
    assert np.count_nonzero(g) == 1
    g = vbap_gains(lay, (0, 0, 0), (-2.0, 0.0, 0.0))  # hard left: between FL and SL
    assert g[names.index("FL")] > 0 and g[names.index("SL")] > 0
    assert g[names.index("FR")] == g[names.index("SR")] == g[names.index("LFE")] == 0
    g = vbap_gains(lay, (0, 0, 0), (0.0, -1.5, 0.0))  # behind: SL + SR equally
    assert g[names.index("SL")] == pytest.approx(g[names.index("SR")], rel=0.05)


def test_object_keeps_its_direction_when_the_listener_moves():
    from dsp.panner import vbap_gains

    lay = Layout.from_config(SPEAKERS)
    obj = lay.positions[lay.names.index("FL")] * 0.75  # straight at FL from the seat
    moved = vbap_gains(lay, (0.5, 0, 0), obj)          # 0.5 m right: FL is no longer exactly there
    # the energy vector of the pan points at the object as seen from the new spot
    dirs = np.array([math.atan2(*(p[:2] - np.array([0.5, 0]))) for p in lay.positions])
    e = np.array([(moved ** 2 * np.sin(dirs)).sum(), (moved ** 2 * np.cos(dirs)).sum()])
    want = math.atan2(*(obj[:2] - np.array([0.5, 0])))
    assert math.atan2(*e) == pytest.approx(want, abs=math.radians(8))


def test_virtual_head_turn_tells_front_from_back():
    from dsp.virtual import VirtualSurround

    lay = Layout.from_config([
        {"name": "F", "channel": 0, "azimuth_deg": 0, "distance_m": 2.0, "height_m": 0},
        {"name": "B", "channel": 1, "azimuth_deg": 180, "distance_m": 2.0, "height_m": 0}])
    v = VirtualSurround(lay, FS, channels=2, offaxis_db=0.0)

    def itd(yaw):  # + = right ear first, per speaker
        d, _, _ = v._targets((0, 0, 0), yaw)
        return [(d[2 * c] - d[2 * c + 1]) * 1e6 for c in (0, 1)]

    front, back = itd(0)
    assert abs(front) < 1 and abs(back) < 1  # head still: identical cues (cone of confusion)
    front, back = itd(20)                    # turn right: front moves left, back moves right
    assert front < -50 and back > 50


def test_virtual_rear_sources_are_duller():
    from dsp.virtual import REAR_DB, VirtualSurround

    lay = Layout.from_config([
        {"name": "F", "channel": 0, "azimuth_deg": 0, "distance_m": 2.0, "height_m": 0},
        {"name": "B", "channel": 1, "azimuth_deg": 180, "distance_m": 2.0, "height_m": 0}])
    _, _, shelf = VirtualSurround(lay, FS, channels=2, offaxis_db=0.0)._targets((0, 0, 0))
    assert shelf[0] == shelf[1] == 0                       # front: no cut
    assert shelf[2] == pytest.approx(REAR_DB) and shelf[3] == pytest.approx(REAR_DB)  # behind: both ears


def test_follow_carries_the_object_with_the_listener():
    from types import SimpleNamespace

    from dsp.panner import vbap_gains
    from dsp.player import Player

    lay = Layout.from_config(SPEAKERS)
    placed = np.array([0.0, 1.5, 0.0])  # 1.5 m ahead of the seat
    you = np.array([0.6, -0.3, 0.0])

    def heard(mode, yaw=0.0, obj=placed):
        stub = SimpleNamespace(engine=SimpleNamespace(mode=mode, listener=you, layout=lay), object_pos=obj,
                               head_yaw_deg=yaw)
        return Player.object_heard(stub)

    # Follow: same offset from you as from the seat -> straight ahead of you, same distance
    assert np.allclose(heard("tracking"), you + placed)
    g = vbap_gains(lay, you, heard("tracking"))
    dirs = np.array([math.atan2(*(p[:2] - you[:2])) for p in lay.positions])
    e = np.array([(g ** 2 * np.sin(dirs)).sum(), (g ** 2 * np.cos(dirs)).sum()])
    assert math.atan2(*e) == pytest.approx(0.0, abs=math.radians(8))
    # Static / Bypass: the object stays where it was placed
    assert np.allclose(heard("static"), placed) and np.allclose(heard("bypass"), placed)

    # ... and turns with the head: placed ahead stays in front of the face
    turned = heard("tracking", yaw=90.0)          # turned right: "ahead" is now room +x
    assert np.allclose(turned, you + [1.5, 0, 0], atol=1e-9)
    right = heard("tracking", yaw=90.0, obj=np.array([1.0, 0.0, 0.2]))  # placed to the right
    assert np.allclose(right, you + [0, -1.0, 0.2], atol=1e-9)       # -> behind in the room
    assert np.allclose(heard("static", yaw=90.0), placed)            # Static ignores the head


def test_spatial_gains_spread_activates_all_mains():
    from dsp.panner import spatial_gains, vbap_gains

    lay = Layout.from_config(SPEAKERS)
    obj = (0.4, 1.4, 0.0)
    g0 = spatial_gains(lay, (0, 0, 0), obj, spread=0.0)
    assert np.allclose(g0, vbap_gains(lay, (0, 0, 0), obj))
    assert (g0 > 1e-6).sum() <= 2

    g_wide = spatial_gains(lay, (0, 0, 0), obj, spread=0.5)
    mains = ~lay.lfe
    assert (g_wide[mains] > 1e-4).all()  # all 5 mains active
    assert g_wide[lay.lfe].max() == 0.0
    assert np.linalg.norm(g_wide) == pytest.approx(np.linalg.norm(g0), rel=1e-5)


def test_bass_manager_routes_lows_to_lfe_only():
    from dsp.filters import BassManager

    bm = BassManager(FS, crossover_hz=80.0)
    t = np.arange(FS // 2)
    low = np.sin(2 * math.pi * 40.0 * t / FS).astype(np.float32)
    high = np.sin(2 * math.pi * 1000.0 * t / FS).astype(np.float32)

    x_low = np.zeros((len(t), 6), np.float32)
    x_low[:, 0] = low
    y_low = bm.process(x_low)
    assert y_low[4000:, 3].std() > 0.2  # 40 Hz reaches LFE

    bm.reset()
    x_high = np.zeros((len(t), 6), np.float32)
    x_high[:, 0] = high
    y_high = bm.process(x_high)
    assert y_high[4000:, 3].std() < 0.01  # 1 kHz rejected from LFE


def test_upmixer_populates_all_mains_for_stereo():
    from dsp.filters import Upmixer

    up = Upmixer(FS)
    t = np.arange(4096)
    x = np.zeros((len(t), 6), np.float32)
    x[:, 0] = np.sin(2 * math.pi * 300 * t / FS)
    x[:, 1] = np.sin(2 * math.pi * 500 * t / FS)

    y_off = up.process(x, in_channels=2, mode="off")
    assert np.allclose(y_off[:, [2, 4, 5]], 0.0)

    y_sur = up.process(x, in_channels=2, mode="surround")
    for ch in (0, 1, 2, 4, 5):
        assert y_sur[1000:, ch].std() > 0.05


def test_speaker_test_signal_isolates_single_channel():
    from dsp.sources import NAMES, TestSignal

    src = TestSignal("speaker", FS, speaker="SR")
    y = src.read(2048)
    sr = NAMES.index("SR")
    assert y[:, sr].std() > 0.05
    others = [i for i in range(6) if i != sr]
    assert np.allclose(y[:, others], 0.0)


def test_file_source_pause_and_seek(tmp_path):
    import soundfile as sf
    from dsp.sources import FileSource

    p = tmp_path / "tone.wav"
    data = np.sin(2 * math.pi * 440 * np.arange(FS * 2) / FS).astype(np.float32)[:, None]
    sf.write(p, data, FS)
    src = FileSource(p, loop=True)
    try:
        assert src.duration_s == pytest.approx(2.0, abs=0.02)
        src.paused = True
        assert np.allclose(src.read(512), 0.0)
        src.paused = False
        src.seek(1.0)
        assert src.info()["position_s"] == pytest.approx(1.0, abs=0.05)
    finally:
        src.close()


def test_3d_distance_elevation_and_haas_delays():
    from dsp.panner import elevation_deg, object_delays, vbap_gains

    lay = Layout.from_config(SPEAKERS)
    g_ear = vbap_gains(lay, (0, 0, 0), (0.0, 1.5, 0.0))
    g_high = vbap_gains(lay, (0, 0, 0), (0.0, 1.5, 1.5))
    assert np.linalg.norm(g_high) < np.linalg.norm(g_ear)  # 3D distance attenuation

    assert elevation_deg((0, 0, 0), (0, 1.5, 1.5)) == pytest.approx(45.0, abs=0.1)
    assert elevation_deg((0, 0, 0), (0, 1.5, -1.5)) == pytest.approx(-45.0, abs=0.1)

    d = object_delays(lay, (0, 0, 0), (0.0, 1.5, 0.0), max_haas_s=0.0015)
    mains = ~lay.lfe
    assert d[mains].min() == pytest.approx(0.0)
    assert d[mains][lay.names.index("FC")] == pytest.approx(0.0)  # front center fires first
    assert d[mains][lay.names.index("SL")] > 0.001  # rear surrounds lag


def test_spatial_cue_filter_and_early_reflections():
    from dsp.filters import EarlyReflections, SpatialCueFilter

    t = np.arange(FS // 4)
    hi = np.sin(2 * math.pi * 10000.0 * t / FS).astype(np.float32)

    f_up = SpatialCueFilter(FS)
    y_up = f_up.process(hi, distance_m=1.5, elev_deg=45.0)
    f_dn = SpatialCueFilter(FS)
    y_dn = f_dn.process(hi, distance_m=1.5, elev_deg=-45.0)
    assert y_up[2000:].std() > y_dn[2000:].std()  # +z brighter than -z

    f_far = SpatialCueFilter(FS)
    y_far = f_far.process(hi, distance_m=5.0, elev_deg=0.0)
    assert y_far[2000:].std() < y_up[2000:].std()  # air absorption

    er = EarlyReflections(FS)
    assert np.allclose(er.process(hi, mix=0.0), 0.0)
    bed = er.process(hi, mix=0.2)
    for ch in (0, 1, 2, 4, 5):
        assert bed[2000:, ch].std() > 0.005


def test_allrad_and_mdap_multichannel_panning():
    from dsp.panner import allrad_gains, mdap_gains

    lay = Layout.from_config(SPEAKERS)
    mains = ~lay.lfe
    obj = (0.3, 1.4, 0.0)

    g_low, g_high = allrad_gains(lay, (0, 0, 0), obj, spread=0.2)
    assert g_low[lay.lfe].max() == 0.0 and g_high[lay.lfe].max() == 0.0
    assert (np.abs(g_low[mains]) > 1e-4).sum() >= 3
    assert (g_high[mains] > 1e-4).sum() >= 3
    assert np.linalg.norm(g_low) == pytest.approx(np.linalg.norm(g_high), rel=1e-4)

    g_mdap = mdap_gains(lay, (0, 0, 0), obj, spread=0.5)
    assert (g_mdap[mains] > 1e-4).sum() >= 3
    assert g_mdap[lay.lfe].max() == 0.0


def test_dual_band_crossover_is_complementary():
    from dsp.filters import DualBandCrossover

    xover = DualBandCrossover(FS, 700.0)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(4096).astype(np.float32) * 0.2
    low, high = xover.split(x)
    assert np.allclose(low + high, x, atol=1e-6)


def test_upmixer_preserves_stereo_mirror_symmetry_and_input():
    from dsp.filters import Upmixer

    x = np.random.default_rng(10).normal(0, 0.1, (2048, 6)).astype(np.float32)
    x[:, 2:] = 0
    original = x.copy()
    swap = [1, 0, 2, 3, 5, 4]
    left = Upmixer(FS).process(x, 2)
    right = Upmixer(FS).process(x[:, swap], 2)
    assert np.array_equal(x, original)
    assert np.allclose(left[:, swap], right, atol=1e-7)


def _wait_for(predicate):
    import time

    deadline = time.monotonic() + 2
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("file reader did not reach expected state")
        time.sleep(0.005)


def test_file_end_tracks_audible_playhead_and_seek_replays(tmp_path):
    import soundfile as sf
    from dsp.sources import FileSource

    path = tmp_path / "short.wav"
    sf.write(path, np.full(1000, 0.2, np.float32), FS, subtype="FLOAT")
    src = FileSource(path, loop=False)
    try:
        _wait_for(lambda: src._eof)
        assert not src.info()["ended"]  # reader EOF is not playback EOF
        assert np.allclose(src.read(1000)[:, 2], 0.2)
        assert src.info()["ended"]
        src.seek(0)
        _wait_for(lambda: src._buffered == 1000)
        assert not src.info()["ended"]
        assert np.allclose(src.read(1000)[:, 2], 0.2)
        src.seek(src.duration_s)
        _wait_for(lambda: src.ended)
        assert src.position_frames == src.total_frames
    finally:
        src.close()


def test_disabling_loop_discards_prefetched_repeats(tmp_path):
    import soundfile as sf
    from dsp.sources import FileSource

    path = tmp_path / "loop.wav"
    sf.write(path, np.full(1000, 0.2, np.float32), FS, subtype="FLOAT")
    src = FileSource(path, loop=True)
    try:
        _wait_for(lambda: src._buffered >= FS)
        src.read(400)
        src.loop = False
        _wait_for(lambda: src._eof)
        y = src.read(1000)
        assert np.allclose(y[:600, 2], 0.2)
        assert np.allclose(y[600:], 0)
        assert src.ended
    finally:
        src.close()


@pytest.mark.parametrize("channels,frames", [(1, 0), (4, 100), (8, 100)])
def test_file_source_rejects_empty_and_ambiguous_layouts(tmp_path, channels, frames):
    import soundfile as sf
    from dsp.sources import FileSource

    path = tmp_path / "unsupported.wav"
    sf.write(path, np.zeros((frames, channels), np.float32), FS)
    with pytest.raises(ValueError, match="non-empty mono, stereo"):
        FileSource(path)


@pytest.mark.parametrize("upmix", ["off", "surround", "all"])
def test_mono_live_input_uses_center_mapping(upmix):
    from types import SimpleNamespace
    from dsp.player import Player
    from dsp.filters import Upmixer

    cfg = {"audio": {"sample_rate": FS, "block_size": 2048, "device": "test"},
           "speakers": SPEAKERS, "dsp": {**DCFG, "upmix": upmix, "bass_management": "off",
                                          "render": "speakers", "volume_db": 0}}
    player = Player(cfg)
    player.source.name = "input"
    player.engine.process = lambda x: x
    mono = np.full((2048, 1), 0.1, np.float32)
    canonical = np.zeros((2048, 6), np.float32)
    canonical[:, 2] = mono[:, 0]
    expected = Upmixer(FS).process(canonical, 1, upmix)
    output = np.empty_like(canonical)
    player._callback(mono, output, 2048, None,
                     SimpleNamespace(output_underflow=False, input_overflow=False))
    assert np.allclose(output, expected)


def test_reflection_bypass_does_not_replay_old_audio():
    from dsp.filters import EarlyReflections

    room = EarlyReflections(FS)
    room.process(np.ones(2048, np.float32), mix=0.2)
    assert np.allclose(room.process(np.zeros(FS, np.float32), mix=0), 0)
    assert np.max(np.abs(room.process(np.zeros(2048, np.float32), mix=0.2))) < 1e-8


def test_file_source_resamples_to_target_fs(tmp_path):
    import soundfile as sf
    from dsp.sources import FileSource

    src_fs = 44100
    f0 = 1000.0
    t = np.arange(src_fs) / src_fs
    path = tmp_path / "tone_44k.wav"
    sf.write(path, (0.3 * np.sin(2 * math.pi * f0 * t)).astype(np.float32)[:, None], src_fs, subtype="FLOAT")

    src = FileSource(path, loop=False, target_fs=FS)
    try:
        assert src.fs == FS
        assert src.info()["file_rate"] == src_fs
        assert src.duration_s == pytest.approx(1.0, abs=0.01)
        _wait_for(lambda: src._buffered >= 4096)
        y = src.read(4096)[:, 2]  # mono -> FC
        # Dominant frequency at target_fs=48000 must still be 1000 Hz (no pitch shift)
        freqs = np.fft.rfftfreq(len(y), 1.0 / FS)
        peak_hz = freqs[int(np.argmax(np.abs(np.fft.rfft(y))))]
        assert peak_hz == pytest.approx(f0, abs=20.0)
        src.seek(0.5)
        assert src.info()["position_s"] == pytest.approx(0.5, abs=0.05)
    finally:
        src.close()


def test_scene_matrices_identity_at_seat_and_rotates_with_head_yaw():
    from dsp.panner import PAN_MODES, scene_matrices

    lay = Layout.from_config(SPEAKERS)
    mains = ~lay.lfe
    pos = lay.positions[mains]

    # At seat with no rotation, VBAP is exact identity
    m_low, m_high = scene_matrices(lay, (0, 0, 0), pos, pan_mode="vbap", spread=0.0)
    assert m_low is None
    assert np.allclose(m_high, np.eye(len(pos)), atol=1e-6)

    # All pan modes produce unit-norm rows
    for mode in PAN_MODES:
        ml, mh = scene_matrices(lay, (0, 0, 0), pos, pan_mode=mode, spread=0.35)
        assert np.allclose(np.linalg.norm(mh, axis=1), 1.0, atol=1e-5)
        if mode == "allrad":
            assert ml is not None
            assert np.allclose(np.linalg.norm(ml, axis=1), 1.0, atol=1e-5)

    # Rotate virtual scene +30 deg right: virtual FC (0 deg) lands on physical FR (+30 deg)
    yaw = math.radians(30.0)
    c, s = math.cos(yaw), math.sin(yaw)
    rotated = np.column_stack([pos[:, 0] * c + pos[:, 1] * s, -pos[:, 0] * s + pos[:, 1] * c, pos[:, 2]])
    _, mh_rot = scene_matrices(lay, (0, 0, 0), rotated, pan_mode="vbap", spread=0.0)
    main_names = [n for n, is_lfe in zip(lay.names, lay.lfe) if not is_lfe]
    fc_idx, fr_idx = main_names.index("FC"), main_names.index("FR")
    assert mh_rot[fc_idx, fr_idx] == pytest.approx(1.0, abs=1e-5)


def test_file_source_follows_listener_position_and_head_yaw(tmp_path):
    from types import SimpleNamespace
    import soundfile as sf
    from dsp.player import Player

    path = tmp_path / "mono_44k.wav"
    t = np.arange(44100) / 44100
    sf.write(path, (0.3 * np.sin(2 * math.pi * 600 * t)).astype(np.float32)[:, None], 44100, subtype="FLOAT")

    cfg = {
        "audio": {"sample_rate": FS, "block_size": 128, "device": "test"},
        "speakers": SPEAKERS,
        "dsp": {**DCFG, "mode": "tracking", "upmix": "off", "bass_management": "off",
                "pan_mode": "vbap", "pan_spread": 0.0, "room_reverb": 0.0,
                "render": "speakers", "volume_db": 0.0},
    }
    player = Player(cfg)
    status = SimpleNamespace(output_underflow=False, input_overflow=False)
    try:
        player.set_source("file", str(path))
        assert player.source.fs == FS  # resampled to engine rate without restarting stream
        _wait_for(lambda: player.source._buffered >= 4096)

        # Turn head +30 deg right: virtual FC (0 deg) should steer onto physical FR (+30 deg, ch 1)
        player.engine.set_listener((0.0, 0.0, 0.0))
        player.head_yaw_deg = 30.0
        out = np.zeros((128, 6), np.float32)
        for _ in range(8):
            player._callback(out, 128, None, status)
        assert np.abs(out[:, 1]).max() > 0.1  # FR active
        assert np.abs(out[:, 2]).max() < 0.01  # FC silent

        # Static mode: stays on FC (ch 2), ignores head yaw
        player.engine.set_mode("static")
        for _ in range(8):
            player._callback(out, 128, None, status)
        assert np.abs(out[:, 2]).max() > 0.1
        assert np.abs(out[:, 1]).max() < 0.01
    finally:
        player.source.close()


def test_phantom_front_follows_head_yaw_in_tracking_mode():
    from types import SimpleNamespace
    from dsp.player import Player

    cfg = {
        "audio": {"sample_rate": FS, "block_size": 128, "device": "test"},
        "speakers": SPEAKERS,
        "dsp": {**DCFG, "mode": "tracking", "bass_management": "off",
                "pan_mode": "allrad", "pan_spread": 0.35, "room_reverb": 0.15,
                "render": "speakers", "volume_db": -6.0},
    }
    player = Player(cfg)
    player.set_source("front")
    status = SimpleNamespace(output_underflow=False, input_overflow=False)

    # Head turned +40 deg right: energy shifts rightward (FR + SR > FL + SL)
    player.engine.set_listener((0.0, 0.0, 0.0))
    player.head_yaw_deg = 40.0
    out = np.zeros((128, 6), np.float32)
    blocks = []
    for _ in range(16):
        player._callback(out, 128, None, status)
        blocks.append(out.copy())
    y = np.concatenate(blocks, axis=0)
    right_e = float(np.mean(y[:, 1] ** 2 + y[:, 5] ** 2))
    left_e = float(np.mean(y[:, 0] ** 2 + y[:, 4] ** 2))
    assert right_e > left_e * 1.5
    assert player.proc_ms < 10.0  # fast real-time callback


def test_clicks_excludes_auto_bass_management():
    from types import SimpleNamespace
    from dsp.player import Player

    cfg = {
        "audio": {"sample_rate": FS, "block_size": 128, "device": "test"},
        "speakers": SPEAKERS,
        "dsp": {**DCFG, "mode": "static", "bass_management": "auto",
                "render": "speakers", "volume_db": 0.0},
    }
    player = Player(cfg)
    player.set_source("clicks")
    out = np.zeros((128, 6), np.float32)
    status = SimpleNamespace(output_underflow=False, input_overflow=False)
    for _ in range(10):
        player._callback(out, 128, None, status)
        assert np.allclose(out[:, 3], 0.0)  # LFE stays clean for mic alignment clicks


def test_soft_limit_linear_below_threshold_and_bounded_above():
    from dsp.player import soft_limit

    x = np.array([-3.0, -1.1, -0.95, -0.89, -0.2, 0.0, 0.2, 0.89, 0.95, 1.1, 3.0], dtype=np.float32)
    out = np.empty_like(x)
    soft_limit(x, out)
    # Bit-exact linear below -1 dBFS (~0.89125)
    assert np.array_equal(out[3:8], x[3:8])
    # Bounded in [-1, 1] and smooth monotonic compression through the knee
    assert np.all(np.abs(out) <= 1.0)
    assert 0.89 < out[8] < out[9] < 1.0
    assert -1.0 < out[1] < out[2] < -0.89


def test_head_yaw_follow_toggle_controls_scene_rotation():
    from types import SimpleNamespace
    from dsp.player import Player
    from interface.bridge import ListenerMessage

    class StubRx:
        def __init__(self, msg):
            self.msg = msg

        def latest(self):
            return self.msg

    msg = ListenerMessage(seq=1, t=100.0, tracking=True, x=0.0, y=0.0, z=0.0, yaw_deg=45.0, confidence=0.95)
    cfg = {
        "audio": {"sample_rate": FS, "block_size": 128, "device": "test"},
        "speakers": SPEAKERS,
        "dsp": {**DCFG, "mode": "tracking", "head_yaw_follow": False, "render": "speakers"},
    }
    player = Player(cfg, receiver=StubRx(msg))
    for _ in range(100):
        player._track()
    assert abs(player.head_yaw_deg) < 1e-6  # world-locked when head_yaw_follow=False

    player.set(head_yaw_follow=True)
    for _ in range(200):
        player._track()
    assert player.head_yaw_deg == pytest.approx(45.0, abs=1.0)  # rotates when enabled
