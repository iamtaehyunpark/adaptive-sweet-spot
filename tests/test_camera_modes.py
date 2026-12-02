from vision.camera import setup_mode, widest_mode


def test_widest_prefers_full_sensor_4x3():
    modes = [(3840, 2160), (1920, 1440), (1920, 1080), (1280, 720), (640, 480)]
    assert widest_mode(modes) == (1920, 1440)


def test_widest_falls_back_to_largest_when_only_16x9():
    assert widest_mode([(1920, 1080), (1280, 720)]) == (1920, 1080)


def test_widest_none_without_modes():
    assert widest_mode([]) is None


def test_setup_mode_keeps_tracking_aspect():
    modes = [(3840, 2160), (1920, 1440), (1920, 1080), (1280, 960), (1280, 720)]
    assert setup_mode(modes, (1280, 960)) == (1920, 1440)
    assert setup_mode(modes, (1280, 720)) == (1920, 1080)  # capped at 1920 wide


def test_setup_mode_without_probe():
    assert setup_mode(None, (1280, 720)) == (1920, 1080)
    assert setup_mode(None, (1280, 960)) == (1280, 960)


from vision.camera import resolve_camera_index  # noqa: E402

BUILTIN = {"name": "FaceTime HD Camera", "type": "AVCaptureDeviceTypeBuiltInWideAngleCamera"}
IPHONE = {"name": "T's iPhone Camera", "type": "AVCaptureDeviceTypeContinuityCamera"}


def test_saved_camera_found_by_name_when_indices_shift():
    saved = {"index": 0, "name": "FaceTime HD Camera"}
    assert resolve_camera_index(saved, [IPHONE, BUILTIN]) == 1  # iPhone took index 0
    assert resolve_camera_index({"index": 1, "name": IPHONE["name"]}, [IPHONE, BUILTIN]) == 0


def test_no_saved_choice_prefers_builtin_over_phone():
    assert resolve_camera_index({"index": 0}, [IPHONE, BUILTIN]) == 1


def test_missing_saved_camera_falls_back_to_builtin():
    assert resolve_camera_index({"index": 0, "name": IPHONE["name"]}, [BUILTIN]) == 0


def test_network_url_and_unknown_platform_unchanged():
    assert resolve_camera_index({"index": "http://phone:8080/video"}, [BUILTIN]) == "http://phone:8080/video"
    assert resolve_camera_index({"index": 2}, None) == 2


def test_windows_open_capture_prefers_dshow_with_msmf_fallback(monkeypatch):
    import cv2

    from vision import camera

    calls = []

    class FakeCap:
        def __init__(self, opened: bool):
            self._opened = opened
            self.released = False

        def isOpened(self):
            return self._opened

        def release(self):
            self.released = True

    dshow_cap = FakeCap(True)
    monkeypatch.setattr(camera.sys, "platform", "win32")
    monkeypatch.setattr(cv2, "VideoCapture", lambda src, be=None, *a: (calls.append((src, be)), dshow_cap)[1])
    assert camera.open_capture(0) is dshow_cap
    assert calls == [(0, cv2.CAP_DSHOW)]

    calls.clear()
    failed_dshow = FakeCap(False)
    msmf_cap = FakeCap(True)

    def fake_vc(src, be=None, *a):
        calls.append((src, be))
        return failed_dshow if be == cv2.CAP_DSHOW else msmf_cap

    monkeypatch.setattr(cv2, "VideoCapture", fake_vc)
    assert camera.open_capture(1) is msmf_cap
    assert failed_dshow.released is True
    assert calls == [(1, cv2.CAP_DSHOW), (1, cv2.CAP_MSMF)]


def test_camera_read_and_probe_modes_survive_cv2_step_error(monkeypatch):
    import cv2
    import numpy as np

    from vision import camera

    class FlakyCap:
        def __init__(self):
            self.w = 1280
            self.h = 720

        def isOpened(self):
            return True

        def set(self, prop, val):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.w = int(val)
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.h = int(val)
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self.w)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self.h)
            return 30.0

        def read(self):
            if (self.w, self.h) == (1920, 1440):
                raise cv2.error("(-215:Assertion failed) _step >= minstep in function 'Mat'")
            if (self.w, self.h) in ((1280, 960), (1280, 720)):
                return True, np.zeros((self.h, self.w, 3), dtype=np.uint8)
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)

        def release(self):
            pass

    cap = FlakyCap()
    monkeypatch.setattr(camera, "open_capture", lambda src: cap)
    cam = camera.Camera(0, 1280, 720, 30)

    # read() returns None instead of crashing on cv2.error
    cap.w, cap.h = 1920, 1440
    assert cam.read() is None

    # probe_modes() skips the failing 1920x1440 mode and returns only working modes
    modes = cam.probe_modes()
    assert (1920, 1440) not in modes
    assert (1280, 960) in modes
    assert (1280, 720) in modes
    assert widest_mode(modes) == (1280, 960)


def test_live_tracker_defaults_to_widest_on_startup_and_camera_select(monkeypatch, tmp_path):
    import numpy as np

    from interface import app as app_mod

    monkeypatch.setattr(app_mod, "CAMERA_FILE", tmp_path / "camera.json")

    opened_history = []

    class FakeCam:
        def __init__(self, index, width, height, fps, controls=None):
            self.index = index
            self.width = width
            self.height = height
            self.fps = fps
            self.controls = dict(controls or {})
            self.closed = False
            opened_history.append((index, width, height, dict(self.controls)))

        def probe_controls(self):
            return {"zoom": {"min": 100.0, "max": 500.0, "value": 200.0}}

        def probe_modes(self):
            return [(1920, 1440), (1920, 1080), (1280, 720)] if self.index == 0 else [(1600, 1200), (1280, 720)]

        def read(self):
            return None

        def close(self):
            self.closed = True

    tracker = object.__new__(app_mod.LiveTracker)
    tracker.cam_settings = {"index": 0, "width": 1280, "height": 720, "fps": 60, "controls": {}}
    tracker.cam = None
    tracker.actual_size = (1280, 720)
    tracker.capabilities = None
    tracker.camera_busy = ""
    tracker.camera_message = ""
    tracker.mapper = None
    tracker._last = None
    tracker.pipe = type("P", (), {"reset": lambda self: None})()
    tracker._open = lambda s: FakeCam(s["index"], s["width"], s["height"], s["fps"], s.get("controls"))

    # Startup opens camera and applies widest view
    tracker.cam = tracker._open(tracker.cam_settings)
    tracker._apply_widest()
    assert tracker.actual_size == (1920, 1440)
    assert tracker.cam_settings["controls"]["zoom"] == 100.0

    # Selecting another camera automatically applies that camera's widest view
    dummy_frame = np.zeros((1440, 1920, 3), dtype=np.uint8)
    tracker._run_command("open", {"index": 1}, dummy_frame)
    assert tracker.cam_settings["index"] == 1
    assert tracker.actual_size == (1600, 1200)
    assert tracker.cam_settings["controls"]["zoom"] == 100.0

    # Explicit manual mode override is still respected
    tracker._run_command("open", {"width": 1280, "height": 720, "fps": 30}, dummy_frame)
    assert tracker.actual_size == (1280, 720)
