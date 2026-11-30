"""End-to-end: synthetic landmarks -> processor -> gestures -> controller -> MIDI, through the real Engine thread."""

import time

import numpy as np

from config import AppConfig
from controller.controller_modes import Controller
from engine import Engine
from midi.clock import Transport
from tests.synthetic import open_hand, pinching_hand
from vision.camera import Frame
from vision.gesture_recognition import GestureRecognizer
from vision.hand_tracker import RawHand, TrackingResult
from vision.landmark_processor import INDEX_TIP, LandmarkProcessor


class RecordingMidi:
    def __init__(self):
        self.events = []

    def note_on(self, ch, note, vel):
        self.events.append(("on", ch, note))

    def note_off(self, ch, note):
        self.events.append(("off", ch, note))

    def control_change(self, ch, cc, v):
        self.events.append(("cc", ch, cc, v))

    def panic(self):
        self.events.append(("panic",))


class ScriptCamera:
    status = "live"
    measured_fps = 30.0

    def __init__(self, n):
        self.n, self.i = n, 0

    def wait_for_frame(self, after, timeout=0.5):
        if self.i >= self.n:
            time.sleep(0.01)
            return None
        self.i += 1
        return Frame(np.zeros((720, 1280, 3), np.uint8), self.i / 30.0, self.i)


class ScriptTracker:
    """Open hand pointing at the top-left pad, pinches on frames 10-19, opens again."""

    def process(self, frame):
        pinch = 10 <= frame.index < 20
        lms = pinching_hand(cx=0.3, cy=0.6) if pinch else open_hand(cx=0.3, cy=0.6)
        lms[INDEX_TIP, :2] = (0.17, 0.14)  # inside the play area's top-left pad
        lms[4, :2] = lms[INDEX_TIP, :2] + (0.004 if pinch else 0.15)
        return TrackingResult([RawHand(lms, "Right", 0.9)], frame.index, frame.timestamp, frame.timestamp, 10.0, 1280, 720)


def run_engine(cfg, mode):
    cfg.controller.start_mode = mode
    out = RecordingMidi()
    ctl = Controller(cfg, out, Transport(cfg.clock))
    eng = Engine(ScriptCamera(30), ScriptTracker(), LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction),
                 GestureRecognizer(cfg.interaction), ctl)
    eng.start()
    deadline = time.time() + 5
    while eng.snapshot().frame is None or eng.snapshot().frame.index < 30:
        assert time.time() < deadline
        time.sleep(0.01)
    eng.stop()
    return out.events, ctl


def test_one_pinch_in_note_mode_is_one_note_on_and_off():
    cfg = AppConfig()
    events, ctl = run_engine(cfg, "note")
    top_left = ctl.modes["note"].grid.pad(0).note
    assert events == [("on", 1, top_left), ("off", 1, top_left)]


def test_one_pinch_in_drum_instant_mode():
    cfg = AppConfig()
    cfg.drum.launch_quantize, cfg.drum.latch = "off", False
    events, _ = run_engine(cfg, "drum")
    # top-left pad in the quadrant layout = top-left 4x4 block (68-83), top row -> 80
    assert events == [("on", 0, 80), ("off", 0, 80)]


def test_one_pinch_in_session_mode_launches_top_left_clip():
    cfg = AppConfig()
    events, _ = run_engine(cfg, "session")
    # refresh request on start, then clip 0 command (note on + off on channel 16)
    assert ("on", 15, 0) in events and events.count(("on", 15, 0)) == 1
