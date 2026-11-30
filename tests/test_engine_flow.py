"""End-to-end: synthetic landmarks -> processor -> gestures -> pad grid -> events, through the real Engine thread."""

import time

import numpy as np

from config import AppConfig
from controller.pad_grid import PadGrid
from engine import Engine
from tests.synthetic import open_hand, pinching_hand
from vision.camera import Frame
from vision.gesture_recognition import GestureRecognizer
from vision.hand_tracker import RawHand, TrackingResult
from vision.landmark_processor import INDEX_TIP, LandmarkProcessor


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
        lms = pinching_hand(cx=0.3, cy=0.6) if 10 <= frame.index < 20 else open_hand(cx=0.3, cy=0.6)
        lms[INDEX_TIP, :2] = (0.2, 0.15)  # inside the play area's top-left pad
        lms[4, :2] = lms[INDEX_TIP, :2] + (0.004 if 10 <= frame.index < 20 else 0.15)
        return TrackingResult([RawHand(lms, "Right", 0.9)], frame.index, frame.timestamp, frame.timestamp, 10.0, 1280, 720)


def test_one_pinch_is_one_note_on_and_off():
    cfg = AppConfig()
    grid = PadGrid(cfg.controller)
    events = []
    eng = Engine(ScriptCamera(30), ScriptTracker(), LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction),
                 GestureRecognizer(cfg.interaction), grid, cfg.interaction)
    eng.pad_listeners.append(events.append)
    eng.start()
    deadline = time.time() + 5
    while eng.snapshot().frame is None or eng.snapshot().frame.index < 30:
        assert time.time() < deadline
        time.sleep(0.01)
    eng.stop()
    assert [(e.kind, e.pad) for e in events] == [("on", 0), ("off", 0)]
    assert events[0].note == 48


def test_release_everything_on_shutdown():
    cfg = AppConfig()
    grid = PadGrid(cfg.controller)
    events = []
    eng = Engine(ScriptCamera(0), ScriptTracker(), LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction),
                 GestureRecognizer(cfg.interaction), grid, cfg.interaction)
    eng.pad_listeners.append(events.append)
    eng.mouse_press(7)
    eng.release_everything()
    assert [(e.kind, e.pad) for e in events] == [("on", 7), ("off", 7)]
