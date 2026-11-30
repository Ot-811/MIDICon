import numpy as np
import pytest

from config import InteractionConfig
from vision.gesture_recognition import GestureRecognizer, GestureType, classify_pose
from vision.landmark_processor import FINGERS, Hand

CFG = InteractionConfig()  # pinch_on 0.28, pinch_off 0.40


def hand(ratio, t, cursor=(0.5, 0.5), hid=1, age=10, ext=None):
    return Hand(
        id=hid, handedness="Right", score=0.9, landmarks=np.zeros((21, 3)), raw_landmarks=np.zeros((21, 3)),
        palm_center=np.zeros(2), palm_size=0.1, wrist_angle_deg=0.0, pinch_ratio=ratio,
        fingers_extended=ext or {f: True for f in FINGERS}, cursor=np.array(cursor), age_frames=age, timestamp=t,
    )


def run(seq, cfg=CFG, hid=1):
    """seq: list of (t, ratio or None (=hand missing), cursor)."""
    g = GestureRecognizer(cfg)
    events = []
    for i, (t, ratio, cursor) in enumerate(seq):
        hands = [] if ratio is None else [hand(ratio, t, cursor, hid=hid, age=i + 1)]
        events += g.update(hands, t)
    return events


def frames(ratios, fps=30, cursor=(0.5, 0.5)):
    return [(i / fps, r, cursor) for i, r in enumerate(ratios)]


def kinds(events):
    return [e.type for e in events]


def test_single_clean_pinch():
    ev = run(frames([0.8] * 5 + [0.5, 0.3, 0.15, 0.1, 0.1, 0.2, 0.5, 0.8]))
    assert kinds(ev) == [GestureType.PINCH_START, GestureType.PINCH_END]


def test_hysteresis_blocks_flicker_around_threshold():
    # Ratio dithers around pinch_on (0.28) but never exceeds pinch_off (0.40).
    ev = run(frames([0.8] * 5 + [0.27, 0.30, 0.26, 0.33, 0.25, 0.35, 0.27, 0.8]))
    assert kinds(ev) == [GestureType.PINCH_START, GestureType.PINCH_END]


def test_refractory_blocks_shaky_release_retrigger():
    # opens past pinch_off for one frame then closes again within 80 ms
    seq = [(0.0, 0.8, (0.5, 0.5)), (0.03, 0.8, (0.5, 0.5)), (0.06, 0.8, (0.5, 0.5)), (0.09, 0.8, (0.5, 0.5)),
           (0.12, 0.1, (0.5, 0.5)), (0.15, 0.45, (0.5, 0.5)), (0.18, 0.1, (0.5, 0.5)), (0.30, 0.1, (0.5, 0.5))]
    ev = run(seq)
    assert kinds(ev) == [GestureType.PINCH_START, GestureType.PINCH_END]


def test_two_deliberate_pinches_give_two_hits():
    ev = run(frames([0.8] * 4 + [0.1] * 3 + [0.8] * 5 + [0.1] * 3 + [0.8]))
    assert kinds(ev).count(GestureType.PINCH_START) == 2


def test_hand_entering_already_pinched_does_not_fire():
    ev = run(frames([0.1] * 10))
    assert ev == []


def test_young_hand_must_be_armed():
    ev = run(frames([0.8, 0.1, 0.1]))  # opened only on frame 1 (age 1 < 3)
    assert ev == []


def test_lookback_uses_cursor_before_pinch():
    # Cursor at row 0 while pointing, then drops as the pinch closes.
    seq = [(i / 30, 0.8, (0.5, 0.2)) for i in range(6)]
    seq += [(6 / 30, 0.4, (0.5, 0.26)), (7 / 30, 0.2, (0.5, 0.32))]
    ev = run(seq)
    assert ev[0].type is GestureType.PINCH_START
    assert ev[0].cursor[1] == pytest.approx(0.2)


def test_short_dropout_keeps_pinch_long_dropout_releases():
    base = [(i / 30, 0.8, (0.5, 0.5)) for i in range(5)] + [(5 / 30, 0.1, (0.5, 0.5))]
    short = base + [(6 / 30, None, None), (7 / 30, 0.1, (0.5, 0.5)), (8 / 30, 0.8, (0.5, 0.5))]
    assert kinds(run(short)) == [GestureType.PINCH_START, GestureType.PINCH_END]
    long = base + [(6 / 30 + k * 0.05, None, None) for k in range(5)]
    ev = run(long)
    assert kinds(ev) == [GestureType.PINCH_START, GestureType.PINCH_END]
    assert ev[-1].reason == "lost"


def test_reset_ends_active_pinch():
    g = GestureRecognizer(CFG)
    for i in range(5):
        g.update([hand(0.8, i / 30, age=i + 1)], i / 30)
    g.update([hand(0.1, 0.2, age=6)], 0.2)
    ev = g.reset()
    assert kinds(ev) == [GestureType.PINCH_END] and not g.is_pinched(1)


def test_classify_pose():
    assert classify_pose(hand(0.8, 0), 0.28) == "open"
    assert classify_pose(hand(0.1, 0), 0.28) == "pinch"
    point = {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False}
    assert classify_pose(hand(0.8, 0, ext=point), 0.28) == "point"
    fist = {f: False for f in FINGERS}
    assert classify_pose(hand(0.8, 0, ext=fist), 0.28) == "fist"


def test_two_finger_hold_switches_mode_once():
    v = {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}
    g = GestureRecognizer(CFG)
    events = []
    for i in range(40):  # 1.3 s of holding the V
        events += g.update([hand(0.8, i / 30, age=i + 1, ext=v)], i / 30)
    assert kinds(events) == [GestureType.MODE_SWITCH]


def test_two_finger_short_flash_does_not_switch():
    v = {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}
    g = GestureRecognizer(CFG)
    events = []
    for i in range(6):  # 0.2 s
        events += g.update([hand(0.8, i / 30, age=i + 1, ext=v)], i / 30)
    assert events == []
