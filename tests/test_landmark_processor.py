import numpy as np
import pytest

from config import InteractionConfig, SmoothingConfig, TrackingConfig
from tests.synthetic import fist, open_hand, pinching_hand, result
from vision.landmark_processor import INDEX_TIP, LandmarkProcessor, compute_features

ASPECT = 1280 / 720


def make_proc(**smoothing):
    return LandmarkProcessor(TrackingConfig(), SmoothingConfig(**smoothing), InteractionConfig())


def test_open_hand_features():
    f = compute_features(open_hand(), ASPECT)
    assert all(f["fingers_extended"].values()), f["fingers_extended"]
    assert f["pinch_ratio"] > 0.6
    assert abs(f["wrist_angle_deg"]) < 5  # upright
    assert f["palm_size"] == pytest.approx(0.1, rel=0.05)


def test_fist_features():
    f = compute_features(fist(), ASPECT)
    ext = f["fingers_extended"]
    assert not any(ext[k] for k in ("index", "middle", "ring", "pinky")), ext


def test_pinch_ratio_small_when_pinching():
    assert compute_features(pinching_hand(), ASPECT)["pinch_ratio"] < 0.1


def test_pinch_ratio_is_scale_invariant():
    near = compute_features(open_hand(s=0.2), ASPECT)["pinch_ratio"]
    far = compute_features(open_hand(s=0.07), ASPECT)["pinch_ratio"]
    assert near == pytest.approx(far, rel=1e-6)


def test_wrist_angle_follows_rotation():
    lms = open_hand()
    c = lms[0, :2].copy()
    # rotate 30 deg clockwise on screen in isotropic space
    iso = (lms[:, :2] - c) * [ASPECT, 1]
    th = np.radians(30)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lms[:, :2] = (iso @ rot.T) / [ASPECT, 1] + c
    assert compute_features(lms, ASPECT)["wrist_angle_deg"] == pytest.approx(30, abs=0.5)


def test_ids_stable_across_frames_and_two_hands_separate():
    p = make_proc(method="none")
    left, right = open_hand(cx=0.3), open_hand(cx=0.7)
    ids = None
    for i in range(10):
        dx = 0.005 * i
        hands = p.update(result([(left + [dx, 0, 0], "Left"), (right - [dx, 0, 0], "Right")], t=i / 30, index=i + 1))
        assert [h.handedness for h in hands] == ["Left", "Right"]
        cur = [h.id for h in hands]
        ids = ids or cur
        assert cur == ids
    assert ids[0] != ids[1]


def test_single_handedness_glitch_is_voted_out():
    p = make_proc(method="none")
    for i in range(6):
        p.update(result([(open_hand(), "Right")], t=i / 30, index=i + 1))
    hands = p.update(result([(open_hand(), "Left")], t=6 / 30, index=7))
    assert hands[0].handedness == "Right"


def test_hand_reappearing_after_timeout_gets_new_id():
    p = make_proc()
    first = p.update(result([(open_hand(), "Right")], t=0.0))[0].id
    p.update(result([], t=1.0, index=2))
    again = p.update(result([(open_hand(), "Right")], t=1.05, index=3))[0].id
    assert again != first


def test_cursor_maps_play_area_to_unit_square():
    p = make_proc(method="none")
    lms = open_hand()
    x0, y0, x1, y1 = InteractionConfig().region
    lms[INDEX_TIP, :2] = (x0, y1)  # bottom-left corner of the play area
    h = p.update(result([(lms, "Right")], t=0.0))[0]
    assert np.allclose(h.cursor, [0.0, 1.0])
    lms[INDEX_TIP, :2] = ((x0 + x1) / 2, (y0 + y1) / 2)
    h = p.update(result([(lms, "Right")], t=0.033, index=2))[0]
    assert np.allclose(h.cursor, [0.5, 0.5])


def test_smoothing_applied_per_hand():
    p = make_proc()  # one euro
    p.update(result([(open_hand(cx=0.3), "Left"), (open_hand(cx=0.7), "Right")], t=0.0))
    hands = p.update(result([(open_hand(cx=0.3), "Left"), (open_hand(cx=0.72), "Right")], t=0.033, index=2))
    left, right = hands
    assert np.allclose(left.landmarks, open_hand(cx=0.3))  # unmoved hand untouched by the other
    assert 0.7 < right.landmarks[0, 0] < 0.72  # moved hand smoothed, not jumped
