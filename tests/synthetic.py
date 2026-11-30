"""Synthetic hand landmarks for tests (no camera or model needed)."""

from __future__ import annotations

import numpy as np

from vision.hand_tracker import RawHand, TrackingResult


def open_hand(cx: float = 0.5, cy: float = 0.75, s: float = 0.1, aspect: float = 16 / 9) -> np.ndarray:
    """Upright open right hand (palm facing camera, mirrored view).

    `s` is roughly the wrist->middle-MCP length in image-height units. x values
    are divided by the aspect ratio so the hand is not stretched.
    """
    # (x, y) in "palm units": x to the right, y up.
    pts = {
        0: (0.0, 0.0),
        1: (-0.35, 0.25), 2: (-0.6, 0.5), 3: (-0.8, 0.75), 4: (-1.0, 0.95),   # thumb
        5: (-0.3, 0.95), 6: (-0.35, 1.35), 7: (-0.37, 1.6), 8: (-0.4, 1.85),  # index
        9: (0.0, 1.0), 10: (0.0, 1.45), 11: (0.0, 1.72), 12: (0.0, 1.98),     # middle
        13: (0.28, 0.95), 14: (0.32, 1.35), 15: (0.34, 1.6), 16: (0.36, 1.8),  # ring
        17: (0.52, 0.85), 18: (0.62, 1.15), 19: (0.68, 1.35), 20: (0.72, 1.52),  # pinky
    }
    arr = np.zeros((21, 3))
    for i, (x, y) in pts.items():
        arr[i] = (cx + x * s / aspect, cy - y * s, 0.0)
    return arr


def fist(cx: float = 0.5, cy: float = 0.75, s: float = 0.1, aspect: float = 16 / 9) -> np.ndarray:
    """Fingers curled: tips folded back near the MCP joints."""
    arr = open_hand(cx, cy, s, aspect)
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        arr[pip] = arr[mcp] + (arr[pip] - arr[mcp]) * 0.5
        arr[tip - 1] = arr[mcp] + (arr[pip] - arr[mcp]) * 0.3
        arr[tip] = arr[mcp] * 0.75 + arr[0] * 0.25
    arr[4] = arr[5] * 0.6 + arr[9] * 0.4  # thumb tucked over the fingers
    arr[3] = arr[2] * 0.5 + arr[4] * 0.5
    return arr


def pinching_hand(**kw) -> np.ndarray:
    """Open hand with thumb tip moved onto the index tip."""
    arr = open_hand(**kw)
    arr[4] = arr[8] + np.array([0.004, 0.004, 0.0])
    arr[3] = arr[2] * 0.4 + arr[4] * 0.6
    return arr


def result(hands: list[tuple[np.ndarray, str]], t: float, index: int = 1, w: int = 1280, h: int = 720) -> TrackingResult:
    return TrackingResult(
        hands=[RawHand(landmarks=lm.copy(), handedness=label, score=0.95) for lm, label in hands],
        frame_index=index, capture_ts=t, done_ts=t + 0.01, inference_ms=10.0, frame_width=w, frame_height=h,
    )
