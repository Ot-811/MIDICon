"""
Landmark processing: identity, smoothing and hand features.

Turns raw per-frame MediaPipe detections into stable `Hand` objects:

* **Identity** - MediaPipe has no hand IDs, so detections are matched to the
  previous frame's hands by wrist distance (with a penalty for a handedness
  change). Each hand keeps its own smoothing filter, so two hands never blend.
* **Smoothing** - One Euro filter on all 21 landmarks (see utils.smoothing).
* **Handedness** - majority vote over recent frames, so a single misclassified
  frame cannot flip Left/Right.
* **Features** - fingertips, palm centre, palm size, wrist orientation, pinch
  ratio, extended fingers, and the cursor mapped into interface coordinates.

All distances are measured in aspect-corrected ("isotropic") image units and
then divided by palm size, which makes thresholds independent of camera
resolution and of how far the hand is from the camera.
"""

from __future__ import annotations

import itertools
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from utils.geometry import angle_from_up_deg, distance, normalize_in_region, to_isotropic
from utils.smoothing import Filter, make_filter
from vision.hand_tracker import RawHand, TrackingResult

# --- MediaPipe landmark indices ----------------------------------------------
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGERTIPS = {"thumb": THUMB_TIP, "index": INDEX_TIP, "middle": MIDDLE_TIP, "ring": RING_TIP, "pinky": PINKY_TIP}
_PIPS = {"index": INDEX_PIP, "middle": MIDDLE_PIP, "ring": RING_PIP, "pinky": PINKY_PIP}
PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    id: int  # stable while the hand stays in view
    handedness: str  # smoothed "Left" / "Right"
    score: float
    landmarks: np.ndarray  # (21, 3) smoothed, normalized image coords (mirrored view)
    raw_landmarks: np.ndarray  # (21, 3) unsmoothed, for debugging
    palm_center: np.ndarray  # (2,) normalized image coords
    palm_size: float  # wrist -> middle MCP, isotropic units
    wrist_angle_deg: float  # 0 = fingers up, + = clockwise on screen
    pinch_ratio: float  # thumb-index tip distance / palm size
    fingers_extended: dict[str, bool]
    cursor: np.ndarray  # (2,) index tip in interface coords [0, 1]
    age_frames: int  # frames since this hand appeared
    timestamp: float  # capture time of the frame this state belongs to

    def point(self, idx: int) -> np.ndarray:
        return self.landmarks[idx, :2]

    def fingertip(self, finger: str) -> np.ndarray:
        return self.landmarks[FINGERTIPS[finger], :2]

    @property
    def extended_count(self) -> int:
        return sum(self.fingers_extended.values())


@dataclass
class _Slot:
    id: int
    filter: Filter
    labels: deque = field(default_factory=lambda: deque(maxlen=9))
    last_wrist: np.ndarray | None = None
    last_seen: float = 0.0
    age: int = 0

    def vote(self, label: str) -> str:
        self.labels.append(label)
        return Counter(self.labels).most_common(1)[0][0]


def compute_features(lms: np.ndarray, aspect: float) -> dict:
    """Geometric features of one hand. `lms` is (21, 3) normalized landmarks."""
    iso = to_isotropic(lms, aspect)
    wrist = iso[WRIST]
    palm_size = max(distance(wrist, iso[MIDDLE_MCP]), 1e-6)

    extended = {}
    for finger, pip in _PIPS.items():
        tip = iso[FINGERTIPS[finger]]
        # Extended when the tip is clearly farther from the wrist than the PIP
        # joint. Works for any in-plane hand rotation.
        extended[finger] = distance(wrist, tip) > 1.15 * distance(wrist, iso[pip])
    # Thumb: tip farther from the pinky base than the thumb IP joint is.
    extended["thumb"] = distance(iso[THUMB_TIP], iso[PINKY_MCP]) > 1.1 * distance(iso[THUMB_IP], iso[PINKY_MCP])
    extended = {f: extended[f] for f in FINGERS}

    return {
        "palm_center": lms[list(PALM_POINTS), :2].mean(axis=0),
        "palm_size": palm_size,
        "wrist_angle_deg": angle_from_up_deg(wrist, iso[MIDDLE_MCP]),
        "pinch_ratio": distance(iso[THUMB_TIP], iso[INDEX_TIP]) / palm_size,
        "fingers_extended": extended,
    }


class LandmarkProcessor:
    def __init__(self, tracking_cfg, smoothing_cfg, interaction_cfg):
        self.tcfg = tracking_cfg
        self.scfg = smoothing_cfg
        self.icfg = interaction_cfg
        self._slots: dict[int, _Slot] = {}
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._slots.clear()

    def _match(self, raw_hands: list[RawHand]) -> list[_Slot]:
        """Greedy nearest-wrist matching of detections to existing slots."""
        pairs = []
        for ri, rh in enumerate(raw_hands):
            for sid, slot in self._slots.items():
                if slot.last_wrist is None:
                    continue
                d = distance(rh.landmarks[WRIST, :2], slot.last_wrist)
                if slot.labels and Counter(slot.labels).most_common(1)[0][0] != rh.handedness:
                    d += 0.1  # prefer keeping handedness, but allow corrections
                pairs.append((d, ri, sid))
        pairs.sort()
        assigned: dict[int, _Slot] = {}
        used = set()
        for d, ri, sid in pairs:
            if d > self.tcfg.max_match_distance or ri in assigned or sid in used:
                continue
            assigned[ri] = self._slots[sid]
            used.add(sid)
        out = []
        for ri in range(len(raw_hands)):
            slot = assigned.get(ri)
            if slot is None:
                slot = _Slot(id=next(self._ids), filter=make_filter(self.scfg))
                self._slots[slot.id] = slot
            out.append(slot)
        return out

    def update(self, result: TrackingResult) -> list[Hand]:
        t = result.capture_ts
        slots = self._match(result.hands)
        hands: list[Hand] = []
        for rh, slot in zip(result.hands, slots):
            # A slot that was missing for a while restarts its filter so the
            # hand does not "slide" in from its old position.
            if slot.age and t - slot.last_seen > self.tcfg.hand_lost_timeout_s:
                slot.filter.reset()
                slot.age = 0
            smoothed = slot.filter(rh.landmarks, t)
            slot.last_wrist = smoothed[WRIST, :2].copy()
            slot.last_seen = t
            slot.age += 1
            label = slot.vote(rh.handedness)
            feats = compute_features(smoothed, result.aspect)
            cursor = normalize_in_region(smoothed[INDEX_TIP, :2], self.icfg.region)
            hands.append(
                Hand(
                    id=slot.id,
                    handedness=label,
                    score=rh.score,
                    landmarks=smoothed,
                    raw_landmarks=rh.landmarks,
                    cursor=cursor,
                    age_frames=slot.age,
                    timestamp=t,
                    **feats,
                )
            )
        # Forget hands that have been gone longer than the timeout.
        for sid in [s for s, slot in self._slots.items() if t - slot.last_seen > self.tcfg.hand_lost_timeout_s]:
            del self._slots[sid]
        hands.sort(key=lambda h: h.palm_center[0])  # left-to-right on screen
        return hands
