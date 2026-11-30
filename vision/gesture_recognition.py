"""
Gesture recognition.

Phase 2 implements the two gestures the pad grid needs:

* **Pointing / hover**: the index-tip cursor of every tracked hand (always on).
* **Pinch**: a per-hand state machine that turns the noisy pinch ratio into
  clean PINCH_START / PINCH_END events.

Pinch state machine (one per hand)::

             ratio < pinch_on  AND armed  AND  refractory elapsed
     OPEN ───────────────────────────────────────────────────────▶ CLOSED
      ▲                                                               │
      └──────────── ratio > pinch_off  OR  hand lost ─────────────────┘

* Two thresholds (hysteresis) stop the flicker you would get from one
  threshold when the ratio hovers around it.
* "armed": a hand must be tracked for a few frames and have been seen with an
  open pinch first, so a hand entering the frame already pinched does not fire.
* A short refractory period after release blocks double triggers from a
  shaky release: closing again within it disarms the hand until it opens.
* The event carries the cursor from `pinch_lookback_s` before the pinch
  closed: closing a pinch drags the index tip toward the thumb, and without
  this the hit often lands on the pad below the one you pointed at.

* **Two-finger "V"** (index + middle up, ring + pinky curled) held for
  `mode_switch_hold_s` emits MODE_SWITCH once, with a cooldown; it must be
  released before it can fire again.

Vertical strip movement is handled by the strips mode from the cursor while
a pinch is held. Open palm and circular knobs arrive in Phase 6.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from vision.landmark_processor import Hand


class GestureType(Enum):
    PINCH_START = "pinch_start"
    PINCH_END = "pinch_end"
    MODE_SWITCH = "mode_switch"  # two-finger "V" held


@dataclass(frozen=True)
class GestureEvent:
    type: GestureType
    hand_id: int
    handedness: str
    t: float  # capture time of the frame that produced the event
    cursor: tuple[float, float]  # interface coords; for PINCH_START: the look-back target
    strength: float = 0.0  # closing speed of the pinch (ratio units / s); used for velocity in Phase 6
    reason: str = ""  # PINCH_END: "released" or "lost"


@dataclass
class _HandState:
    handedness: str = "Unknown"
    pinched: bool = False
    armed: bool = False
    last_release: float = float("-inf")
    last_seen: float = 0.0
    last_cursor: tuple[float, float] = (0.5, 0.5)
    cursor_history: deque = field(default_factory=lambda: deque(maxlen=16))  # (t, x, y)
    ratio_history: deque = field(default_factory=lambda: deque(maxlen=6))  # (t, ratio)
    v_since: float | None = None  # when the two-finger pose started


def classify_pose(hand: Hand, pinch_on: float) -> str:
    """Coarse pose label for display and later gestures."""
    ext = hand.fingers_extended
    if hand.pinch_ratio < pinch_on:
        return "pinch"
    if all(ext.values()):
        return "open"
    if not any(ext[f] for f in ("index", "middle", "ring", "pinky")):
        return "fist"
    if ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return "point"
    if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return "two"
    return "other"


class GestureRecognizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self._states: dict[int, _HandState] = {}
        self._last_mode_switch = float("-inf")

    def is_pinched(self, hand_id: int) -> bool:
        st = self._states.get(hand_id)
        return bool(st and st.pinched)

    def reset(self) -> list[GestureEvent]:
        """Forget all hands, ending any active pinch (e.g. camera lost)."""
        events = [
            GestureEvent(GestureType.PINCH_END, hid, st.handedness, st.last_seen, st.last_cursor, reason="lost")
            for hid, st in self._states.items()
            if st.pinched
        ]
        self._states.clear()
        return events

    def _lookback_cursor(self, st: _HandState, t: float) -> tuple[float, float]:
        target_t = t - self.cfg.pinch_lookback_s
        chosen = st.cursor_history[0] if st.cursor_history else (t, *st.last_cursor)
        for sample in st.cursor_history:  # oldest -> newest
            if sample[0] <= target_t:
                chosen = sample
            else:
                break
        return (chosen[1], chosen[2])

    @staticmethod
    def _closing_speed(st: _HandState) -> float:
        if len(st.ratio_history) < 2:
            return 0.0
        (t0, r0), (t1, r1) = st.ratio_history[0], st.ratio_history[-1]
        return max(0.0, (r0 - r1) / (t1 - t0)) if t1 > t0 else 0.0

    def update(self, hands: list[Hand] | tuple[Hand, ...], t: float) -> list[GestureEvent]:
        cfg = self.cfg
        events: list[GestureEvent] = []
        seen = set()
        for hand in hands:
            seen.add(hand.id)
            st = self._states.setdefault(hand.id, _HandState())
            st.handedness = hand.handedness
            st.last_seen = t
            cursor = (float(hand.cursor[0]), float(hand.cursor[1]))
            ratio = hand.pinch_ratio

            if not st.armed and hand.age_frames >= cfg.min_hand_age_frames and ratio > cfg.pinch_off:
                st.armed = True

            if not st.pinched:
                if ratio < cfg.pinch_on and t - st.last_release < cfg.pinch_refractory_s:
                    # Closed again right after a release: a shaky release, not
                    # a new hit. Disarm until the hand clearly opens again.
                    st.armed = False
                elif st.armed and ratio < cfg.pinch_on:
                    st.pinched = True
                    st.ratio_history.append((t, ratio))
                    events.append(
                        GestureEvent(
                            GestureType.PINCH_START, hand.id, hand.handedness, t,
                            self._lookback_cursor(st, t), strength=self._closing_speed(st),
                        )
                    )
            elif ratio > cfg.pinch_off:
                st.pinched = False
                st.last_release = t
                events.append(GestureEvent(GestureType.PINCH_END, hand.id, hand.handedness, t, cursor, reason="released"))

            # Two-finger "V": held for mode_switch_hold_s -> one MODE_SWITCH, then
            # a global cooldown. Never while pinching (the pose would be
            # ambiguous) and the pose must be released before it can fire again.
            if not st.pinched and classify_pose(hand, cfg.pinch_on) == "two":
                if st.v_since is None:
                    st.v_since = t
                elif (t - st.v_since >= cfg.mode_switch_hold_s and st.v_since != float("inf")
                      and t - self._last_mode_switch >= cfg.mode_switch_cooldown_s):
                    self._last_mode_switch = t
                    st.v_since = float("inf")  # latched until the pose ends
                    events.append(GestureEvent(GestureType.MODE_SWITCH, hand.id, hand.handedness, t, cursor))
            else:
                st.v_since = None

            st.cursor_history.append((t, *cursor))
            st.ratio_history.append((t, ratio))
            st.last_cursor = cursor

        # Hands missing for longer than the grace period: end their pinch so no
        # note can stay stuck. Shorter dropouts (a frame or two of lost
        # tracking) keep the pinch, so a held note does not stutter.
        for hid in [h for h, st in self._states.items() if h not in seen and t - st.last_seen > cfg.lost_grace_s]:
            st = self._states.pop(hid)
            if st.pinched:
                events.append(GestureEvent(GestureType.PINCH_END, hid, st.handedness, t, st.last_cursor, reason="lost"))
        return events
