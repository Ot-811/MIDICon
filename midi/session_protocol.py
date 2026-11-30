"""
AirPad <-> Ableton Live session protocol.

AirPad talks to the "AirPad" control-surface script running inside Ableton
(ableton/AirPad/). Plain MIDI messages only, so it works through loopMIDI and
any backend.

AirPad -> Live (on the main "AirPad" port, channel 16, Note On):
    0-63   launch / stop clip slot  (row * 8 + col inside the red session box, row 0 = top)
    64-71  launch scene row 0-7
    72-79  stop clips on track 0-7
    80     stop all clips
    81-84  move the session box up / down / left / right by one
    85     request a full state refresh
    86     transport play / stop toggle
    88-91  move the session box up / down / left / right by a page (8)

Live -> AirPad (on the "AirPad Return" port):
    channel 16 Note On, note = pad (0-63 clips, 64-71 scenes, 72-79 tracks), velocity = state
    channels 13/14/15 CC, control = same pad number, value = red/green/blue (0-127) of the clip/scene/track colour
    channel 16 CC 0 / 1 = session box track / scene offset (clipped at 127), CC 2 = 1 while Live is playing

Must match ableton/AirPad/AirPad.py.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

CHANNEL = 15  # channel 16 on the wire
RED_CH, GREEN_CH, BLUE_CH = 12, 13, 14
CLIP_BASE, SCENE_BASE, TRACK_STOP_BASE = 0, 64, 72
STOP_ALL, NAV_UP, NAV_DOWN, NAV_LEFT, NAV_RIGHT, REFRESH, PLAY_TOGGLE = 80, 81, 82, 83, 84, 85, 86
PAGE_UP, PAGE_DOWN, PAGE_LEFT, PAGE_RIGHT = 88, 89, 90, 91

# Clip slot states (velocity of the feedback note)
NONE, STOPPED, PLAYING, TRIGGERED, RECORDING, SLOT_TRIGGERED, EMPTY = 0, 1, 2, 3, 4, 5, 6
# Track button states
TRACK_NONE, TRACK_IDLE, TRACK_PLAYING, TRACK_STOPPING = 0, 1, 2, 3
# Scene button states
SCENE_NONE, SCENE_IDLE, SCENE_TRIGGERED = 0, 1, 3


@dataclass(frozen=True)
class SlotState:
    state: int = NONE
    color: tuple[int, int, int] = (0, 0, 0)


class SessionState:
    """Live's session state as last reported by the script (thread-safe)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = [NONE] * 92
        self._rgb = [[0, 0, 0] for _ in range(92)]
        self.track_offset = 0
        self.scene_offset = 0
        self.playing = False
        self.last_update = 0.0

    def handle_midi(self, msg, now: float) -> bool:
        """Apply a feedback message. Returns True if it was session feedback."""
        t = getattr(msg, "type", "")
        ch = getattr(msg, "channel", -1)
        with self._lock:
            if t in ("note_on", "note_off") and ch == CHANNEL and msg.note < len(self._state):
                self._state[msg.note] = msg.velocity if t == "note_on" else NONE
            elif t == "control_change" and ch in (RED_CH, GREEN_CH, BLUE_CH) and msg.control < len(self._rgb):
                self._rgb[msg.control][ch - RED_CH] = msg.value
            elif t == "control_change" and ch == CHANNEL:
                if msg.control == 0:
                    self.track_offset = msg.value
                elif msg.control == 1:
                    self.scene_offset = msg.value
                elif msg.control == 2:
                    self.playing = msg.value > 0
                else:
                    return False
            else:
                return False
            self.last_update = now
            return True

    def get(self, pad: int) -> SlotState:
        with self._lock:
            r, g, b = self._rgb[pad]
            return SlotState(self._state[pad], (min(255, r * 2), min(255, g * 2), min(255, b * 2)))

    def connected(self, now: float, timeout: float = 12.0) -> bool:
        return now - self.last_update < timeout
