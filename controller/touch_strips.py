"""
Touch strips: 8 vertical faders that send MIDI Control Change.

On the strips page the controller surface is split into 8 columns. Pinch
inside a column to grab that strip, move your hand up/down to change the
value, open the pinch to let go. While grabbed, the strip stays with your
hand even if it drifts sideways into a neighbouring column.

* absolute mode: value = finger height (top = 127), like a touch strip;
* relative mode: value moves by how far the hand moves from where it grabbed.

A CC is only sent when the 0-127 value actually changes, so holding still
sends nothing.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from midi.midi_mapping import StripSpec

# Ignore the top/bottom few percent so 0 and 127 are easy to reach.
EDGE = 0.06


@dataclass(frozen=True)
class StripView:
    index: int
    name: str
    cc: int
    value: int
    grabbed: bool


class TouchStrips:
    def __init__(self, specs: list[StripSpec], mode: str = "absolute", sensitivity: float = 1.0):
        if mode not in ("absolute", "relative"):
            raise ValueError("strips.mode must be absolute or relative")
        self.specs = specs
        self.mode = mode
        self.sensitivity = sensitivity
        self.values = [s.initial for s in specs]
        self._grab: dict[object, tuple[int, float, int]] = {}  # owner -> (strip, y at grab, value at grab)
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.specs)

    def strip_at(self, cursor) -> int | None:
        x = float(cursor[0])
        if not 0.0 <= x <= 1.0:
            return None
        return min(int(x * len(self.specs)), len(self.specs) - 1)

    def _value_for(self, owner, y: float) -> int:
        idx, y0, v0 = self._grab[owner]
        if self.mode == "absolute":
            v = (1.0 - EDGE - y) / (1.0 - 2 * EDGE)
            return int(round(max(0.0, min(1.0, v)) * 127))
        return int(round(max(0, min(127, v0 + (y0 - y) * 127 * self.sensitivity))))

    def grab(self, owner, cursor) -> tuple[int, int, int] | None:
        """Start dragging. Returns (strip, cc, value) if the value changed."""
        with self._lock:
            idx = self.strip_at(cursor)
            if idx is None:
                return None
            # One strip per owner, one owner per strip.
            if any(g[0] == idx for o, g in self._grab.items() if o != owner):
                return None
            self._grab[owner] = (idx, float(cursor[1]), self.values[idx])
            return self.move(owner, cursor)

    def move(self, owner, cursor) -> tuple[int, int, int] | None:
        with self._lock:
            if owner not in self._grab:
                return None
            idx = self._grab[owner][0]
            v = self._value_for(owner, float(cursor[1]))
            if v == self.values[idx]:
                return None
            self.values[idx] = v
            return idx, self.specs[idx].cc, v

    def release(self, owner) -> None:
        with self._lock:
            self._grab.pop(owner, None)

    def release_all(self) -> None:
        with self._lock:
            self._grab.clear()

    def grabbed_by(self, owner) -> int | None:
        with self._lock:
            g = self._grab.get(owner)
            return g[0] if g else None

    def views(self) -> tuple[StripView, ...]:
        with self._lock:
            grabbed = {g[0] for g in self._grab.values()}
            return tuple(StripView(i, s.name, s.cc, self.values[i], i in grabbed) for i, s in enumerate(self.specs))
