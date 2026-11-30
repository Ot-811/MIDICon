"""
Virtual pad grid.

Owns the pads' layout, colours, note assignments and live state (hovered,
held, recent hits). It knows nothing about cameras or MIDI: it receives
cursor positions and press/release calls and returns `PadEvent`s, which the
MIDI layer (Phase 3) turns into Note On / Note Off.

Thread safety: the engine thread (gestures) and the UI thread (mouse) both
press pads, so every public method takes an internal lock.

Coordinates: the grid fills the unit square of interface space; row 0 is the
top row on screen.
"""

from __future__ import annotations

import colorsys
import threading
from dataclasses import dataclass, field

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(note: int) -> str:
    """Ableton-style note name (C3 = 60, so C1 = 36)."""
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 2}"


def default_colors(rows: int, cols: int) -> list[tuple[int, int, int]]:
    """A distinct, saturated hue per pad, flowing across the grid like an RGB pad controller."""
    n = rows * cols
    colors = []
    for i in range(n):
        r, c = divmod(i, cols)
        hue = ((r * cols + c) / n * 0.85 + 0.97) % 1.0  # start at red, end at violet
        rgb = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        colors.append(tuple(int(v * 255) for v in rgb))
    return colors


@dataclass(frozen=True)
class PadEvent:
    kind: str  # "on" or "off"
    pad: int
    note: int
    owner: object  # hand id (int) or "mouse"
    t: float
    velocity: int = 0


@dataclass(frozen=True)
class PadView:
    """Immutable per-frame copy of a pad's state for the renderer."""

    index: int
    row: int
    col: int
    note: int
    color: tuple[int, int, int]
    hovered: bool
    held: bool
    hit_age: float  # seconds since the last hit (inf if never)
    hits: int


@dataclass
class Pad:
    index: int
    row: int
    col: int
    note: int
    color: tuple[int, int, int]
    held_by: set = field(default_factory=set)
    last_hit: float = float("-inf")
    hits: int = 0


class PadGrid:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rows, self.cols = cfg.rows, cfg.cols
        n = self.rows * self.cols
        if cfg.notes and len(cfg.notes) != n:
            raise ValueError(f"controller.notes must have {n} values (got {len(cfg.notes)})")
        colors = default_colors(self.rows, self.cols)
        self.pads: list[Pad] = []
        for i in range(n):
            r, c = divmod(i, self.cols)
            note = cfg.notes[i] if cfg.notes else cfg.base_note + (self.rows - 1 - r) * self.cols + c
            if not 0 <= note <= 127:
                raise ValueError(f"Pad {i} note {note} outside MIDI range 0-127")
            self.pads.append(Pad(i, r, c, note, colors[i]))
        self._hover: dict[object, int] = {}  # owner -> pad index
        self._lock = threading.RLock()

    # -- geometry ------------------------------------------------------------
    def pad_at(self, cursor, current: int | None = None, margin: float = 0.0) -> int | None:
        """Pad under a cursor in [0,1]^2, sticky to `current` within `margin` (fraction of a pad)."""
        x, y = float(cursor[0]), float(cursor[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        if current is not None and 0 <= current < len(self.pads):
            p = self.pads[current]
            cw, ch = 1.0 / self.cols, 1.0 / self.rows
            if (p.col - margin) * cw <= x <= (p.col + 1 + margin) * cw and (p.row - margin) * ch <= y <= (p.row + 1 + margin) * ch:
                return current
        col = min(int(x * self.cols), self.cols - 1)
        row = min(int(y * self.rows), self.rows - 1)
        return row * self.cols + col

    # -- state ---------------------------------------------------------------
    def set_hover(self, owner, cursor, margin: float = 0.0) -> int | None:
        with self._lock:
            idx = self.pad_at(cursor, self._hover.get(owner), margin) if cursor is not None else None
            if idx is None:
                self._hover.pop(owner, None)
            else:
                self._hover[owner] = idx
            return idx

    def clear_hover(self, keep: set) -> None:
        """Drop hover entries of owners not in `keep` (e.g. hands that left)."""
        with self._lock:
            for owner in [o for o in self._hover if o not in keep]:
                del self._hover[owner]

    def hovered_pad(self, owner) -> int | None:
        with self._lock:
            return self._hover.get(owner)

    def press(self, idx: int, owner, t: float, velocity: int | None = None) -> PadEvent | None:
        """Hit a pad. Each press is a new hit (re-triggers if already held by another owner)."""
        with self._lock:
            if idx is None or not 0 <= idx < len(self.pads):
                return None
            # An owner can hold only one pad: release whatever it held before.
            self._release_owner(owner, t)
            pad = self.pads[idx]
            pad.held_by.add(owner)
            pad.last_hit = t
            pad.hits += 1
            vel = int(velocity if velocity is not None else self.cfg.default_velocity)
            return PadEvent("on", idx, pad.note, owner, t, max(1, min(127, vel)))

    def release(self, owner, t: float) -> list[PadEvent]:
        with self._lock:
            return self._release_owner(owner, t)

    def release_all(self, t: float) -> list[PadEvent]:
        with self._lock:
            events = []
            for pad in self.pads:
                if pad.held_by:
                    pad.held_by.clear()
                    events.append(PadEvent("off", pad.index, pad.note, None, t))
            return events

    def _release_owner(self, owner, t: float) -> list[PadEvent]:
        events = []
        for pad in self.pads:
            if owner in pad.held_by:
                pad.held_by.discard(owner)
                if not pad.held_by:  # note-off only when the last holder lets go
                    events.append(PadEvent("off", pad.index, pad.note, owner, t))
        return events

    def views(self, now: float) -> tuple[PadView, ...]:
        with self._lock:
            hovered = set(self._hover.values())
            return tuple(
                PadView(p.index, p.row, p.col, p.note, p.color, p.index in hovered, bool(p.held_by), now - p.last_hit, p.hits)
                for p in self.pads
            )

    def total_hits(self) -> int:
        with self._lock:
            return sum(p.hits for p in self.pads)
