"""
Virtual pad grid.

Owns the pads' geometry and live state: which note and colour each pad has
(set by the active mode), which pads are hovered, held, latched (playing) or
queued for the next bar, and recent hits for the flash animation. It knows
nothing about cameras or MIDI: modes call `press`/`release` and get
`PadEvent`s back.

Thread safety: the engine thread (gestures), the clock thread (quantized
launches) and the UI thread (mouse) all touch pads, so every public method
takes an internal lock.

Coordinates: the grid fills the unit square of interface space; row 0 is the
top row on screen; pad index = row * cols + col.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from midi.midi_mapping import note_name


@dataclass(frozen=True)
class PadEvent:
    kind: str  # "on" or "off"
    pad: int
    note: int
    owner: object  # hand id (int), "mouse", "clock" or None
    t: float
    velocity: int = 0


@dataclass(frozen=True)
class PadView:
    """Immutable per-frame copy of a pad's state for the renderer."""

    index: int
    row: int
    col: int
    note: int  # -1 = silent pad
    color: tuple[int, int, int]
    hovered: bool
    held: bool
    playing: bool  # latched and sounding
    queued: str  # "", "start" or "stop" (waiting for the next bar)
    hit_age: float  # seconds since the last hit (inf if never)
    hits: int
    label: str


@dataclass
class Pad:
    index: int
    row: int
    col: int
    note: int = -1
    color: tuple[int, int, int] = (80, 80, 80)
    label: str = ""
    held_by: set = field(default_factory=set)
    playing: bool = False
    queued: str = ""
    last_hit: float = float("-inf")
    hits: int = 0


class PadGrid:
    def __init__(self, rows: int, cols: int):
        if rows < 1 or cols < 1:
            raise ValueError("Grid needs at least one row and column")
        self.rows, self.cols = rows, cols
        self.pads = [Pad(i, *divmod(i, cols)) for i in range(rows * cols)]
        self._hover: dict[object, int] = {}  # owner -> pad index
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.pads)

    # -- layout --------------------------------------------------------------
    def set_layout(self, notes: list[int], colors: list[tuple[int, int, int]], labels: list[str] | None = None) -> None:
        """Assign notes/colours (a mode change). Clears holds, latches and queues."""
        with self._lock:
            if len(notes) != len(self.pads) or len(colors) != len(self.pads):
                raise ValueError("Layout size does not match the grid")
            for i, p in enumerate(self.pads):
                p.note, p.color = notes[i], colors[i]
                p.label = labels[i] if labels else (note_name(p.note) if p.note >= 0 else "")
                p.held_by.clear()
                p.playing, p.queued = False, ""
                p.hits = 0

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

    # -- hover ---------------------------------------------------------------
    def set_hover(self, owner, cursor, margin: float = 0.0) -> int | None:
        with self._lock:
            idx = self.pad_at(cursor, self._hover.get(owner), margin) if cursor is not None else None
            if idx is None:
                self._hover.pop(owner, None)
            else:
                self._hover[owner] = idx
            return idx

    def clear_hover(self, keep: set | None = None) -> None:
        """Drop hover entries of owners not in `keep` (e.g. hands that left)."""
        with self._lock:
            keep = keep or set()
            for owner in [o for o in self._hover if o not in keep]:
                del self._hover[owner]

    def hovered_pad(self, owner) -> int | None:
        with self._lock:
            return self._hover.get(owner)

    # -- momentary press / release ---------------------------------------------
    def press(self, idx: int | None, owner, t: float, velocity: int = 100) -> PadEvent | None:
        """Hit a pad. Each press is a new hit (re-triggers if already held by another owner)."""
        with self._lock:
            if idx is None or not 0 <= idx < len(self.pads):
                return None
            self._release_owner(owner, t)  # an owner holds one pad at a time
            pad = self.pads[idx]
            if pad.note < 0:
                return None
            pad.held_by.add(owner)
            self._mark_hit(pad, t)
            return PadEvent("on", idx, pad.note, owner, t, max(1, min(127, int(velocity))))

    def release(self, owner, t: float) -> list[PadEvent]:
        with self._lock:
            return self._release_owner(owner, t)

    def release_all(self, t: float) -> list[PadEvent]:
        """End every hold and latch (shutdown / mode change). Returns the offs to send."""
        with self._lock:
            events = []
            for pad in self.pads:
                if pad.held_by or pad.playing:
                    events.append(PadEvent("off", pad.index, pad.note, None, t))
                pad.held_by.clear()
                pad.playing, pad.queued = False, ""
            return events

    def _release_owner(self, owner, t: float) -> list[PadEvent]:
        events = []
        for pad in self.pads:
            if owner in pad.held_by:
                pad.held_by.discard(owner)
                if not pad.held_by and not pad.playing:  # off only when the last holder lets go
                    events.append(PadEvent("off", pad.index, pad.note, owner, t))
        return events

    def _mark_hit(self, pad: Pad, t: float) -> None:
        pad.last_hit = t
        pad.hits += 1

    # -- latched / queued state (used by drum mode launch) ----------------------
    def pad(self, idx: int) -> Pad:
        return self.pads[idx]

    def set_queued(self, idx: int, queued: str) -> None:
        with self._lock:
            self.pads[idx].queued = queued

    def set_playing(self, idx: int, playing: bool, t: float | None = None) -> None:
        with self._lock:
            p = self.pads[idx]
            p.playing, p.queued = playing, ""
            if playing and t is not None:
                self._mark_hit(p, t)

    def playing_pads(self) -> list[int]:
        with self._lock:
            return [p.index for p in self.pads if p.playing]

    # -- views ---------------------------------------------------------------
    def views(self, now: float) -> tuple[PadView, ...]:
        with self._lock:
            hovered = set(self._hover.values())
            return tuple(
                PadView(p.index, p.row, p.col, p.note, p.color, p.index in hovered, bool(p.held_by), p.playing,
                        p.queued, now - p.last_hit, p.hits, p.label)
                for p in self.pads
            )

    def total_hits(self) -> int:
        with self._lock:
            return sum(p.hits for p in self.pads)
