"""
MIDI mapping: which note or CC each control sends.

Everything here is pure functions of the configuration, so layouts are easy to
test and to change from config.json:

* Drum layouts: Push/APC-style 4x4 quadrants, linear rows, or a custom list.
* Note layouts: any scale and root, "in key" (rows a 4th apart) or chromatic.
* Strip CC assignments.

Grids are indexed row by row from the TOP-left (index = row * cols + col),
the same as the pad grid.
"""

from __future__ import annotations

from dataclasses import dataclass

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "chromatic": tuple(range(12)),
}
SCALE_ORDER = tuple(SCALES)
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(note: int) -> str:
    """Ableton-style note name (C3 = 60, so C1 = 36)."""
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 2}"


def channel_index(channel: int, what: str) -> int:
    """User-facing channel 1-16 -> wire value 0-15."""
    if not 1 <= channel <= 16:
        raise ValueError(f"{what} must be 1-16 (got {channel})")
    return channel - 1


def _check_notes(notes: list[int], what: str) -> list[int]:
    for n in notes:
        if not 0 <= n <= 127:
            raise ValueError(f"{what}: note {n} outside MIDI range 0-127")
    return notes


# -- drum -------------------------------------------------------------------------
def drum_notes(cfg, rows: int, cols: int) -> list[int]:
    n = rows * cols
    if cfg.layout == "custom":
        if len(cfg.notes) != n:
            raise ValueError(f"drum.notes must have {n} values for a {rows}x{cols} grid (got {len(cfg.notes)})")
        return _check_notes(list(cfg.notes), "drum.notes")
    notes = []
    for i in range(n):
        r, c = divmod(i, cols)
        up = rows - 1 - r  # row counted from the bottom
        if cfg.layout == "quadrants" and rows % 4 == 0 and cols % 4 == 0:
            q_row, q_col = divmod(up, 4)[0], divmod(c, 4)[0]
            block = q_row * (cols // 4) + q_col
            notes.append(cfg.base_note + block * 16 + (up % 4) * 4 + c % 4)
        elif cfg.layout in ("quadrants", "linear"):
            notes.append(cfg.base_note + up * cols + c)
        else:
            raise ValueError(f"Unknown drum.layout {cfg.layout!r}; use quadrants, linear or custom")
    return _check_notes(notes, "drum layout (lower drum.base_note)")


def drum_block(idx: int, rows: int, cols: int) -> int:
    """Which 4x4 block a pad belongs to (for colouring), bottom-left = 0."""
    r, c = divmod(idx, cols)
    up = rows - 1 - r
    return (up // 4) * max(1, cols // 4) + c // 4


# -- notes --------------------------------------------------------------------------
@dataclass(frozen=True)
class NotePad:
    note: int
    in_scale: bool
    is_root: bool


def note_layout(cfg, rows: int, cols: int) -> list[NotePad]:
    if cfg.scale not in SCALES:
        raise ValueError(f"Unknown note.scale {cfg.scale!r}; use one of {', '.join(SCALES)}")
    if not 0 <= cfg.root <= 11:
        raise ValueError("note.root must be 0-11 (0 = C)")
    scale = SCALES[cfg.scale]
    base = 12 * (cfg.octave + 2) + cfg.root  # Ableton naming: C3 = 60
    pads = []
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        up = rows - 1 - r
        if cfg.layout == "in_key":
            # Each row starts 3 scale degrees higher (a 4th in a 7-note scale).
            step = up * 3 + c
            octave, deg = divmod(step, len(scale))
            note = base + 12 * octave + scale[deg]
            pads.append(NotePad(note, True, deg == 0))
        elif cfg.layout == "chromatic":
            note = base + up * 5 + c
            pc = (note - cfg.root) % 12
            pads.append(NotePad(note, pc in scale, pc == 0))
        else:
            raise ValueError(f"Unknown note.layout {cfg.layout!r}; use in_key or chromatic")
    # Clamp out-of-range notes to "silent" pads rather than failing.
    return [p if 0 <= p.note <= 127 else NotePad(-1, False, False) for p in pads]


def scale_label(cfg) -> str:
    return f"{NOTE_NAMES[cfg.root]} {cfg.scale.replace('_', ' ')}"


# -- strips -------------------------------------------------------------------------
@dataclass(frozen=True)
class StripSpec:
    name: str
    cc: int
    initial: int


def strip_specs(cfg) -> list[StripSpec]:
    if not (len(cfg.names) == len(cfg.ccs) == len(cfg.initial)):
        raise ValueError("strips.names, strips.ccs and strips.initial must have the same length")
    for cc in cfg.ccs:
        if not 0 <= cc <= 119:
            raise ValueError(f"strips.ccs: {cc} is not a usable CC number (0-119)")
    return [StripSpec(n, int(cc), max(0, min(127, int(v)))) for n, cc, v in zip(cfg.names, cfg.ccs, cfg.initial)]
