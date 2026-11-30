"""
Controller events -> MIDI messages.

Phase 3 maps pad events to notes on one configurable channel; the pad grid
already holds the note per pad (Drum Rack layout or an explicit list from
config). Phase 4 adds per-mode channels, scales and touch-strip CC maps here,
so the MIDI engine itself never needs to know about controller modes.
"""

from __future__ import annotations

from dataclasses import dataclass

from controller.pad_grid import PadEvent


@dataclass(frozen=True)
class NoteAction:
    on: bool
    channel: int  # 0-15 (wire value)
    note: int
    velocity: int


class MidiMapping:
    def __init__(self, midi_cfg):
        if not 1 <= midi_cfg.pad_channel <= 16:
            raise ValueError(f"midi.pad_channel must be 1-16 (got {midi_cfg.pad_channel})")
        self.pad_channel = midi_cfg.pad_channel - 1

    def pad_event(self, ev: PadEvent) -> NoteAction:
        return NoteAction(ev.kind == "on", self.pad_channel, ev.note, ev.velocity if ev.kind == "on" else 0)
