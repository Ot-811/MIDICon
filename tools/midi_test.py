"""
MIDI connection test, no camera needed. Run from the project folder:

    python tools/midi_test.py            # plays the 16 pad notes once, then a short beat
    python tools/midi_test.py --list     # just list MIDI outputs
    python tools/midi_test.py --port "loopMIDI Port"

Use it to confirm Ableton receives AirPad's notes (the track's MIDI input
indicator blinks and the Drum Rack plays) before testing with gestures.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config  # noqa: E402
from midi import midi_devices  # noqa: E402
from midi.midi_engine import MidiEngine, wait_connected  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--port", help="output port name (or part of it)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config()
    if args.port:
        cfg.midi.output_names = (args.port, *cfg.midi.output_names)

    if args.list:
        backend = midi_devices.select_backend(cfg.midi.backend)
        print(f"backend: {backend}")
        for n in midi_devices.list_outputs():
            print("  ", n)
        midi_devices.shutdown(backend)
        return 0

    midi = MidiEngine(cfg.midi).start()
    if not wait_connected(midi, 3.0):
        print("No MIDI output found. Start loopMIDI and add a port named 'AirPad', then try again.")
        print("Available outputs:", midi.available or "none")
        midi.stop()
        return 1
    ch = cfg.midi.pad_channel - 1
    print(f"Sending to '{midi.port_name}' on channel {cfg.midi.pad_channel} ({midi.backend} backend)")
    try:
        base = cfg.controller.base_note
        n = cfg.controller.rows * cfg.controller.cols
        print(f"1/2  Pad notes {base}-{base + n - 1}, one by one")
        for note in range(base, base + n):
            midi.note_on(ch, note, 100)
            time.sleep(0.12)
            midi.note_off(ch, note)
            time.sleep(0.03)
        print("2/2  Two bars of kick / snare / hat at 110 BPM")
        step = 60 / 110 / 2
        kick, snare, hat = base, base + 2, base + 6  # C1, D1, F#1 in a Drum Rack
        for i in range(16):
            notes = [hat] + ([kick] if i % 4 == 0 else []) + ([snare] if i % 4 == 2 else [])
            for note in notes:
                midi.note_on(ch, note, 110 if note != hat else 70)
            time.sleep(step * 0.5)
            for note in notes:
                midi.note_off(ch, note)
            time.sleep(step * 0.5)
        print(f"Done: {midi.sent} messages sent, notes still on: {len(midi.active_notes)}")
    finally:
        midi.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
