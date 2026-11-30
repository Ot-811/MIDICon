"""
MIDI backend and port discovery.

Mido supports several backends. AirPad uses:

* **python-rtmidi** when it is installed: low overhead, and on macOS/Linux it
  can create a *virtual* port that Ableton sees directly.
* **PortMidi through pygame.midi** otherwise. Pygame is already a dependency,
  so this needs no extra install, and it is the only option on Windows with
  Python 3.13 today (python-rtmidi has no 3.13 Windows wheel). Windows has no
  virtual ports in either backend, so a loopback driver (loopMIDI or Windows
  MIDI Services) provides the port Ableton listens to.

Ports are always chosen by (part of) their name, never by index, because
indices change whenever a device is plugged in.
"""

from __future__ import annotations

import importlib.util
import logging
import sys

import mido

log = logging.getLogger(__name__)

BACKENDS = {"rtmidi": "mido.backends.rtmidi", "pygame": "mido.backends.pygame"}


def rtmidi_available() -> bool:
    return importlib.util.find_spec("rtmidi") is not None


def select_backend(name: str = "auto") -> str:
    """Activate a Mido backend and return its short name ("rtmidi" or "pygame")."""
    name = name.lower()
    if name == "auto":
        name = "rtmidi" if rtmidi_available() else "pygame"
    if name not in BACKENDS:
        raise ValueError(f"Unknown MIDI backend {name!r}; use auto, rtmidi or pygame")
    mido.set_backend(BACKENDS[name], load=True)
    log.info("MIDI backend: %s", name)
    return name


def supports_virtual_ports(backend: str) -> bool:
    return backend == "rtmidi" and not sys.platform.startswith("win")


def refresh(backend: str) -> None:
    """Make newly created ports visible.

    PortMidi only enumerates devices when it initialises, so a loopMIDI port
    created after AirPad started is invisible until pygame.midi restarts.
    Only call this while no port is open.
    """
    if backend == "pygame":
        from pygame import midi

        if midi.get_init():
            midi.quit()
        midi.init()


def shutdown(backend: str) -> None:
    if backend == "pygame":
        from pygame import midi

        if midi.get_init():
            midi.quit()


def list_outputs() -> list[str]:
    try:
        return list(dict.fromkeys(mido.get_output_names()))  # unique, keep order
    except Exception:
        log.exception("Could not list MIDI outputs")
        return []


def list_inputs() -> list[str]:
    try:
        return list(dict.fromkeys(mido.get_input_names()))
    except Exception:
        log.exception("Could not list MIDI inputs")
        return []


def find_output(wanted: tuple[str, ...] | list[str], available: list[str]) -> str | None:
    """First available port whose name contains one of `wanted` (case-insensitive, in priority order)."""
    for w in wanted:
        for name in available:
            if w.lower() in name.lower():
                return name
    return None
