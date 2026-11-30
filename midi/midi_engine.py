"""
MIDI engine: the only component that talks to a MIDI port.

Responsibilities
* Open the output port chosen by name (or a virtual port where supported),
  and keep retrying in the background if it is missing or disappears, so
  you can start loopMIDI / Ableton before or after AirPad.
* Send Note On / Note Off / Control Change from any thread (one lock).
* **Never leave a note stuck.** Every sounding note is tracked in a registry.
  A retrigger of a sounding note sends Note Off first; `panic()` turns off
  every registered note and then sends All Notes Off (CC 123) on every channel
  used; `stop()` calls it, and an atexit hook calls `stop()` as a last resort.

Messages are sent immediately on the calling thread (the engine thread for
gestures), so the tracking-to-MIDI path has no queue hop.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from typing import Callable

import mido

from controller.pad_grid import PadEvent
from midi import midi_devices as devices
from midi.midi_mapping import MidiMapping

log = logging.getLogger(__name__)

# (port_name or None, virtual: bool) -> mido output port
PortOpener = Callable[[str | None, bool], object]


class MidiEngine:
    def __init__(self, cfg, opener: PortOpener | None = None, lister: Callable[[], list[str]] | None = None):
        self.cfg = cfg
        self.mapping = MidiMapping(cfg)
        self._opener = opener
        self._lister = lister
        self.backend = "custom" if opener else ""
        self._port = None
        self.port_name: str | None = None
        self.status = "starting"  # starting | connected | no port | error | stopped
        self.available: list[str] = []
        self._lock = threading.RLock()
        self._active: set[tuple[int, int]] = set()  # (channel, note) sounding
        self._used_channels: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._preferred: str | None = None  # set by next_port()
        self.sent = 0
        self.last_message = ""
        self._stopped = False

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "MidiEngine":
        if self._opener is None:
            self.backend = devices.select_backend(self.cfg.backend)
        self._try_connect()
        self._thread = threading.Thread(target=self._reconnect_loop, name="midi-reconnect", daemon=True)
        self._thread.start()
        atexit.register(self.stop)
        return self

    def stop(self) -> None:
        """All notes off, close the port. Safe to call more than once."""
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        with self._lock:
            self.panic()
            self._close()
            self.status = "stopped"
        if self._opener is None and self.backend:
            devices.shutdown(self.backend)

    # -- connection ----------------------------------------------------------
    def _list(self) -> list[str]:
        return self._lister() if self._lister else devices.list_outputs()

    def _open(self, name: str | None, virtual: bool):
        if self._opener:
            return self._opener(name, virtual)
        if virtual:
            return mido.open_output(name, virtual=True)
        return mido.open_output(name)

    def _try_connect(self) -> bool:
        with self._lock:
            if self._port is not None:
                return True
            try:
                if self._opener is None:
                    devices.refresh(self.backend)
                self.available = self._list()
                wanted = ((self._preferred,) if self._preferred else ()) + tuple(self.cfg.output_names)
                name = devices.find_output(wanted, self.available)
                virtual = False
                if name is None and self.cfg.use_virtual_port and (
                    self._opener is not None or devices.supports_virtual_ports(self.backend)
                ):
                    name, virtual = self.cfg.virtual_port_name, True
                if name is None:
                    if self.status != "no port":
                        log.warning(
                            "No MIDI output matching %s. Available: %s. Create a loopMIDI port named 'AirPad'.",
                            list(self.cfg.output_names), self.available or "none",
                        )
                    self.status = "no port"
                    return False
                self._port = self._open(name, virtual)
                self.port_name = name + (" (virtual)" if virtual else "")
                self.status = "connected"
                log.info("MIDI output connected: %s", self.port_name)
                return True
            except Exception as exc:
                if self.status != "error":
                    log.error("Could not open MIDI output: %s", exc)
                self.status = "error"
                self._port = None
                return False

    def _reconnect_loop(self) -> None:
        while not self._stop.wait(self.cfg.reconnect_interval_s):
            if self._port is None:
                self._try_connect()

    def _close(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except Exception:
                log.exception("Error closing MIDI port")
        self._port = None

    def next_port(self) -> str | None:
        """Switch to the next available output port (keyboard shortcut M)."""
        with self._lock:
            self.panic()
            self._close()
            if self._opener is None:
                devices.refresh(self.backend)
            ports = self._list()
            if not ports:
                self._preferred = None
            else:
                cur = self.port_name.removesuffix(" (virtual)") if self.port_name else None
                i = ports.index(cur) + 1 if cur in ports else 0
                self._preferred = ports[i % len(ports)]
            self.status = "no port"
            self._try_connect()
            return self.port_name

    @property
    def connected(self) -> bool:
        return self._port is not None

    # -- sending -------------------------------------------------------------
    def _send(self, msg: mido.Message) -> bool:
        # Caller holds the lock.
        if self._port is None:
            return False
        try:
            self._port.send(msg)
            self.sent += 1
            self.last_message = str(msg)
            return True
        except Exception as exc:
            log.error("MIDI send failed (%s); will reconnect", exc)
            self._close()
            self.status = "error"
            # The receiver lost the port too; forget what it was holding.
            self._active.clear()
            return False

    def note_on(self, channel: int, note: int, velocity: int) -> None:
        with self._lock:
            key = (channel, note)
            if key in self._active:  # retrigger: close the previous note first
                self._send_note_off(channel, note)
            if self._send(mido.Message("note_on", channel=channel, note=note, velocity=max(1, min(127, velocity)))):
                self._active.add(key)
                self._used_channels.add(channel)

    def note_off(self, channel: int, note: int) -> None:
        with self._lock:
            self._send_note_off(channel, note)

    def _send_note_off(self, channel: int, note: int) -> None:
        if self.cfg.note_off_mode == "velocity_zero":
            msg = mido.Message("note_on", channel=channel, note=note, velocity=0)
        else:
            msg = mido.Message("note_off", channel=channel, note=note, velocity=0)
        self._send(msg)
        self._active.discard((channel, note))

    def control_change(self, channel: int, control: int, value: int) -> None:
        with self._lock:
            if self._send(mido.Message("control_change", channel=channel, control=control, value=max(0, min(127, value)))):
                self._used_channels.add(channel)

    def panic(self) -> None:
        """Note Off for every sounding note, then All Notes Off on each used channel."""
        with self._lock:
            for channel, note in sorted(self._active):
                self._send_note_off(channel, note)
            self._active.clear()
            for ch in sorted(self._used_channels | {self.mapping.pad_channel}):
                self._send(mido.Message("control_change", channel=ch, control=123, value=0))

    @property
    def active_notes(self) -> frozenset:
        with self._lock:
            return frozenset(self._active)

    # -- controller events ----------------------------------------------------
    def handle_pad_event(self, ev: PadEvent) -> None:
        action = self.mapping.pad_event(ev)
        if action.on:
            self.note_on(action.channel, action.note, action.velocity)
        else:
            self.note_off(action.channel, action.note)

    def status_text(self) -> tuple[str, str]:
        """(state, label) for the UI."""
        if self.status == "connected":
            return "ok", f"MIDI {self.port_name}"
        if self.status == "no port":
            return "warn", "MIDI NO PORT"
        if self.status == "error":
            return "error", "MIDI ERROR"
        return "off", f"MIDI {self.status.upper()}"


def wait_connected(engine: MidiEngine, timeout: float) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if engine.connected:
            return True
        time.sleep(0.05)
    return engine.connected
