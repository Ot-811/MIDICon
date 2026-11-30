"""
MIDI engine: the only component that talks to MIDI ports.

Responsibilities
* Open the output port chosen by name (or a virtual port where supported),
  plus an optional input port for Ableton's clock, and keep retrying in the
  background if either is missing or disappears, so loopMIDI / Ableton can
  start before or after AirPad.
* Send Note On / Note Off / Control Change from any thread (one lock).
* **Never leave a note stuck.** Every sounding note is tracked in a registry.
  A retrigger of a sounding note sends Note Off first; `panic()` turns off
  every registered note and then sends All Notes Off (CC 123) on every channel
  used; `stop()` calls it, and an atexit hook calls `stop()` as a last resort.
* Poll the input port on its own thread and pass messages (clock, start,
  stop, song position) to a callback, the Transport.

Messages are sent immediately on the calling thread (the engine thread for
gestures, the clock thread for quantized launches), so there is no queue hop.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from typing import Callable

import mido

from midi import midi_devices as devices

log = logging.getLogger(__name__)

# (port_name or None, virtual: bool) -> mido port
PortOpener = Callable[[str | None, bool], object]


class MidiEngine:
    def __init__(
        self,
        cfg,
        input_names: tuple[str, ...] = (),
        on_input: Callable[[object, float], None] | None = None,
        opener: PortOpener | None = None,
        lister: Callable[[], list[str]] | None = None,
        in_opener: Callable[[str], object] | None = None,
        in_lister: Callable[[], list[str]] | None = None,
    ):
        self.cfg = cfg
        self.input_names = tuple(input_names)
        self.on_input = on_input
        self._opener, self._lister = opener, lister
        self._in_opener, self._in_lister = in_opener, in_lister
        self._custom = opener is not None
        self.backend = "custom" if self._custom else ""
        self._port = None
        self._in_port = None
        self.port_name: str | None = None
        self.input_name: str | None = None
        self.status = "starting"  # starting | connected | no port | error | stopped
        self.available: list[str] = []
        self._lock = threading.RLock()
        self._in_lock = threading.Lock()
        self._active: set[tuple[int, int]] = set()  # (channel, note) sounding
        self._used_channels: set[int] = set()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._preferred: str | None = None
        self.sent = 0
        self.received = 0
        self.last_message = ""
        self._stopped = False
        self._warned_input = False

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "MidiEngine":
        if not self._custom:
            self.backend = devices.select_backend(self.cfg.backend)
        self._try_connect()
        for target, name in ((self._reconnect_loop, "midi-reconnect"), (self._input_loop, "midi-in")):
            th = threading.Thread(target=target, name=name, daemon=True)
            th.start()
            self._threads.append(th)
        atexit.register(self.stop)
        return self

    def stop(self) -> None:
        """All notes off, close the ports. Safe to call more than once."""
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        for th in self._threads:
            th.join(timeout=2.0)
        with self._lock:
            self.panic()
            self._close()
            self._close_input()
            self.status = "stopped"
        if not self._custom and self.backend:
            devices.shutdown(self.backend)

    # -- connection ----------------------------------------------------------
    def _list(self) -> list[str]:
        return self._lister() if self._lister else devices.list_outputs()

    def _list_inputs(self) -> list[str]:
        return self._in_lister() if self._in_lister else devices.list_inputs()

    def _open(self, name: str | None, virtual: bool):
        if self._opener:
            return self._opener(name, virtual)
        return mido.open_output(name, virtual=True) if virtual else mido.open_output(name)

    def _open_input(self, name: str):
        return self._in_opener(name) if self._in_opener else mido.open_input(name)

    def _try_connect(self) -> bool:
        with self._lock, self._in_lock:
            need_out = self._port is None
            need_in = bool(self.input_names) and self._in_port is None
            if not (need_out or need_in):
                return True
            # PortMidi only sees new ports after a restart, which would also
            # close open ports, so refresh only while nothing is open.
            if not self._custom and self._port is None and self._in_port is None:
                try:
                    devices.refresh(self.backend)
                except Exception:
                    log.exception("MIDI device refresh failed")
            if need_out:
                self._connect_output()
            if need_in:
                self._connect_input()
            return self._port is not None

    def _connect_output(self) -> None:
        try:
            self.available = self._list()
            # Never send notes into the clock port.
            candidates = [n for n in self.available if not any(w.lower() in n.lower() for w in self.input_names)]
            wanted = ((self._preferred,) if self._preferred else ()) + tuple(self.cfg.output_names)
            name = devices.find_output(wanted, candidates)
            virtual = False
            if name is None and self.cfg.use_virtual_port and (self._custom or devices.supports_virtual_ports(self.backend)):
                name, virtual = self.cfg.virtual_port_name, True
            if name is None:
                if self.status != "no port":
                    log.warning(
                        "No MIDI output matching %s. Available: %s. Create a loopMIDI port named 'AirPad'.",
                        list(self.cfg.output_names), self.available or "none",
                    )
                self.status = "no port"
                return
            self._port = self._open(name, virtual)
            self.port_name = name + (" (virtual)" if virtual else "")
            self.status = "connected"
            log.info("MIDI output connected: %s", self.port_name)
        except Exception as exc:
            if self.status != "error":
                log.error("Could not open MIDI output: %s", exc)
            self.status = "error"
            self._port = None

    def _connect_input(self) -> None:
        try:
            name = devices.find_output(self.input_names, self._list_inputs())
            if name is None:
                if not self._warned_input:
                    log.info("No MIDI clock input matching %s; using the internal clock", list(self.input_names))
                    self._warned_input = True
                return
            self._in_port = self._open_input(name)
            self.input_name = name
            self._warned_input = False
            log.info("MIDI clock input connected: %s", name)
        except Exception as exc:
            log.error("Could not open MIDI input: %s", exc)
            self._in_port = None

    def _reconnect_loop(self) -> None:
        while not self._stop.wait(self.cfg.reconnect_interval_s):
            if self._port is None or (self.input_names and self._in_port is None):
                self._try_connect()

    def _input_loop(self) -> None:
        while not self._stop.is_set():
            port = self._in_port
            if port is None:
                time.sleep(0.05)
                continue
            try:
                with self._in_lock:
                    msgs = list(port.iter_pending()) if self._in_port is port else []
            except Exception as exc:
                log.error("MIDI input failed (%s); will reconnect", exc)
                with self._in_lock:
                    self._close_input()
                continue
            # Dispatch outside the lock: listeners may send MIDI (quantized
            # launches), which takes the output lock.
            now = time.perf_counter()
            for msg in msgs:
                self.received += 1
                if self.on_input:
                    try:
                        self.on_input(msg, now)
                    except Exception:
                        log.exception("MIDI input handler failed")
            if not msgs:
                time.sleep(0.0005)  # ~1 ms polling; clock ticks are ~20 ms apart

    def _close(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except Exception:
                log.exception("Error closing MIDI port")
        self._port = None

    def _close_input(self) -> None:
        if self._in_port is not None:
            try:
                self._in_port.close()
            except Exception:
                log.exception("Error closing MIDI input")
        self._in_port = None
        self.input_name = None

    def next_port(self) -> str | None:
        """Switch to the next available output port (keyboard shortcut M)."""
        with self._lock:
            self.panic()
            self._close()
            ports = [n for n in self._list() if not any(w.lower() in n.lower() for w in self.input_names)]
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
            for ch in sorted(self._used_channels):
                self._send(mido.Message("control_change", channel=ch, control=123, value=0))

    @property
    def active_notes(self) -> frozenset:
        with self._lock:
            return frozenset(self._active)

    def status_text(self) -> tuple[str, str]:
        """(state, label) for the UI."""
        if self.status == "connected":
            return "ok", f"MIDI {self.port_name}"
        if self.status == "no port":
            return "warn", "MIDI NO PORT"
        if self.status == "error":
            return "error", "MIDI ERROR"
        return "off", f"MIDI {self.status.upper()}"


class NullMidi:
    """Stand-in when MIDI is disabled, so the controller code has no special cases."""

    connected = False

    def note_on(self, channel, note, velocity):
        pass

    def note_off(self, channel, note):
        pass

    def control_change(self, channel, control, value):
        pass

    def panic(self):
        pass


def wait_connected(engine: MidiEngine, timeout: float) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if engine.connected:
            return True
        time.sleep(0.05)
    return engine.connected
