"""
Musical clock (transport) at 24 ticks per quarter note.

Two sources, one interface:

* **External**: Ableton's MIDI clock. Ableton sends Start / Stop / Continue,
  Song Position Pointer and 24 clock ticks per beat to the "AirPad Sync" port
  (Settings > Link, Tempo & MIDI > Out: AirPad Sync > Sync on). AirPad counts
  ticks, so its bar lines are Ableton's bar lines, and its tempo follows
  Ableton's, including tempo changes.
* **Internal**: a free-running clock thread at the configured BPM, used when
  no external clock is arriving (e.g. Ableton is stopped or not set up). It
  schedules each tick against absolute `perf_counter` deadlines, so it does
  not drift.

Subscribers get `on_tick(tick, source)` on the clock's thread for every tick.
The launch quantizer (drum mode) and the step sequencer (Phase 5) use this.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

PPQN = 24
QUANTIZE_TICKS_PER_BEAT = {"1/16": 6, "1/8": 12, "1/4": 24, "1/2": 48}


def quantize_ticks(name: str, beats_per_bar: int) -> int:
    """Grid size in ticks for a quantize setting ("off" -> 0)."""
    name = name.lower()
    if name == "off":
        return 0
    if name == "bar":
        return PPQN * beats_per_bar
    if name in QUANTIZE_TICKS_PER_BEAT:
        return QUANTIZE_TICKS_PER_BEAT[name]
    raise ValueError(f"Unknown quantize {name!r}; use off, 1/16, 1/8, 1/4, 1/2 or bar")


TickListener = Callable[[int, str], None]


class Transport:
    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.source not in ("auto", "external", "internal"):
            raise ValueError(f"clock.source must be auto, external or internal (got {cfg.source!r})")
        if cfg.bpm <= 0 or cfg.beats_per_bar <= 0:
            raise ValueError("clock.bpm and clock.beats_per_bar must be positive")
        self.internal_bpm = float(cfg.bpm)
        self._lock = threading.RLock()
        self._listeners: list[TickListener] = []
        # internal
        self._int_tick = 0
        # external
        self._ext_tick = 0
        self._ext_running = False
        self._ext_last_tick_t = float("-inf")
        self._ext_interval = 60.0 / (120.0 * PPQN)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "Transport":
        self._thread = threading.Thread(target=self._internal_loop, name="clock", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def subscribe(self, fn: TickListener) -> None:
        self._listeners.append(fn)

    # -- state ---------------------------------------------------------------
    @property
    def ticks_per_bar(self) -> int:
        return PPQN * self.cfg.beats_per_bar

    def external_active(self, now: float | None = None) -> bool:
        if self.cfg.source == "internal":
            return False
        now = time.perf_counter() if now is None else now
        return self._ext_running and now - self._ext_last_tick_t < self.cfg.external_timeout_s

    @property
    def source(self) -> str:
        return "external" if self.external_active() else "internal"

    @property
    def tick(self) -> int:
        return self._ext_tick if self.external_active() else self._int_tick

    @property
    def bpm(self) -> float:
        if self.external_active():
            return 60.0 / (self._ext_interval * PPQN)
        return self.internal_bpm

    def position(self) -> tuple[int, int, int]:
        """(bar, beat, sixteenth), 1-based, for display."""
        t = self.tick
        bar = t // self.ticks_per_bar + 1
        beat = (t % self.ticks_per_bar) // PPQN + 1
        six = (t % PPQN) // 6 + 1
        return bar, beat, six

    def beat_phase(self) -> float:
        """0..1 position inside the current beat (for blinking UI)."""
        return (self.tick % PPQN) / PPQN

    def set_bpm(self, bpm: float) -> None:
        self.internal_bpm = max(20.0, min(300.0, bpm))

    # -- tick fan-out ----------------------------------------------------------
    def _emit(self, tick: int, source: str) -> None:
        for fn in self._listeners:
            try:
                fn(tick, source)
            except Exception:
                log.exception("Clock listener failed")

    def _internal_loop(self) -> None:
        next_t = time.perf_counter()
        while not self._stop.is_set():
            interval = 60.0 / (self.internal_bpm * PPQN)
            next_t += interval
            delay = next_t - time.perf_counter()
            if delay > 0:
                # time.sleep is high-resolution on Windows since Python 3.11
                # (Event.wait is not: it rounds to the 15.6 ms system tick).
                time.sleep(delay)
            if time.perf_counter() - next_t > 0.25:  # fell far behind (sleep/suspend): resync
                next_t = time.perf_counter()
            with self._lock:
                self._int_tick += 1
                tick = self._int_tick
            if not self.external_active():
                self._emit(tick, "internal")

    # -- external MIDI clock -----------------------------------------------------
    def handle_midi(self, msg, now: float | None = None) -> None:
        """Feed MIDI input messages (from the sync port)."""
        if self.cfg.source == "internal":
            return
        now = time.perf_counter() if now is None else now
        t = msg.type
        if t == "clock":
            with self._lock:
                if not self._ext_running:
                    # Clock without Start (e.g. AirPad started mid-song): follow it anyway.
                    self._ext_running = True
                else:
                    dt = now - self._ext_last_tick_t
                    if 0 < dt < 0.1:
                        self._ext_interval = 0.9 * self._ext_interval + 0.1 * dt
                self._ext_last_tick_t = now
                self._ext_tick += 1
                tick = self._ext_tick
            self._emit(tick, "external")
        elif t == "start":
            with self._lock:
                # The first clock after Start is tick 0 (the downbeat); we count
                # from -1 so it lands exactly on bar 1.
                self._ext_tick = -1
                self._ext_running = True
                self._ext_last_tick_t = now
        elif t == "continue":
            with self._lock:
                self._ext_running = True
                self._ext_last_tick_t = now
        elif t == "stop":
            with self._lock:
                self._ext_running = False
            log.info("External clock stopped; using the internal clock")
        elif t == "songpos":
            with self._lock:
                self._ext_tick = msg.pos * 6 - 1  # SPP counts 16ths (6 ticks)
