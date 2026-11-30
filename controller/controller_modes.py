"""
Controller modes and the Controller that switches between them.

Modes (cycle with the two-finger "V" gesture, Tab, or keys 1-4):

* **Session**: Ableton Session View. 8x8 clip slots inside the red box, a
  scene-launch column on the right, a track-stop row at the bottom and
  "stop all" in the corner. Pads show each clip's colour and whether it is
  playing, queued or recording (fed back by the AirPad control-surface
  script). Ableton's launch quantization starts clips on the next bar.
* **Drum**: 8x8 Drum Rack pads (4x4 quadrants, Push/APC style). Optional
  launch quantization and latch: with the defaults (bar + latch) a pinch
  starts the pad on the next bar line and it keeps playing until you pinch it
  again (stops on the next bar), which suits loops in a Drum Rack.
* **Note**: a melodic instrument in any scale/key/octave, in-key or chromatic.
* **Strips**: 8 touch strips sending CCs (volume, pan, reverb, ...).

Every mode receives the same inputs (hover cursors, pinch start/end, clock
ticks) and talks to MIDI through the same output object, so modes never touch
cameras or ports. One re-entrant lock serialises the engine thread
(gestures), the clock thread (quantized launches) and the UI thread (mouse,
keys).

Latched drum pads keep playing when you switch modes, so you can start loops
and then go to the strips page to ride the filter. Momentary notes are
released on every mode switch.
"""

from __future__ import annotations

import colorsys
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

from controller.pad_grid import PadGrid, PadView
from controller.touch_strips import StripView, TouchStrips
from midi import session_protocol as sp
from midi.clock import Transport, quantize_ticks
from midi.midi_mapping import (
    NOTE_NAMES, SCALE_ORDER, channel_index, drum_block, drum_notes, note_layout, note_name, scale_label, strip_specs,
)

log = logging.getLogger(__name__)

MODE_ORDER = ("session", "drum", "note", "strips")
QUANTIZE_ORDER = ("off", "1/16", "1/8", "1/4", "1/2", "bar")


def hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h % 1.0, s, v))


@dataclass(frozen=True)
class LogEntry:
    text: str
    kind: str  # "on", "off", "cc", "info"
    latency_ms: float | None


@dataclass(frozen=True)
class ControllerView:
    mode: str
    info: str
    rows: int
    cols: int
    pads: tuple[PadView, ...]
    strips: tuple[StripView, ...]
    log: tuple[LogEntry, ...]
    bpm: float
    clock_source: str
    position: tuple[int, int, int]
    beat_phase: float
    session_connected: bool


# ---------------------------------------------------------------------------------
class Mode:
    name = "mode"
    has_pads = True

    def __init__(self, ctl: "Controller"):
        self.ctl = ctl
        self.grid: PadGrid | None = None

    def layout(self) -> None: ...
    def enter(self) -> None: ...
    def leave(self, t: float) -> None: ...
    def press(self, owner, cursor, t: float, frame_ts: float | None) -> None: ...
    def release(self, owner, t: float, frame_ts: float | None) -> None: ...
    def drag(self, owner, cursor, frame_ts: float | None) -> None: ...
    def on_tick(self, tick: int) -> None: ...
    def refresh(self, now: float) -> None: ...
    def panic(self, t: float) -> None: ...

    def info(self) -> str:
        return ""

    def pad_index(self, owner, cursor) -> int | None:
        return self.grid.pad_at(cursor, self.grid.hovered_pad(owner), self.ctl.icfg.hover_margin)


class PadMode(Mode):
    """Momentary pads: Note On while pinched, Note Off on release."""

    channel = 0

    def press(self, owner, cursor, t, frame_ts):
        ev = self.grid.press(self.pad_index(owner, cursor), owner, t, self.ctl.velocity)
        if ev:
            self.ctl.out.note_on(self.channel, ev.note, ev.velocity)
            self.ctl.log_note(True, self.channel, ev.note, ev.velocity, owner, frame_ts)

    def release(self, owner, t, frame_ts):
        for ev in self.grid.release(owner, t):
            self.ctl.out.note_off(self.channel, ev.note)
            self.ctl.log_note(False, self.channel, ev.note, 0, owner, frame_ts)

    def leave(self, t):
        for owner in list({o for p in self.grid.pads for o in p.held_by}):
            self.release(owner, t, None)

    def panic(self, t):
        self.grid.release_all(t)


# ---------------------------------------------------------------------------------
class SessionMode(PadMode):
    name = "session"

    def __init__(self, ctl):
        super().__init__(ctl)
        self.state = ctl.session
        self.grid = PadGrid(9, 9)
        self.channel = sp.CHANNEL
        self._cmd = []
        labels = []
        for i in range(81):
            r, c = divmod(i, 9)
            if r < 8 and c < 8:
                self._cmd.append(sp.CLIP_BASE + r * 8 + c)
                labels.append("")
            elif r < 8:
                self._cmd.append(sp.SCENE_BASE + r)
                labels.append(f"▶ {r + 1}")
            elif c < 8:
                self._cmd.append(sp.TRACK_STOP_BASE + c)
                labels.append("■")
            else:
                self._cmd.append(sp.STOP_ALL)
                labels.append("STOP ALL")
        self._labels = labels

    def layout(self):
        self.grid.set_layout(self._cmd, [(40, 40, 46)] * 81, self._labels)

    def enter(self):
        self.command(sp.REFRESH)

    def command(self, note: int) -> None:
        self.ctl.out.note_on(self.channel, note, 127)
        self.ctl.out.note_off(self.channel, note)

    def refresh(self, now):
        """Recolour pads from Ableton's feedback; map states onto playing/queued."""
        g = self.grid
        with g._lock:
            for i, pad in enumerate(g.pads):
                note = self._cmd[i]
                if note == sp.STOP_ALL:
                    pad.color, pad.playing, pad.queued = (200, 40, 40), False, ""
                    continue
                st = self.state.get(note)
                col = st.color
                if sp.CLIP_BASE <= note < sp.SCENE_BASE:
                    if st.state == sp.NONE:
                        col, playing, queued = (14, 14, 16), False, ""
                    elif st.state == sp.EMPTY:
                        col, playing, queued = tuple(int(c * 0.18) for c in col), False, ""
                    elif st.state == sp.SLOT_TRIGGERED:
                        playing, queued = False, "start"
                    else:
                        playing = st.state in (sp.PLAYING, sp.RECORDING)
                        queued = "start" if st.state == sp.TRIGGERED else ""
                        if st.state == sp.RECORDING:
                            col = (235, 40, 40)
                elif note < sp.TRACK_STOP_BASE:  # scene
                    playing, queued = False, "start" if st.state == sp.TRIGGERED else ""
                    if st.state == sp.NONE:
                        col = (14, 14, 16)
                else:  # track stop
                    playing = st.state == sp.TRACK_PLAYING
                    queued = "stop" if st.state == sp.TRACK_STOPPING else ""
                    col = (14, 14, 16) if st.state == sp.TRACK_NONE else tuple(int(c * 0.6) for c in col)
                pad.color, pad.playing, pad.queued = col, playing, queued

    def info(self):
        s = self.state
        if not s.connected(time.perf_counter()):
            return "waiting for Ableton (select AirPad as Control Surface)"
        return f"tracks {s.track_offset + 1}-{s.track_offset + 8} · scenes {s.scene_offset + 1}-{s.scene_offset + 8}" + (
            " · ▶ playing" if s.playing else "")

    def log_label(self, note: int) -> str:
        if note < sp.SCENE_BASE:
            r, c = divmod(note, 8)
            return f"clip T{self.state.track_offset + c + 1} S{self.state.scene_offset + r + 1}"
        if note < sp.TRACK_STOP_BASE:
            return f"scene {self.state.scene_offset + note - sp.SCENE_BASE + 1}"
        if note < sp.STOP_ALL:
            return f"stop T{self.state.track_offset + note - sp.TRACK_STOP_BASE + 1}"
        return "stop all"

    def press(self, owner, cursor, t, frame_ts):
        idx = self.pad_index(owner, cursor)
        ev = self.grid.press(idx, owner, t, 127)
        if ev:
            self.command(ev.note)
            self.ctl.add_log(self.log_label(ev.note), "on", frame_ts)

    def release(self, owner, t, frame_ts):
        self.grid.release(owner, t)  # commands are one-shot; nothing to send


# ---------------------------------------------------------------------------------
class DrumMode(PadMode):
    name = "drum"

    def __init__(self, ctl):
        super().__init__(ctl)
        c = ctl.cfg
        self.dcfg = c.drum
        self.grid = PadGrid(c.controller.rows, c.controller.cols)
        self.channel = channel_index(c.drum.channel, "drum.channel")
        self.quantize = c.drum.launch_quantize
        quantize_ticks(self.quantize, c.clock.beats_per_bar)  # validate
        self.latch = c.drum.latch
        self._notes = drum_notes(c.drum, self.grid.rows, self.grid.cols)
        self._momentary_q: dict[object, int] = {}  # owner -> pad queued while held (quantized, no latch)

    def layout(self):
        rows, cols = self.grid.rows, self.grid.cols
        colors = []
        hues = (0.0, 0.08, 0.55, 0.78, 0.33, 0.14, 0.62, 0.9)
        for i in range(rows * cols):
            block = drum_block(i, rows, cols)
            colors.append(hsv(hues[block % len(hues)], 0.85, 1.0))
        self.grid.set_layout(self._notes, colors)

    @property
    def grid_ticks(self) -> int:
        return quantize_ticks(self.quantize, self.ctl.transport.cfg.beats_per_bar)

    def info(self):
        q = "instant" if self.quantize == "off" else f"launch on {self.quantize}"
        return f"{q} · {'latch' if self.latch else 'hold'} · ch {self.channel + 1}"

    def _start(self, idx: int, owner, frame_ts):
        pad = self.grid.pad(idx)
        self.ctl.out.note_on(self.channel, pad.note, self.ctl.velocity)
        self.grid.set_playing(idx, True, time.perf_counter())
        self.ctl.log_note(True, self.channel, pad.note, self.ctl.velocity, owner, frame_ts)

    def _stop(self, idx: int, owner, frame_ts):
        pad = self.grid.pad(idx)
        self.ctl.out.note_off(self.channel, pad.note)
        self.grid.set_playing(idx, False)
        self.ctl.log_note(False, self.channel, pad.note, 0, owner, frame_ts)

    def press(self, owner, cursor, t, frame_ts):
        if self.quantize == "off" and not self.latch:
            return super().press(owner, cursor, t, frame_ts)
        idx = self.pad_index(owner, cursor)
        if idx is None or self.grid.pad(idx).note < 0:
            return
        pad = self.grid.pad(idx)
        quantized = self.grid_ticks > 0
        if self.latch:
            if pad.queued:  # second pinch on a queued pad cancels it
                self.grid.set_queued(idx, "")
                self.ctl.add_log(f"cancel {note_name(pad.note)}", "info", frame_ts)
            elif pad.playing:
                if quantized:
                    self.grid.set_queued(idx, "stop")
                    self.ctl.add_log(f"stop {note_name(pad.note)} at next {self.quantize}", "info", frame_ts)
                else:
                    self._stop(idx, owner, frame_ts)
            elif quantized:
                self.grid.set_queued(idx, "start")
                self.ctl.add_log(f"{note_name(pad.note)} queued for next {self.quantize}", "info", frame_ts)
            else:
                self._start(idx, owner, frame_ts)
        else:  # quantized but momentary: starts on the grid, stops on release
            self.grid.set_queued(idx, "start")
            self._momentary_q[owner] = idx

    def release(self, owner, t, frame_ts):
        if self.quantize == "off" and not self.latch:
            return super().release(owner, t, frame_ts)
        if not self.latch and owner in self._momentary_q:
            idx = self._momentary_q.pop(owner)
            pad = self.grid.pad(idx)
            if pad.queued:
                self.grid.set_queued(idx, "")  # released before the grid line: never sounded
            elif pad.playing:
                self._stop(idx, owner, frame_ts)

    def leave(self, t):
        # Latched/queued loops keep going across mode switches; only momentary
        # holds end.
        if self.quantize == "off" and not self.latch:
            return super().leave(t)
        for owner in list(self._momentary_q):
            self.release(owner, t, None)

    def on_tick(self, tick):
        gt = self.grid_ticks
        if gt <= 0 or tick % gt:
            return
        for pad in self.grid.pads:
            if pad.queued == "start":
                self._start(pad.index, "clock", None)
            elif pad.queued == "stop":
                self._stop(pad.index, "clock", None)

    def panic(self, t):
        self._momentary_q.clear()
        self.grid.release_all(t)

    def cycle_quantize(self) -> str:
        i = QUANTIZE_ORDER.index(self.quantize) if self.quantize in QUANTIZE_ORDER else 0
        self.quantize = QUANTIZE_ORDER[(i + 1) % len(QUANTIZE_ORDER)]
        return self.quantize

    def toggle_latch(self) -> bool:
        # Stop anything latched so no note is orphaned by the behaviour change.
        for idx in self.grid.playing_pads():
            self._stop(idx, "mode", None)
        for p in self.grid.pads:
            p.queued = ""
        self._momentary_q.clear()
        self.latch = not self.latch
        return self.latch


# ---------------------------------------------------------------------------------
class NoteMode(PadMode):
    name = "note"

    def __init__(self, ctl):
        super().__init__(ctl)
        c = ctl.cfg
        self.ncfg = c.note
        self.grid = PadGrid(c.controller.rows, c.controller.cols)
        self.channel = channel_index(c.note.channel, "note.channel")
        note_layout(self.ncfg, self.grid.rows, self.grid.cols)  # validate

    def layout(self):
        pads = note_layout(self.ncfg, self.grid.rows, self.grid.cols)
        colors = []
        for p in pads:
            if p.note < 0:
                colors.append((14, 14, 16))
            elif p.is_root:
                colors.append((40, 140, 255))
            elif p.in_scale:
                colors.append((225, 225, 235))
            else:
                colors.append((70, 70, 80))
        self.grid.set_layout([p.note for p in pads], colors)

    def info(self):
        lay = "in key" if self.ncfg.layout == "in_key" else "chromatic"
        return f"{scale_label(self.ncfg)} · octave {self.ncfg.octave} · {lay} · ch {self.channel + 1}"

    def change(self, octave: int = 0, root: int = 0, next_scale: bool = False, toggle_layout: bool = False) -> None:
        self.leave(time.perf_counter())
        n = self.ncfg
        n.octave = max(-2, min(8, n.octave + octave))
        n.root = (n.root + root) % 12
        if next_scale:
            n.scale = SCALE_ORDER[(SCALE_ORDER.index(n.scale) + 1) % len(SCALE_ORDER)]
        if toggle_layout:
            n.layout = "chromatic" if n.layout == "in_key" else "in_key"
        self.layout()


# ---------------------------------------------------------------------------------
class StripsMode(Mode):
    name = "strips"
    has_pads = False

    def __init__(self, ctl):
        super().__init__(ctl)
        s = ctl.cfg.strips
        self.channel = channel_index(s.channel, "strips.channel")
        self.strips = TouchStrips(strip_specs(s), s.mode, s.relative_sensitivity)

    def info(self):
        return f"pinch a strip and move up/down · CC on ch {self.channel + 1}"

    def _send(self, change, owner, frame_ts):
        if change:
            idx, cc, value = change
            self.ctl.out.control_change(self.channel, cc, value)
            self.ctl.add_log(f"CC{cc:<3d} {self.strips.specs[idx].name:<7} {value:3d}", "cc", frame_ts)

    def press(self, owner, cursor, t, frame_ts):
        self._send(self.strips.grab(owner, cursor), owner, frame_ts)

    def drag(self, owner, cursor, frame_ts):
        self._send(self.strips.move(owner, cursor), owner, frame_ts)

    def release(self, owner, t, frame_ts):
        self.strips.release(owner)

    def leave(self, t):
        self.strips.release_all()

    def panic(self, t):
        self.strips.release_all()


# ---------------------------------------------------------------------------------
class Controller:
    def __init__(self, cfg, out, transport: Transport, session: sp.SessionState | None = None):
        self.cfg = cfg
        self.icfg = cfg.interaction
        self.out = out
        self.transport = transport
        self.session = session or sp.SessionState()
        self.velocity = max(1, min(127, cfg.controller.default_velocity))
        self._lock = threading.RLock()
        self._log: deque = deque(maxlen=10)
        self.modes: dict[str, Mode] = {
            "session": SessionMode(self),
            "drum": DrumMode(self),
            "note": NoteMode(self),
            "strips": StripsMode(self),
        }
        for m in self.modes.values():
            m.layout()
        start = cfg.controller.start_mode
        if start not in self.modes:
            raise ValueError(f"controller.start_mode must be one of {', '.join(self.modes)}")
        self.mode: Mode = self.modes[start]
        self._pressed: set = set()  # owners currently pressing
        transport.subscribe(self.on_tick)
        self.mode.enter()

    # -- logging ---------------------------------------------------------------
    def add_log(self, text: str, kind: str, frame_ts: float | None) -> None:
        lat = (time.perf_counter() - frame_ts) * 1000.0 if frame_ts is not None else None
        self._log.appendleft(LogEntry(text, kind, lat))

    def log_note(self, on: bool, ch: int, note: int, vel: int, owner, frame_ts) -> None:
        txt = f"{'ON ' if on else 'off'} {note_name(note):>4} {note:3d}" + (f" v{vel}" if on else "") + f" ch{ch + 1}"
        self.add_log(txt, "on" if on else "off", frame_ts if on else None)

    # -- modes -------------------------------------------------------------------
    def set_mode(self, name: str) -> None:
        with self._lock:
            if name not in self.modes or self.modes[name] is self.mode:
                return
            t = time.perf_counter()
            self.mode.leave(t)
            self._pressed.clear()
            self.mode = self.modes[name]
            self.mode.enter()
            self.add_log(f"mode → {name.upper()}", "info", None)
            log.info("Mode: %s", name)

    def next_mode(self) -> None:
        with self._lock:
            i = MODE_ORDER.index(self.mode.name)
            self.set_mode(MODE_ORDER[(i + 1) % len(MODE_ORDER)])

    # -- input from gestures / mouse ------------------------------------------------
    def hover(self, owner, cursor) -> None:
        with self._lock:
            if self.mode.has_pads:
                self.mode.grid.set_hover(owner, cursor, self.icfg.hover_margin)

    def clear_hover(self, keep: set) -> None:
        with self._lock:
            for m in self.modes.values():
                if m.grid is not None:
                    m.grid.clear_hover(keep)

    def press(self, owner, cursor, frame_ts: float | None = None) -> None:
        with self._lock:
            self._pressed.add(owner)
            self.mode.press(owner, cursor, time.perf_counter(), frame_ts)

    def drag(self, owner, cursor, frame_ts: float | None = None) -> None:
        with self._lock:
            if owner in self._pressed:
                self.mode.drag(owner, cursor, frame_ts)

    def release(self, owner, frame_ts: float | None = None) -> None:
        with self._lock:
            if owner in self._pressed:
                self._pressed.discard(owner)
                self.mode.release(owner, time.perf_counter(), frame_ts)

    def on_tick(self, tick: int, source: str) -> None:
        with self._lock:
            for m in self.modes.values():  # latched drum loops run in any mode
                m.on_tick(tick)

    def panic(self) -> None:
        """Stop everything immediately (key P, shutdown)."""
        with self._lock:
            t = time.perf_counter()
            for m in self.modes.values():
                m.panic(t)
            self._pressed.clear()
            self.out.panic()
            self.add_log("panic: all notes off", "info", None)

    # -- keyboard helpers ------------------------------------------------------------
    def session_command(self, note: int) -> None:
        with self._lock:
            self.modes["session"].command(note)

    def arrow(self, dx: int, dy: int, page: bool = False) -> None:
        with self._lock:
            if self.mode.name == "note":
                self.mode.change(octave=-dy, root=dx)
            else:
                if dy:
                    base = (sp.PAGE_UP, sp.PAGE_DOWN) if page else (sp.NAV_UP, sp.NAV_DOWN)
                    self.session_command(base[0] if dy < 0 else base[1])
                if dx:
                    base = (sp.PAGE_LEFT, sp.PAGE_RIGHT) if page else (sp.NAV_LEFT, sp.NAV_RIGHT)
                    self.session_command(base[0] if dx < 0 else base[1])

    # -- views -----------------------------------------------------------------------
    def view(self) -> ControllerView:
        with self._lock:
            now = time.perf_counter()
            m = self.mode
            m.refresh(now)
            pads = m.grid.views(now) if m.grid is not None else ()
            strips = self.modes["strips"].strips.views()
            rows, cols = (m.grid.rows, m.grid.cols) if m.grid is not None else (1, len(strips))
            tr = self.transport
            return ControllerView(
                m.name, m.info(), rows, cols, pads, strips, tuple(self._log), tr.bpm, tr.source, tr.position(),
                tr.beat_phase(), self.session.connected(now),
            )


__all__ = ["Controller", "ControllerView", "LogEntry", "MODE_ORDER", "NOTE_NAMES"]
