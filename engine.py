"""
Real-time engine thread.

    camera thread ──latest frame──▶ engine thread ──snapshot──▶ UI thread (Pygame)
                                    track → smooth → (Phase 2+) gestures → controller → MIDI

The engine runs once per *camera* frame, independent of the render loop, so a
slow or vsync-blocked render can never delay a MIDI message. From Phase 3 the
MIDI messages are sent from this thread right after gesture evaluation, which
keeps the tracking-to-MIDI path as short as possible.

The UI only ever reads an immutable `EngineSnapshot`, so there is no shared
mutable state between threads beyond one lock-protected reference swap.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from controller.pad_grid import PadEvent, PadGrid, PadView
from vision.camera import Camera, Frame
from vision.gesture_recognition import GestureRecognizer, GestureType
from vision.hand_tracker import HandTracker
from vision.landmark_processor import Hand, LandmarkProcessor

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineSnapshot:
    frame: Frame | None = None
    hands: tuple[Hand, ...] = ()
    tracking_fps: float = 0.0
    inference_ms: float = 0.0
    # Frame arrival -> processed hand state available (ms). From Phase 3 this
    # is the tracking-to-MIDI latency, because MIDI is sent at that point.
    pipeline_ms: float = 0.0
    camera_status: str = "starting"
    camera_fps: float = 0.0
    errors: int = 0
    pinched: frozenset = frozenset()  # hand ids currently pinching
    recent_events: tuple = ()  # (PadEvent, latency_ms), newest first
    pinch_count: int = 0
    stats: dict = field(default_factory=dict)


class Engine:
    def __init__(
        self,
        camera: Camera,
        tracker: HandTracker,
        processor: LandmarkProcessor,
        gestures: GestureRecognizer,
        grid: PadGrid,
        interaction_cfg,
    ):
        self.camera = camera
        self.tracker = tracker
        self.processor = processor
        self.gestures = gestures
        self.grid = grid
        self.icfg = interaction_cfg
        # Called with each PadEvent, on the thread that produced it (engine or
        # UI). Phase 3 registers the MIDI engine here.
        self.pad_listeners: list[Callable[[PadEvent], None]] = []
        self._recent: deque = deque(maxlen=8)
        self._recent_lock = threading.Lock()
        self._pinch_count = 0
        self._snapshot = EngineSnapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._errors = 0

    def start(self) -> "Engine":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                log.warning("Engine thread did not stop within 3 s")

    # -- controller I/O -------------------------------------------------------
    def _emit(self, events: list[PadEvent], frame_ts: float | None) -> None:
        for ev in events:
            for listener in self.pad_listeners:
                try:
                    listener(ev)
                except Exception:
                    log.exception("Pad listener failed")
            # Measured after the listeners ran, so with MIDI attached this is
            # frame arrival -> MIDI message sent.
            latency = (time.perf_counter() - frame_ts) * 1000.0 if frame_ts is not None else 0.0
            with self._recent_lock:
                self._recent.appendleft((ev, latency))

    def mouse_press(self, idx: int) -> None:
        ev = self.grid.press(idx, "mouse", time.perf_counter())
        if ev:
            self._emit([ev], None)

    def mouse_release(self) -> None:
        self._emit(self.grid.release("mouse", time.perf_counter()), None)

    def release_everything(self) -> None:
        """Release all held pads. Call after stop() (gesture state is engine-thread owned)."""
        self.gestures.reset()
        self._emit(self.grid.release_all(time.perf_counter()), None)

    def pad_views(self) -> tuple[PadView, ...]:
        return self.grid.views(time.perf_counter())

    def _apply_gestures(self, hands, frame: Frame) -> None:
        t = frame.timestamp
        margin = self.icfg.hover_margin
        for hand in hands:
            self.grid.set_hover(hand.id, hand.cursor, margin)
        self.grid.clear_hover({h.id for h in hands} | {"mouse"})
        out: list[PadEvent] = []
        for ev in self.gestures.update(hands, t):
            if ev.type is GestureType.PINCH_START:
                self._pinch_count += 1
                idx = self.grid.pad_at(ev.cursor, self.grid.hovered_pad(ev.hand_id), margin)
                pe = self.grid.press(idx, ev.hand_id, t)
                if pe:
                    out.append(pe)
            elif ev.type is GestureType.PINCH_END:
                out.extend(self.grid.release(ev.hand_id, t))
        if out:
            self._emit(out, frame.timestamp)

    def snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._snapshot

    def _publish(self, **kw) -> None:
        with self._lock:
            base = self._snapshot.__dict__.copy()
            base.update(kw)
            self._snapshot = EngineSnapshot(**base)

    def _run(self) -> None:
        last_index = 0
        fps = 0.0
        last_t = None
        last_error_log = 0.0
        while not self._stop.is_set():
            frame = self.camera.wait_for_frame(last_index, timeout=0.25)
            if frame is None:
                # No new frame: keep the UI informed (camera may be reconnecting).
                if self.camera.status != "live":
                    self.processor.reset()
                    # Camera gone: end every pinch so nothing stays held.
                    lost = self.gestures.reset()
                    released = [e for ev in lost for e in self.grid.release(ev.hand_id, time.perf_counter())]
                    self.grid.clear_hover({"mouse"})
                    self._emit(released, None)
                self._publish(camera_status=self.camera.status, camera_fps=self.camera.measured_fps, hands=(), pinched=frozenset())
                continue
            last_index = frame.index
            try:
                result = self.tracker.process(frame)
                hands = self.processor.update(result)
                self._apply_gestures(hands, frame)
            except Exception:
                self._errors += 1
                now = time.perf_counter()
                if now - last_error_log > 5.0:  # rate-limit the log
                    log.exception("Tracking error (total %d)", self._errors)
                    last_error_log = now
                continue

            now = time.perf_counter()
            if last_t is not None:
                inst = 1.0 / max(now - last_t, 1e-6)
                fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
            last_t = now
            self._publish(
                frame=frame,
                hands=tuple(hands),
                tracking_fps=fps,
                inference_ms=result.inference_ms,
                pipeline_ms=(now - frame.timestamp) * 1000.0,
                camera_status=self.camera.status,
                camera_fps=self.camera.measured_fps,
                errors=self._errors,
                pinched=frozenset(h.id for h in hands if self.gestures.is_pinched(h.id)),
                recent_events=self._recent_snapshot(),
                pinch_count=self._pinch_count,
            )

    def _recent_snapshot(self) -> tuple:
        with self._recent_lock:
            return tuple(self._recent)
