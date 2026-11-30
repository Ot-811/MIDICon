"""
Real-time engine thread.

    camera thread ──latest frame──▶ engine thread ──snapshot──▶ UI thread (Pygame)
                                    track → smooth → gestures → controller → MIDI
    clock thread (internal or Ableton's MIDI clock) ──ticks──▶ controller (quantized launches) → MIDI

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
from dataclasses import dataclass, field

from controller.controller_modes import Controller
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
    pinch_count: int = 0
    stats: dict = field(default_factory=dict)


class Engine:
    def __init__(
        self,
        camera: Camera,
        tracker: HandTracker,
        processor: LandmarkProcessor,
        gestures: GestureRecognizer,
        controller: Controller,
    ):
        self.camera = camera
        self.tracker = tracker
        self.processor = processor
        self.gestures = gestures
        self.controller = controller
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
        self._end_all_pinches()

    def _apply_gestures(self, hands, frame: Frame) -> None:
        ctl = self.controller
        ts = frame.timestamp
        for hand in hands:
            ctl.hover(hand.id, hand.cursor)
        ctl.clear_hover({h.id for h in hands} | {"mouse"})
        for ev in self.gestures.update(hands, ts):
            if ev.type is GestureType.PINCH_START:
                self._pinch_count += 1
                ctl.press(ev.hand_id, ev.cursor, ts)
            elif ev.type is GestureType.PINCH_END:
                ctl.release(ev.hand_id, ts)
            elif ev.type is GestureType.MODE_SWITCH:
                ctl.next_mode()
        for hand in hands:  # vertical movement while pinched (touch strips)
            if self.gestures.is_pinched(hand.id):
                ctl.drag(hand.id, hand.cursor, ts)

    def _end_all_pinches(self) -> None:
        for ev in self.gestures.reset():
            self.controller.release(ev.hand_id)
        self.controller.clear_hover({"mouse"})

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
                    self._end_all_pinches()  # camera gone: nothing may stay held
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
                pinch_count=self._pinch_count,
            )
