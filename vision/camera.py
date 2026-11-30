"""
Threaded webcam capture.

A dedicated thread reads frames as fast as the camera delivers them and keeps
only the newest one. Consumers never see a stale, buffered frame, which is the
single biggest source of avoidable latency in webcam apps (OpenCV's default
read() can return frames that are 3-5 frames old).

The thread survives camera failures: if the device cannot be opened or stops
delivering frames, it releases it and retries every `reconnect_interval_s`,
while the UI keeps running and shows the status.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

_BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}


def resolve_backend(name: str) -> int:
    name = name.lower()
    if name == "auto":
        if sys.platform.startswith("win"):
            # DirectShow opens in ~1 s and honours MJPG; MSMF can take 5-20 s
            # to open on some Windows machines.
            return cv2.CAP_DSHOW
        if sys.platform == "darwin":
            return cv2.CAP_AVFOUNDATION
        return cv2.CAP_V4L2
    if name not in _BACKENDS:
        raise ValueError(f"Unknown camera backend {name!r}; use one of auto, {', '.join(_BACKENDS)}")
    return _BACKENDS[name]


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR, already mirrored if configured
    timestamp: float  # time.perf_counter() when the frame was received
    index: int  # strictly increasing frame counter

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]


class Camera:
    """Background webcam reader that always exposes the latest frame."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._index = 0
        self.status = "starting"
        self.actual_width = 0
        self.actual_height = 0
        self.reported_fps = 0.0
        self.measured_fps = 0.0

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "Camera":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                log.warning("Camera thread did not stop within 3 s")
        self._release()
        self.status = "stopped"

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def connected(self) -> bool:
        return self.status == "live"

    # -- consumer API --------------------------------------------------------
    def latest(self) -> Frame | None:
        with self._cond:
            return self._latest

    def wait_for_frame(self, after_index: int, timeout: float = 0.5) -> Frame | None:
        """Block until a frame newer than `after_index` exists (or timeout)."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._stop.is_set():
                if self._latest is not None and self._latest.index > after_index:
                    return self._latest
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    # -- internals -----------------------------------------------------------
    def _open(self) -> bool:
        c = self.cfg
        backend = resolve_backend(c.backend)
        log.info("Opening camera %d (backend %s)", c.index, c.backend)
        cap = cv2.VideoCapture(c.index, backend)
        if not cap.isOpened():
            cap.release()
            return False
        if c.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c.fourcc[:4].ljust(4)))
        if c.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.width)
        if c.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.height)
        if c.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, c.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # not honoured by every backend
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return False
        self.actual_height, self.actual_width = frame.shape[:2]
        self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        log.info(
            "Camera live: %dx%d, driver reports %.0f fps (requested %dx%d @ %d)",
            self.actual_width, self.actual_height, self.reported_fps, c.width, c.height, c.fps,
        )
        self._cap = cap
        return True

    def _release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # pragma: no cover - driver specific
                log.exception("Error releasing camera")
            self._cap = None

    def _run(self) -> None:
        failed_reads = 0
        open_attempts = 0
        fps_t0, fps_n = time.perf_counter(), 0
        while not self._stop.is_set():
            if self._cap is None:
                self.status = "connecting"
                try:
                    opened = self._open()
                except Exception:
                    log.exception("Camera open raised an exception")
                    opened = False
                if not opened:
                    self.status = "unavailable"
                    open_attempts += 1
                    # Warn on the first failure and then every ~30 s, not on every retry.
                    level = logging.WARNING if open_attempts % 15 == 1 else logging.DEBUG
                    log.log(
                        level, "Camera %d unavailable, retrying every %.1f s",
                        self.cfg.index, self.cfg.reconnect_interval_s,
                    )
                    self._stop.wait(self.cfg.reconnect_interval_s)
                    continue
                self.status = "live"
                failed_reads = 0
                open_attempts = 0

            ok, image = self._cap.read()
            now = time.perf_counter()
            if not ok or image is None:
                failed_reads += 1
                if failed_reads >= self.cfg.max_failed_reads:
                    log.warning("Camera stopped delivering frames; reconnecting")
                    self._release()
                    self.status = "reconnecting"
                else:
                    time.sleep(0.005)
                continue
            failed_reads = 0
            if self.cfg.mirror:
                image = cv2.flip(image, 1)

            self._index += 1
            frame = Frame(image=image, timestamp=now, index=self._index)
            with self._cond:
                self._latest = frame
                self._cond.notify_all()

            fps_n += 1
            if now - fps_t0 >= 1.0:
                self.measured_fps = fps_n / (now - fps_t0)
                fps_t0, fps_n = now, 0
        self._release()


def list_cameras(max_index: int = 6, backend: str = "auto") -> list[tuple[int, int, int]]:
    """Probe camera indices. Returns [(index, width, height), ...] that open."""
    found = []
    api = resolve_backend(backend)
    for i in range(max_index):
        cap = cv2.VideoCapture(i, api)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append((i, frame.shape[1], frame.shape[0]))
        finally:
            cap.release()
    return found
