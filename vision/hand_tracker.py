"""
MediaPipe Hand Landmarker wrapper.

Uses the MediaPipe Tasks API (the legacy ``mp.solutions.hands`` API has been
removed from current MediaPipe releases) in VIDEO mode: inference runs
synchronously on the engine thread, so every result is tied to a known frame
and its capture timestamp, which lets us measure true processing latency.
MediaPipe releases the GIL during inference, so the UI thread keeps running.

Output is deliberately plain (NumPy arrays + strings) so that nothing outside
this module imports MediaPipe; the tracker can be swapped without touching
gesture or controller code.
"""

from __future__ import annotations

import logging
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.camera import Frame

log = logging.getLogger(__name__)

_SWAP = {"Left": "Right", "Right": "Left"}


@dataclass
class RawHand:
    landmarks: np.ndarray  # (21, 3): x, y normalized to image size; z relative depth
    handedness: str  # "Left" or "Right" (from the user's point of view)
    score: float  # handedness confidence


@dataclass
class TrackingResult:
    hands: list[RawHand]
    frame_index: int
    capture_ts: float  # perf_counter time the frame arrived
    done_ts: float  # perf_counter time inference finished
    inference_ms: float
    frame_width: int
    frame_height: int

    @property
    def aspect(self) -> float:
        return self.frame_width / self.frame_height if self.frame_height else 1.0


def ensure_model(path: Path, url: str, timeout: float = 30.0) -> Path:
    """Return the model path, downloading it once if it does not exist."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    log.info("Downloading hand landmark model to %s", path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the hand model from {url}: {exc}.\n"
            f"Download it manually and save it as {path}"
        ) from exc
    log.info("Model downloaded (%.1f MB)", path.stat().st_size / 1e6)
    return path


class HandTracker:
    def __init__(self, cfg, model_path: Path):
        # Imported here so that unit tests of other modules do not need MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.cfg = cfg
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        log.info("Hand landmarker ready (max %d hands)", cfg.num_hands)

    def process(self, frame: Frame) -> TrackingResult:
        image = frame.image
        h, w = image.shape[:2]
        iw = self.cfg.inference_width
        if iw and w > iw:
            image = cv2.resize(image, (iw, int(h * iw / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing millisecond timestamps.
        ts_ms = int(frame.timestamp * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        t1 = time.perf_counter()

        hands: list[RawHand] = []
        for i, lms in enumerate(result.hand_landmarks):
            cat = result.handedness[i][0] if i < len(result.handedness) and result.handedness[i] else None
            label = cat.category_name if cat else "Unknown"
            if self.cfg.swap_handedness:
                label = _SWAP.get(label, label)
            score = float(cat.score) if cat else 0.0
            if score < self.cfg.min_handedness_score:
                continue
            arr = np.array([(lm.x, lm.y, lm.z) for lm in lms], dtype=np.float64)
            hands.append(RawHand(landmarks=arr, handedness=label, score=score))

        return TrackingResult(
            hands=hands,
            frame_index=frame.index,
            capture_ts=frame.timestamp,
            done_ts=t1,
            inference_ms=(t1 - t0) * 1000.0,
            frame_width=w,
            frame_height=h,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
