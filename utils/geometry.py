"""Small geometry helpers shared by tracking, gestures and the controller."""

from __future__ import annotations

import math

import numpy as np


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two points (any dimension)."""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def angle_from_up_deg(origin: np.ndarray, tip: np.ndarray) -> float:
    """Angle of the vector origin->tip in screen coordinates (y down).

    0 deg = pointing straight up, positive = rotated clockwise on screen,
    range (-180, 180].
    """
    dx = float(tip[0] - origin[0])
    dy = float(tip[1] - origin[1])
    return math.degrees(math.atan2(dx, -dy))


def wrap_angle_deg(a: float) -> float:
    """Wrap an angle to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def normalize_in_region(
    point: np.ndarray, region: tuple[float, float, float, float], clip: bool = True
) -> np.ndarray:
    """Map a point from a sub-rectangle (x0, y0, x1, y1) to [0, 1] x [0, 1]."""
    x0, y0, x1, y1 = region
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid region {region}")
    out = np.array(
        [(point[0] - x0) / (x1 - x0), (point[1] - y0) / (y1 - y0)], dtype=np.float64
    )
    return np.clip(out, 0.0, 1.0) if clip else out


def to_isotropic(points: np.ndarray, aspect: float) -> np.ndarray:
    """Scale normalized image x by the aspect ratio (w/h) so x and y share units.

    MediaPipe returns x/width and y/height; distances and angles are only
    meaningful after this correction.
    """
    pts = np.array(points[..., :2], dtype=np.float64, copy=True)
    pts[..., 0] *= aspect
    return pts


def fit_rect(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int, int, int]:
    """Largest rect with the source aspect ratio centred in the destination.

    Returns (x, y, w, h) relative to the destination's top-left.
    """
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return 0, 0, max(dst_w, 0), max(dst_h, 0)
    scale = min(dst_w / src_w, dst_h / src_h)
    w, h = int(src_w * scale), int(src_h * scale)
    return (dst_w - w) // 2, (dst_h - h) // 2, w, h
