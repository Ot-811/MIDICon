"""
Landmark smoothing filters.

All filters are vectorised: one filter instance smooths a whole (21, 3) landmark
array per hand in a single NumPy expression, so smoothing two hands costs a few
microseconds per frame.

The default is the One Euro filter (Casiez et al., CHI 2012). It is an
adaptive low-pass filter whose cutoff frequency rises with speed: when the hand
is still, jitter is filtered hard; when it moves fast, lag stays small. That is
exactly the trade-off an instrument needs (steady hover, fast strikes), and it
beats a fixed EMA or a constant-velocity Kalman filter for this use at a
fraction of the tuning effort.
"""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class Filter(Protocol):
    def __call__(self, x: np.ndarray, t: float) -> np.ndarray: ...
    def reset(self) -> None: ...


def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Smoothing factor of a first-order low-pass filter for a given cutoff (Hz)."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Vectorised One Euro filter.

    Args:
        min_cutoff: Cutoff (Hz) at zero speed. Lower = smoother at rest.
        beta: Speed coefficient. Higher = less lag on fast movements.
        d_cutoff: Cutoff (Hz) used to smooth the speed estimate.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        if dt <= 0.0:  # duplicate or out-of-order timestamp: hold last value
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat.copy()


class EMAFilter:
    """Exponential moving average. `alpha` is the weight of the newest sample."""

    def __init__(self, alpha: float = 0.5):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x = x.copy()
        else:
            self._x = self.alpha * x + (1.0 - self.alpha) * self._x
        return self._x.copy()


class PassThrough:
    def reset(self) -> None:
        pass

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(x, dtype=np.float64).copy()


def make_filter(cfg) -> Filter:
    """Build a filter from a SmoothingConfig."""
    method = cfg.method.lower()
    if method == "one_euro":
        return OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
    if method == "ema":
        return EMAFilter(cfg.ema_alpha)
    if method == "none":
        return PassThrough()
    raise ValueError(f"Unknown smoothing method: {cfg.method!r}")
