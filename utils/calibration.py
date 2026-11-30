"""
Calibration helpers.

Phase 1 only needs a place to keep per-user measurements; the interactive
calibration routine (measuring your relaxed and closed pinch, comfortable reach
region and palm size) arrives in Phase 6. The values it produces are written
back into ``config.json`` so the rest of the code never depends on this module.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PinchCalibration:
    open_ratio: float  # typical ratio with relaxed fingers
    closed_ratio: float  # typical ratio when pinching

    def thresholds(self, on_fraction: float = 0.35, off_fraction: float = 0.6) -> tuple[float, float]:
        """Derive hysteresis thresholds between the closed and open ratios."""
        span = self.open_ratio - self.closed_ratio
        if span <= 0:
            raise ValueError("open_ratio must be larger than closed_ratio")
        return (
            self.closed_ratio + on_fraction * span,
            self.closed_ratio + off_fraction * span,
        )
