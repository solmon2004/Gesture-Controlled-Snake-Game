"""One-Euro adaptive low-pass filter.

Provides low latency during fast hand flicks and high stability when holding
a pointing pose steady—far superior to naive moving averages for real-time CV.
"""

from __future__ import annotations

import math


def _smoothing_factor(dt: float, cutoff_hz: float) -> float:
    r = 2.0 * math.pi * cutoff_hz * dt
    return r / (r + 1.0)


def _exponential_smooth(alpha: float, value: float, prev: float) -> float:
    return alpha * value + (1.0 - alpha) * prev


class OneEuroFilter:
    """Scalar One-Euro filter with safe timestamp handling."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.35,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("Cutoff frequencies must be positive.")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            self._dx_prev = 0.0
            return value

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (value - self._x_prev) / dt
        dx_hat = _exponential_smooth(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smooth(a, value, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class OneEuroFilter2D:
    """Paired 2D One-Euro filter for image/vector coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.35,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return (
            self._fx.filter(x, timestamp),
            self._fy.filter(y, timestamp),
        )
