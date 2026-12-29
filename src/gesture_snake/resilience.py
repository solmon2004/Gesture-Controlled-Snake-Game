"""Adaptive quality controller for real-time CV latency SLO enforcement."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QualitySettings:
    """Active capture resolution and inference stride."""

    width: int
    height: int
    inference_stride: int
    level_name: str


QUALITY_TIERS: tuple[QualitySettings, ...] = (
    QualitySettings(width=640, height=480, inference_stride=1, level_name="HIGH"),
    QualitySettings(width=480, height=360, inference_stride=1, level_name="BALANCED"),
    QualitySettings(width=320, height=240, inference_stride=1, level_name="LOW_RES"),
    QualitySettings(width=320, height=240, inference_stride=2, level_name="ECO_STRIDE2"),
)


class AdaptiveQualityController:
    """Hysteresis-gated controller stepping resolution/stride to hold a p95 latency SLO.

    Steps down when rolling p95 exceeds ``target_p95_ms`` for ``degrade_patience``
    consecutive evaluations; steps back up only after ``recover_patience`` calm
    intervals below ``recover_p95_ms`` to prevent oscillation.
    """

    def __init__(
        self,
        *,
        target_p95_ms: float = 45.0,
        recover_p95_ms: float = 25.0,
        degrade_patience: int = 3,
        recover_patience: int = 6,
        tiers: tuple[QualitySettings, ...] = QUALITY_TIERS,
    ) -> None:
        if not tiers:
            raise ValueError("Quality tiers must not be empty.")
        self.target_p95_ms = target_p95_ms
        self.recover_p95_ms = recover_p95_ms
        self.degrade_patience = max(1, degrade_patience)
        self.recover_patience = max(1, recover_patience)
        self.tiers = tiers
        self._tier_idx = 0
        self._high_streak = 0
        self._low_streak = 0
        self.transitions = 0

    @property
    def current(self) -> QualitySettings:
        return self.tiers[self._tier_idx]

    @property
    def tier_index(self) -> int:
        return self._tier_idx

    def update(self, p95_ms: float) -> QualitySettings | None:
        """Feed latest p95 inference latency (ms). Returns new tier if changed, else None."""
        if p95_ms <= 0.0:
            return None

        if p95_ms > self.target_p95_ms:
            self._high_streak += 1
            self._low_streak = 0
            if self._high_streak >= self.degrade_patience and self._tier_idx < len(self.tiers) - 1:
                self._tier_idx += 1
                self._high_streak = 0
                self.transitions += 1
                return self.current
        elif p95_ms < self.recover_p95_ms:
            self._low_streak += 1
            self._high_streak = 0
            if self._low_streak >= self.recover_patience and self._tier_idx > 0:
                self._tier_idx -= 1
                self._low_streak = 0
                self.transitions += 1
                return self.current
        else:
            self._high_streak = 0
            self._low_streak = 0
        return None
