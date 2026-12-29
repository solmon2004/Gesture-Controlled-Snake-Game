"""Configuration dataclasses, difficulty presets, and calibration profile I/O."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .models import Difficulty

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True, slots=True)
class DifficultySpec:
    """Tuning parameters for each difficulty preset."""

    label: str
    base_tps: float
    max_tps: float
    speed_increment: float
    obstacle_count: int
    wrap_walls: bool
    score_multiplier: float
    bonus_spawn_interval: int  # normal foods eaten between bonus spawns


DIFFICULTY_SPECS: dict[Difficulty, DifficultySpec] = {
    Difficulty.EASY: DifficultySpec(
        label="Easy",
        base_tps=6.5,
        max_tps=12.0,
        speed_increment=0.25,
        obstacle_count=0,
        wrap_walls=False,
        score_multiplier=1.0,
        bonus_spawn_interval=4,
    ),
    Difficulty.NORMAL: DifficultySpec(
        label="Normal",
        base_tps=8.5,
        max_tps=16.5,
        speed_increment=0.35,
        obstacle_count=6,
        wrap_walls=False,
        score_multiplier=1.5,
        bonus_spawn_interval=4,
    ),
    Difficulty.HARD: DifficultySpec(
        label="Hard",
        base_tps=11.0,
        max_tps=21.0,
        speed_increment=0.5,
        obstacle_count=12,
        wrap_walls=False,
        score_multiplier=2.0,
        bonus_spawn_interval=3,
    ),
    Difficulty.ENDLESS: DifficultySpec(
        label="Endless",
        base_tps=9.0,
        max_tps=18.0,
        speed_increment=0.3,
        obstacle_count=8,
        wrap_walls=True,
        score_multiplier=1.75,
        bonus_spawn_interval=4,
    ),
}


@dataclass(slots=True)
class GameConfig:
    """Board dimensions and scoring rules."""

    grid_width: int = 24
    grid_height: int = 18
    cell_size: int = 34
    initial_length: int = 4
    bonus_lifetime_sec: float = 6.5
    combo_window_sec: float = 4.5
    base_food_points: int = 10
    bonus_food_points: int = 35
    target_fps: int = 60


@dataclass(slots=True)
class GestureConfig:
    """Thresholds for One-Euro filtering and dual-mode gesture recognition."""

    # One-Euro adaptive filter parameters
    one_euro_min_cutoff: float = 1.4
    one_euro_beta: float = 0.35
    one_euro_d_cutoff: float = 1.0

    # Point / Tilt mode (scale-normalized index MCP->tip vector)
    point_deadzone: float = 0.28
    axis_hysteresis: float = 1.25
    debounce_frames: int = 2

    # Swipe mode (scale-normalized velocity in hand-scales/sec)
    swipe_threshold: float = 3.2
    swipe_cooldown_sec: float = 0.28

    # Discrete pose actions (fist = pause, open palm = start/restart)
    pose_hold_frames: int = 6
    pose_cooldown_sec: float = 1.1

    # Optional per-user neutral offset from calibration
    neutral_offset_x: float = 0.0
    neutral_offset_y: float = 0.0


@dataclass(slots=True)
class CalibrationProfile:
    """Persisted user calibration profile."""

    neutral_offset_x: float = 0.0
    neutral_offset_y: float = 0.0
    point_deadzone: float = 0.28
    baseline_jitter: float = 0.0
    samples: int = 0

    def apply_to(self, config: GestureConfig) -> None:
        config.neutral_offset_x = self.neutral_offset_x
        config.neutral_offset_y = self.neutral_offset_y
        config.point_deadzone = max(0.18, min(0.55, self.point_deadzone))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CalibrationProfile:
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                neutral_offset_x=float(data.get("neutral_offset_x", 0.0)),
                neutral_offset_y=float(data.get("neutral_offset_y", 0.0)),
                point_deadzone=float(data.get("point_deadzone", 0.28)),
                baseline_jitter=float(data.get("baseline_jitter", 0.0)),
                samples=int(data.get("samples", 0)),
            )
        except (OSError, ValueError, TypeError):
            return cls()


@dataclass(slots=True)
class AppPaths:
    """Workspace-relative runtime data paths."""

    root: Path = field(default_factory=lambda: Path.cwd())

    @property
    def model_path(self) -> Path:
        bundled = getattr(sys, "_MEIPASS", None)
        if bundled is not None:
            candidate = Path(bundled) / "models" / "hand_landmarker.task"
            if candidate.exists():
                return candidate
        return self.root / "models" / "hand_landmarker.task"

    @property
    def high_scores_path(self) -> Path:
        return self.root / "data" / "high_scores.json"

    @property
    def calibration_path(self) -> Path:
        return self.root / "data" / "calibration.json"

    @property
    def sessions_dir(self) -> Path:
        return self.root / "data" / "sessions"

    @property
    def replays_dir(self) -> Path:
        return self.root / "data" / "replays"
