"""Shared domain types and data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Direction(Enum):
    """Cardinal movement directions on the game grid."""

    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]

    def is_opposite(self, other: Direction) -> bool:
        return self.dx == -other.dx and self.dy == -other.dy


class GamePhase(Enum):
    """High-level application/game state machine phases."""

    TITLE = "TITLE"
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    GAME_OVER = "GAME_OVER"
    CALIBRATING = "CALIBRATING"


class GestureMode(Enum):
    """Supported real-time hand gesture interpretation algorithms."""

    POINT = "POINT"
    SWIPE = "SWIPE"


class GestureAction(Enum):
    """High-level discrete actions triggered by hand poses."""

    NONE = "NONE"
    PAUSE_TOGGLE = "PAUSE_TOGGLE"
    START_OR_RESTART = "START_OR_RESTART"


class Difficulty(Enum):
    """Preset gameplay difficulty configurations."""

    EASY = "EASY"
    NORMAL = "NORMAL"
    HARD = "HARD"
    ENDLESS = "ENDLESS"


class InputSource(Enum):
    """Origin of the player's latest control command."""

    KEYBOARD = "KEYBOARD"
    GESTURE = "GESTURE"
    AUTOPILOT = "AUTOPILOT"


GridPos = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Landmark3D:
    """Normalized 3D hand landmark coordinate in [0, 1] image space."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class GestureOutput:
    """Processed output of a single landmark frame."""

    direction: Direction | None = None
    action: GestureAction = GestureAction.NONE
    vector: tuple[float, float] = (0.0, 0.0)
    magnitude: float = 0.0
    extended_fingers: int = 0
    pose_label: str = "NONE"
    hand_detected: bool = False
    noise_rejected: bool = False


@dataclass(frozen=True, slots=True)
class StageTimings:
    """Per-stage pipeline latency measurements in milliseconds."""

    capture_ms: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    filter_classify_ms: float = 0.0
    queue_wait_ms: float = 0.0
    render_ms: float = 0.0

    @property
    def total_cv_ms(self) -> float:
        return (
            self.capture_ms
            + self.preprocess_ms
            + self.inference_ms
            + self.filter_classify_ms
        )


@dataclass(slots=True)
class TrackerSnapshot:
    """Thread-safe snapshot published from the background CV thread."""

    hand_detected: bool = False
    landmarks: tuple[Landmark3D, ...] = ()
    gesture: GestureOutput = field(default_factory=GestureOutput)
    cv_fps: float = 0.0
    inference_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    dropped_frames: int = 0
    reconnect_attempts: int = 0
    quality_tier: str = "HIGH"
    stages: StageTimings = field(default_factory=StageTimings)
    camera_available: bool = False
    status_message: str = "Initializing camera..."
    timestamp: float = 0.0
