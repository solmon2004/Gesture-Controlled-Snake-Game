"""Pure-Python gesture recognition with dual modes, One-Euro smoothing, and calibration."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from .config import CalibrationProfile, GestureConfig
from .filters import OneEuroFilter2D
from .models import Direction, GestureAction, GestureMode, GestureOutput, Landmark3D

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


def _dist2d(a: Landmark3D, b: Landmark3D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def compute_hand_scale(landmarks: Sequence[Landmark3D]) -> float:
    """Estimate palm scale from wrist to middle MCP for distance-invariant thresholds."""
    return max(_dist2d(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)


def count_extended_fingers(landmarks: Sequence[Landmark3D]) -> tuple[int, tuple[bool, ...]]:
    """Orientation-invariant finger extension check using palm-center distance ratios.

    Measuring from the palm center (midpoint of wrist and middle MCP) instead of
    the wrist alone ensures pointing downward still registers the index finger
    as extended rather than falsely classifying as a fist.
    Returns (count, (thumb, index, middle, ring, pinky)).
    """
    wrist = landmarks[WRIST]
    mid_mcp = landmarks[MIDDLE_MCP]
    palm_center = Landmark3D(
        x=(wrist.x + mid_mcp.x) * 0.5,
        y=(wrist.y + mid_mcp.y) * 0.5,
        z=(wrist.z + mid_mcp.z) * 0.5,
    )
    scale = compute_hand_scale(landmarks)

    thumb = (
        _dist2d(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
        > _dist2d(landmarks[THUMB_IP], landmarks[PINKY_MCP]) * 1.08
        and _dist2d(landmarks[THUMB_TIP], landmarks[INDEX_MCP]) > scale * 0.45
    )

    flags = [thumb]
    for tip_idx, pip_idx in (
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ):
        extended = (
            _dist2d(landmarks[tip_idx], palm_center)
            > _dist2d(landmarks[pip_idx], palm_center) * 1.15
        )
        flags.append(extended)

    return sum(flags), tuple(flags)


def extract_point_vector(
    landmarks: Sequence[Landmark3D],
    neutral_offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Compute scale-normalized vector from index knuckle (5) to fingertip (8)."""
    scale = compute_hand_scale(landmarks)
    vx = (landmarks[INDEX_TIP].x - landmarks[INDEX_MCP].x) / scale - neutral_offset[0]
    vy = (landmarks[INDEX_TIP].y - landmarks[INDEX_MCP].y) / scale - neutral_offset[1]
    return vx, vy


class CalibrationCollector:
    """Measures a player's resting neutral vector and baseline hand jitter."""

    def __init__(self, duration_sec: float = 2.5) -> None:
        self.duration_sec = duration_sec
        self._start_time: float | None = None
        self._samples_x: list[float] = []
        self._samples_y: list[float] = []

    def reset(self, start_time: float | None = None) -> None:
        self._start_time = start_time
        self._samples_x.clear()
        self._samples_y.clear()

    @property
    def sample_count(self) -> int:
        return len(self._samples_x)

    def progress(self, now: float) -> float:
        if self._start_time is None or self.duration_sec <= 0:
            return 0.0
        return max(0.0, min(1.0, (now - self._start_time) / self.duration_sec))

    def add_landmarks(self, landmarks: Sequence[Landmark3D], now: float) -> bool:
        """Record a neutral sample. Returns True when the calibration window completes."""
        if self._start_time is None:
            self._start_time = now
        vx, vy = extract_point_vector(landmarks, neutral_offset=(0.0, 0.0))
        self._samples_x.append(vx)
        self._samples_y.append(vy)
        return (now - self._start_time) >= self.duration_sec

    def finalize(self) -> CalibrationProfile:
        if not self._samples_x:
            return CalibrationProfile()
        mean_x = statistics.fmean(self._samples_x)
        mean_y = statistics.fmean(self._samples_y)
        if len(self._samples_x) >= 2:
            radial_devs = [
                math.hypot(x - mean_x, y - mean_y)
                for x, y in zip(self._samples_x, self._samples_y, strict=True)
            ]
            jitter = statistics.pstdev(radial_devs)
        else:
            jitter = 0.0
        adaptive_deadzone = max(0.22, min(0.50, 0.20 + 3.5 * jitter))
        return CalibrationProfile(
            neutral_offset_x=round(mean_x, 4),
            neutral_offset_y=round(mean_y, 4),
            point_deadzone=round(adaptive_deadzone, 4),
            baseline_jitter=round(jitter, 4),
            samples=len(self._samples_x),
        )


class GestureClassifier:
    """Converts 21 hand landmarks into smooth directions and discrete pose actions."""

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.config = config or GestureConfig()
        self._point_filter = OneEuroFilter2D(
            min_cutoff=self.config.one_euro_min_cutoff,
            beta=self.config.one_euro_beta,
            d_cutoff=self.config.one_euro_d_cutoff,
        )
        self._tip_filter = OneEuroFilter2D(
            min_cutoff=2.2,
            beta=0.65,
            d_cutoff=1.2,
        )

        # Point mode state
        self._active_dir: Direction | None = None
        self._candidate_dir: Direction | None = None
        self._candidate_streak: int = 0

        # Swipe mode state
        self._prev_tip_pos: tuple[float, float] | None = None
        self._prev_tip_time: float | None = None
        self._last_swipe_time: float = -1e9

        # Discrete pose state
        self._pose_candidate: str = "NONE"
        self._pose_streak: int = 0
        self._last_pose_action_time: float = -1e9

        # Telemetry counters
        self.turns_accepted: int = 0
        self.noise_rejected: int = 0

    def reset_state(self) -> None:
        self._point_filter.reset()
        self._tip_filter.reset()
        self._active_dir = None
        self._candidate_dir = None
        self._candidate_streak = 0
        self._prev_tip_pos = None
        self._prev_tip_time = None
        self._pose_candidate = "NONE"
        self._pose_streak = 0

    def reset_metrics(self) -> None:
        self.turns_accepted = 0
        self.noise_rejected = 0

    def process(
        self,
        landmarks: Sequence[Landmark3D] | None,
        timestamp: float,
        mode: GestureMode = GestureMode.POINT,
    ) -> GestureOutput:
        if not landmarks or len(landmarks) < 21:
            self._prev_tip_pos = None
            self._prev_tip_time = None
            self._candidate_dir = None
            self._candidate_streak = 0
            self._pose_candidate = "NONE"
            self._pose_streak = 0
            return GestureOutput(hand_detected=False)

        extended_count, finger_flags = count_extended_fingers(landmarks)
        action, pose_label = self._classify_pose(extended_count, finger_flags, timestamp)

        if mode == GestureMode.POINT:
            direction, vec, mag, rejected = self._classify_point(
                landmarks, timestamp, pose_label
            )
        else:
            direction, vec, mag, rejected = self._classify_swipe(
                landmarks, timestamp, pose_label
            )

        if direction is not None:
            self.turns_accepted += 1
        if rejected:
            self.noise_rejected += 1

        return GestureOutput(
            direction=direction,
            action=action,
            vector=vec,
            magnitude=mag,
            extended_fingers=extended_count,
            pose_label=pose_label,
            hand_detected=True,
            noise_rejected=rejected,
        )

    def _classify_pose(
        self,
        extended_count: int,
        finger_flags: tuple[bool, ...],
        timestamp: float,
    ) -> tuple[GestureAction, str]:
        _, index_up, middle_up, ring_up, pinky_up = finger_flags
        four_fingers_curled = not (index_up or middle_up or ring_up or pinky_up)

        if four_fingers_curled:
            label = "FIST"
        elif extended_count == 5:
            label = "OPEN_PALM"
        elif index_up and not (middle_up or ring_up or pinky_up):
            label = "POINTING"
        else:
            label = "HAND"

        if label == self._pose_candidate:
            self._pose_streak += 1
        else:
            self._pose_candidate = label
            self._pose_streak = 1

        action = GestureAction.NONE
        if (
            self._pose_streak >= self.config.pose_hold_frames
            and (timestamp - self._last_pose_action_time) >= self.config.pose_cooldown_sec
        ):
            if label == "FIST":
                action = GestureAction.PAUSE_TOGGLE
                self._last_pose_action_time = timestamp
            elif label == "OPEN_PALM":
                action = GestureAction.START_OR_RESTART
                self._last_pose_action_time = timestamp

        return action, label

    def _classify_point(
        self,
        landmarks: Sequence[Landmark3D],
        timestamp: float,
        pose_label: str,
    ) -> tuple[Direction | None, tuple[float, float], float, bool]:
        raw_x, raw_y = extract_point_vector(
            landmarks,
            neutral_offset=(self.config.neutral_offset_x, self.config.neutral_offset_y),
        )
        vx, vy = self._point_filter.filter(raw_x, raw_y, timestamp)
        mag = math.hypot(vx, vy)

        # Suppress directional steering during fist / open palm holds to avoid accidental turns.
        if pose_label in ("FIST", "OPEN_PALM"):
            self._candidate_dir = None
            self._candidate_streak = 0
            return None, (vx, vy), mag, False

        if mag < self.config.point_deadzone:
            self._candidate_dir = None
            self._candidate_streak = 0
            return None, (vx, vy), mag, mag > self.config.point_deadzone * 0.45

        abs_x, abs_y = abs(vx), abs(vy)
        hyst = self.config.axis_hysteresis

        if self._active_dir in (Direction.LEFT, Direction.RIGHT):
            if abs_y > abs_x * hyst:
                chosen = Direction.DOWN if vy > 0 else Direction.UP
            else:
                chosen = Direction.RIGHT if vx > 0 else Direction.LEFT
        elif self._active_dir in (Direction.UP, Direction.DOWN):
            if abs_x > abs_y * hyst:
                chosen = Direction.RIGHT if vx > 0 else Direction.LEFT
            else:
                chosen = Direction.DOWN if vy > 0 else Direction.UP
        elif abs_x >= abs_y:
            chosen = Direction.RIGHT if vx > 0 else Direction.LEFT
        else:
            chosen = Direction.DOWN if vy > 0 else Direction.UP

        if chosen == self._active_dir:
            self._candidate_dir = chosen
            self._candidate_streak = self.config.debounce_frames
            return chosen, (vx, vy), mag, False

        if chosen == self._candidate_dir:
            self._candidate_streak += 1
        else:
            self._candidate_dir = chosen
            self._candidate_streak = 1

        if self._candidate_streak >= self.config.debounce_frames:
            self._active_dir = chosen
            return chosen, (vx, vy), mag, False

        # Direction change held back by debounce filter
        return self._active_dir, (vx, vy), mag, True

    def _classify_swipe(
        self,
        landmarks: Sequence[Landmark3D],
        timestamp: float,
        pose_label: str,
    ) -> tuple[Direction | None, tuple[float, float], float, bool]:
        tip = landmarks[INDEX_TIP]
        fx, fy = self._tip_filter.filter(tip.x, tip.y, timestamp)
        scale = compute_hand_scale(landmarks)

        if self._prev_tip_pos is None or self._prev_tip_time is None:
            self._prev_tip_pos = (fx, fy)
            self._prev_tip_time = timestamp
            return None, (0.0, 0.0), 0.0, False

        dt = timestamp - self._prev_tip_time
        if dt <= 1e-4:
            return None, (0.0, 0.0), 0.0, False

        vx = (fx - self._prev_tip_pos[0]) / (scale * dt)
        vy = (fy - self._prev_tip_pos[1]) / (scale * dt)
        self._prev_tip_pos = (fx, fy)
        self._prev_tip_time = timestamp

        speed = math.hypot(vx, vy)
        # Normalize visual compass vector to [-1.5, 1.5]
        vis_scale = max(self.config.swipe_threshold, 1e-4)
        vis_vec = (max(-1.5, min(1.5, vx / vis_scale)), max(-1.5, min(1.5, vy / vis_scale)))

        if pose_label == "FIST":
            return None, vis_vec, speed, False

        if speed < self.config.swipe_threshold:
            return None, vis_vec, speed, speed > self.config.swipe_threshold * 0.5

        if (timestamp - self._last_swipe_time) < self.config.swipe_cooldown_sec:
            return None, vis_vec, speed, True

        self._last_swipe_time = timestamp
        if abs(vx) >= abs(vy):
            direction = Direction.RIGHT if vx > 0 else Direction.LEFT
        else:
            direction = Direction.DOWN if vy > 0 else Direction.UP

        return direction, vis_vec, speed, False
