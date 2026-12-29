"""Unit tests for dual-mode gesture recognition, poses, and calibration."""

from __future__ import annotations

import math

from gesture_snake.config import GestureConfig
from gesture_snake.gestures import (
    CalibrationCollector,
    GestureClassifier,
    count_extended_fingers,
)
from gesture_snake.models import Direction, GestureAction, GestureMode, Landmark3D


def _synthetic_hand(
    index_vec: tuple[float, float] = (0.0, -0.9),
    *,
    fist: bool = False,
    open_palm: bool = False,
    origin: tuple[float, float] = (0.5, 0.6),
    scale: float = 0.16,
) -> list[Landmark3D]:
    ox, oy = origin
    lms = [Landmark3D(ox, oy, 0.0) for _ in range(21)]
    lms[0] = Landmark3D(ox, oy + scale, 0.0)        # wrist
    lms[9] = Landmark3D(ox, oy, 0.0)                # middle MCP
    lms[5] = Landmark3D(ox - scale * 0.25, oy, 0.0) # index MCP
    lms[17] = Landmark3D(ox + scale * 0.35, oy + scale * 0.12, 0.0)

    if open_palm:
        lms[3] = Landmark3D(ox - scale * 0.55, oy + scale * 0.35, 0.0)
        lms[4] = Landmark3D(ox - scale * 0.90, oy + scale * 0.15, 0.0)
        for mcp, pip, tip, dx in (
            (5, 6, 8, -0.25),
            (9, 10, 12, 0.0),
            (13, 14, 16, 0.2),
            (17, 18, 20, 0.38),
        ):
            lms[mcp] = Landmark3D(ox + scale * dx, oy, 0.0)
            lms[pip] = Landmark3D(ox + scale * dx, oy - scale * 0.45, 0.0)
            lms[tip] = Landmark3D(ox + scale * dx, oy - scale * 0.95, 0.0)
        return lms

    # Thumb tucked
    lms[3] = Landmark3D(ox - scale * 0.35, oy + scale * 0.25, 0.0)
    lms[4] = Landmark3D(ox - scale * 0.28, oy + scale * 0.15, 0.0)

    if fist:
        for pip, tip, dx in ((6, 8, -0.22), (10, 12, 0.0), (14, 16, 0.18), (18, 20, 0.34)):
            lms[pip] = Landmark3D(ox + scale * dx, oy + scale * 0.05, 0.0)
            lms[tip] = Landmark3D(ox + scale * dx, oy + scale * 0.30, 0.0)
        return lms

    vx, vy = index_vec
    lms[6] = Landmark3D(lms[5].x + vx * scale * 0.45, lms[5].y + vy * scale * 0.45, 0.0)
    lms[8] = Landmark3D(lms[5].x + vx * scale, lms[5].y + vy * scale, 0.0)
    for pip, tip, dx in ((10, 12, 0.0), (14, 16, 0.18), (18, 20, 0.34)):
        lms[pip] = Landmark3D(ox + scale * dx, oy + scale * 0.08, 0.0)
        lms[tip] = Landmark3D(ox + scale * dx, oy + scale * 0.30, 0.0)
    return lms


def test_point_deadzone_and_debounce() -> None:
    cfg = GestureConfig(point_deadzone=0.28, debounce_frames=2, axis_hysteresis=1.25)
    clf = GestureClassifier(cfg)

    neutral = _synthetic_hand(index_vec=(0.10, 0.08))
    out = clf.process(neutral, 0.0, GestureMode.POINT)
    assert out.hand_detected
    assert out.direction is None

    right = _synthetic_hand(index_vec=(0.95, 0.0))
    # First frame is debounced, second confirms RIGHT.
    out1 = clf.process(right, 0.033, GestureMode.POINT)
    assert out1.direction is None
    assert out1.noise_rejected
    out2 = clf.process(right, 0.066, GestureMode.POINT)
    assert out2.direction == Direction.RIGHT


def test_point_axis_hysteresis_prevents_diagonal_flicker() -> None:
    cfg = GestureConfig(
        point_deadzone=0.20,
        axis_hysteresis=1.30,
        debounce_frames=1,
        one_euro_min_cutoff=25.0,
        one_euro_beta=0.0,
    )
    clf = GestureClassifier(cfg)
    assert clf.process(_synthetic_hand((0.9, 0.0)), 0.0).direction == Direction.RIGHT

    # Slightly vertical diagonal (ratio 1.15 < 1.30) must stay locked on RIGHT.
    slightly_diag = _synthetic_hand((0.65, 0.75))
    assert clf.process(slightly_diag, 0.05).direction == Direction.RIGHT

    # Clearly vertical vector (ratio > 1.30) switches to DOWN.
    clear_down = _synthetic_hand((0.2, 0.95))
    assert clf.process(clear_down, 0.10).direction == Direction.DOWN


def test_pointing_straight_down_is_not_classified_as_fist() -> None:
    cfg = GestureConfig(point_deadzone=0.20, debounce_frames=1)
    clf = GestureClassifier(cfg)
    down = _synthetic_hand((0.0, 0.95))
    out = clf.process(down, 0.0, GestureMode.POINT)
    assert out.pose_label == "POINTING"
    assert out.direction == Direction.DOWN
    assert out.action == GestureAction.NONE


def test_swipe_mode_scale_invariant_and_cooldown() -> None:
    cfg = GestureConfig(swipe_threshold=2.5, swipe_cooldown_sec=0.3)
    clf = GestureClassifier(cfg)

    # First frame initializes previous fingertip position.
    assert clf.process(_synthetic_hand(origin=(0.30, 0.50), scale=0.15), 0.0, GestureMode.SWIPE).direction is None
    # Rapid rightward motion (~3.3 hand-scales/sec).
    out = clf.process(_synthetic_hand(origin=(0.45, 0.50), scale=0.15), 0.04, GestureMode.SWIPE)
    assert out.direction == Direction.RIGHT

    # Immediate follow-up inside cooldown window is suppressed.
    out_cd = clf.process(_synthetic_hand(origin=(0.60, 0.50), scale=0.15), 0.08, GestureMode.SWIPE)
    assert out_cd.direction is None


def test_fist_pause_and_open_palm_start() -> None:
    cfg = GestureConfig(pose_hold_frames=3, pose_cooldown_sec=0.5)
    clf = GestureClassifier(cfg)

    fist = _synthetic_hand(fist=True)
    count, _ = count_extended_fingers(fist)
    assert count == 0
    actions = [clf.process(fist, i * 0.04, GestureMode.POINT).action for i in range(3)]
    assert actions == [GestureAction.NONE, GestureAction.NONE, GestureAction.PAUSE_TOGGLE]

    palm = _synthetic_hand(open_palm=True)
    palm_count, _ = count_extended_fingers(palm)
    assert palm_count == 5
    actions_palm = [clf.process(palm, 0.7 + i * 0.04, GestureMode.POINT).action for i in range(3)]
    assert actions_palm[-1] == GestureAction.START_OR_RESTART


def test_calibration_collector_computes_adaptive_deadzone() -> None:
    collector = CalibrationCollector(duration_sec=1.0)
    for i in range(20):
        jitter_x = 0.04 * math.sin(i)
        jitter_y = 0.04 * math.cos(i)
        done = collector.add_landmarks(_synthetic_hand((0.15 + jitter_x, -0.10 + jitter_y)), i * 0.06)
    assert done
    profile = collector.finalize()
    assert profile.samples == 20
    assert abs(profile.neutral_offset_x - 0.15) < 0.03
    assert 0.22 <= profile.point_deadzone <= 0.50
