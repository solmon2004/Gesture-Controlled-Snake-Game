"""Headless end-to-end lifecycle test driving the real app loop with a mock tracker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gesture_snake.config import CalibrationProfile
from gesture_snake.main import parse_args, run_app
from gesture_snake.models import (
    Direction,
    GestureAction,
    GestureMode,
    GestureOutput,
    TrackerSnapshot,
)


class MockHandTracker:
    """Deterministic tracker emitting scripted gesture states without a camera."""

    def __init__(self) -> None:
        self.calls = 0
        self.calibrating = False
        self.mode = GestureMode.POINT

    def set_gesture_mode(self, mode: GestureMode) -> None:
        self.mode = mode

    def get_metrics_counts(self) -> tuple[int, int]:
        return (6, 2)

    def reset_metrics(self) -> None:
        pass

    def start_calibration(self, duration_sec: float = 2.5) -> None:
        self.calibrating = True

    def cancel_calibration(self) -> None:
        self.calibrating = False

    def poll_calibration(self) -> tuple[float, CalibrationProfile | None]:
        if self.calibrating:
            self.calibrating = False
            return 1.0, CalibrationProfile(
                neutral_offset_x=0.02,
                neutral_offset_y=-0.01,
                point_deadzone=0.25,
                baseline_jitter=0.015,
                samples=30,
            )
        return 0.0, None

    def get_latest(self) -> tuple[TrackerSnapshot, Any]:
        self.calls += 1
        action = GestureAction.START_OR_RESTART if self.calls == 2 else GestureAction.NONE
        direction = Direction.DOWN if self.calls in (5, 6, 7) else Direction.RIGHT
        snap = TrackerSnapshot(
            hand_detected=True,
            gesture=GestureOutput(
                direction=direction,
                action=action,
                vector=(0.8, 0.0),
                magnitude=0.8,
                pose_label="OPEN_PALM" if action != GestureAction.NONE else "POINTING",
                hand_detected=True,
            ),
            cv_fps=30.0,
            inference_ms=14.2,
            p50_ms=13.5,
            p95_ms=18.8,
            p99_ms=21.0,
            quality_tier="HIGH",
            camera_available=True,
            status_message="Hand tracked",
        )
        return snap, None


def test_full_headless_app_lifecycle(tmp_path: Path, monkeypatch: Any) -> None:
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    tracker = MockHandTracker()
    args = parse_args(["--mute", "--record", "--difficulty", "easy", "--autopilot"])

    # Drive key toggles and pause/resume through real pygame event queue.
    orig_get = pygame.event.get
    frame_idx = {"n": 0}

    def scripted_events() -> list[Any]:
        frame_idx["n"] += 1
        n = frame_idx["n"]
        events = list(orig_get())
        key_map = {
            4: pygame.K_c,
            5: pygame.K_t,
            6: pygame.K_m,
            7: pygame.K_g,
            8: pygame.K_p,
            9: pygame.K_p,
            10: pygame.K_SPACE,
            12: pygame.K_SPACE,
            14: pygame.K_k,
            17: pygame.K_RETURN,
        }
        if n in key_map:
            events.append(pygame.event.Event(pygame.KEYDOWN, key=key_map[n]))
        return events

    monkeypatch.setattr(pygame.event, "get", scripted_events)
    result = run_app(args, root=tmp_path, tracker_override=tracker, max_frames=35)

    assert result["phase"] == "PLAYING"
    assert result["frames_rendered"] == 35
    assert (tmp_path / "data" / "logs" / "gesture_snake.log").exists()
    assert (tmp_path / "data" / "calibration.json").exists()


def test_difficulty_selection_via_mouse_click_and_keys(tmp_path: Path, monkeypatch: Any) -> None:
    import pygame

    from gesture_snake.config import GameConfig
    from gesture_snake.models import Difficulty
    from gesture_snake.renderer import GameRenderer

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    pygame.init()
    probe = GameRenderer(GameConfig())
    hard_center = probe.difficulty_rects[Difficulty.HARD].center
    pygame.quit()

    orig_get = pygame.event.get
    frame_idx = {"n": 0}

    def scripted_events() -> list[Any]:
        frame_idx["n"] += 1
        events = list(orig_get())
        if frame_idx["n"] == 2:
            events.append(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=hard_center))
        elif frame_idx["n"] == 4:
            events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_KP4))
        elif frame_idx["n"] == 6:
            events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        return events

    monkeypatch.setattr(pygame.event, "get", scripted_events)
    args = parse_args(["--no-camera", "--mute"])
    result = run_app(args, root=tmp_path, max_frames=12)
    assert result["phase"] == "PLAYING"
    assert result["difficulty"] == "ENDLESS"

    # Also confirm mouse click alone selects HARD before entering play.
    frame_idx["n"] = 0

    def click_only_events() -> list[Any]:
        frame_idx["n"] += 1
        events = list(orig_get())
        if frame_idx["n"] == 2:
            events.append(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=hard_center))
        return events

    monkeypatch.setattr(pygame.event, "get", click_only_events)
    click_result = run_app(args, root=tmp_path, max_frames=6)
    assert click_result["difficulty"] == "HARD"
