"""CLI entry point and real-time game loop for Gesture-Controlled Snake."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .autopilot import choose_next_direction
from .config import AppPaths, CalibrationProfile, GameConfig, GestureConfig
from .dataset import DatasetRecorder
from .game import SnakeEngine
from .logging_setup import configure_logging
from .models import (
    Difficulty,
    Direction,
    GamePhase,
    GestureAction,
    GestureMode,
    InputSource,
    TrackerSnapshot,
)
from .storage import LeaderboardStore, ReplayRecorder, TelemetryLogger
from .tracker import HandTracker, ensure_model_file

logger = logging.getLogger("gesture_snake.main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gesture-snake",
        description="Real-time CV gesture-controlled Snake with One-Euro smoothing and telemetry.",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Run in keyboard/autopilot mode without initializing the webcam.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV webcam device index (default: 0).",
    )
    parser.add_argument(
        "--mode",
        choices=["point", "swipe"],
        default="point",
        help="Initial gesture recognition mode (default: point / virtual joystick).",
    )
    parser.add_argument(
        "--difficulty",
        choices=[d.value.lower() for d in Difficulty],
        default="normal",
        help="Initial difficulty preset (default: normal).",
    )
    parser.add_argument(
        "--autopilot",
        action="store_true",
        help="Enable safe A* autopilot immediately on play.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Start with replay recording enabled.",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Disable procedural sound effects.",
    )
    parser.add_argument(
        "--target-p95-ms",
        type=float,
        default=45.0,
        help="Latency SLO (ms) for adaptive CV resolution/stride control (default: 45).",
    )
    parser.add_argument(
        "--capture-label",
        type=str,
        default=None,
        help="Record anonymized 21-landmark JSONL frames tagged with this label (no video saved).",
    )
    parser.add_argument(
        "--capture-out",
        type=Path,
        default=None,
        help="Output JSONL file for --capture-label (default: data/datasets/<label>.jsonl).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Structured logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--log-json",
        action="store_true",
        help="Emit single-line JSON logs to console.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download MediaPipe hand_landmarker.task bundle and exit.",
    )
    return parser.parse_args(argv)


def _difficulty_from_key(key: int) -> Difficulty | None:
    import pygame

    mapping = {
        pygame.K_1: Difficulty.EASY,
        pygame.K_KP1: Difficulty.EASY,
        pygame.K_2: Difficulty.NORMAL,
        pygame.K_KP2: Difficulty.NORMAL,
        pygame.K_3: Difficulty.HARD,
        pygame.K_KP3: Difficulty.HARD,
        pygame.K_4: Difficulty.ENDLESS,
        pygame.K_KP4: Difficulty.ENDLESS,
    }
    return mapping.get(key)


def _cycle_difficulty(current: Difficulty, step: int) -> Difficulty:
    levels = list(Difficulty)
    idx = (levels.index(current) + step) % len(levels)
    return levels[idx]


def _direction_from_key(key: int) -> Direction | None:
    import pygame

    mapping = {
        pygame.K_UP: Direction.UP,
        pygame.K_w: Direction.UP,
        pygame.K_DOWN: Direction.DOWN,
        pygame.K_s: Direction.DOWN,
        pygame.K_LEFT: Direction.LEFT,
        pygame.K_a: Direction.LEFT,
        pygame.K_RIGHT: Direction.RIGHT,
        pygame.K_d: Direction.RIGHT,
    }
    return mapping.get(key)


def run_app(
    args: argparse.Namespace,
    *,
    root: Path | None = None,
    tracker_override: Any = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run the game loop. Supports tracker injection & frame cap for headless E2E tests."""
    import pygame

    from .audio import SoundBank
    from .renderer import BONUS_GOLD, FOOD_RED, GameRenderer

    paths = AppPaths(root=root or Path.cwd())
    configure_logging(
        level=args.log_level,
        log_json=args.log_json,
        log_file=paths.root / "data" / "logs" / "gesture_snake.log",
    )

    game_config = GameConfig()
    gesture_config = GestureConfig()
    profile = CalibrationProfile.load(paths.calibration_path)
    if profile.samples > 0:
        profile.apply_to(gesture_config)

    difficulty = Difficulty(args.difficulty.upper())
    gesture_mode = GestureMode(args.mode.upper())

    dataset_recorder: DatasetRecorder | None = None
    if args.capture_label:
        if args.no_camera and tracker_override is None:
            logger.warning("Ignoring --capture-label because --no-camera is active")
        else:
            label = args.capture_label.upper()
            out_path = args.capture_out or (
                paths.root / "data" / "datasets" / f"{label.lower()}.jsonl"
            )
            dataset_recorder = DatasetRecorder(out_path, label=label)
            logger.info(
                "Dataset capture active (landmarks only, no video)",
                extra={"fields": {"label": label, "output": str(out_path)}},
            )

    pygame.init()
    renderer = GameRenderer(game_config)
    sound = SoundBank(enabled=not args.mute)
    engine = SnakeEngine(config=game_config, difficulty=difficulty)
    leaderboard = LeaderboardStore(paths.high_scores_path)
    telemetry = TelemetryLogger(paths.sessions_dir)
    recorder = ReplayRecorder(game_config.grid_width, game_config.grid_height)

    tracker: Any = tracker_override
    owns_tracker = False
    if tracker is None and not args.no_camera:
        tracker = HandTracker(
            model_path=paths.model_path,
            gesture_config=gesture_config,
            gesture_mode=gesture_mode,
            camera_index=args.camera_index,
            target_p95_ms=args.target_p95_ms,
            dataset_recorder=dataset_recorder,
        )
        tracker.start()
        owns_tracker = True

    clock = pygame.time.Clock()
    phase = GamePhase.TITLE
    autopilot_enabled = bool(args.autopilot)
    input_source = (
        InputSource.AUTOPILOT
        if autopilot_enabled
        else (InputSource.GESTURE if tracker is not None else InputSource.KEYBOARD)
    )
    show_pip = True
    show_debug = True
    recording = bool(args.record)
    new_record = False
    last_export_msg = ""
    tick_accumulator = 0.0
    sample_timer = 0.0
    calibration_progress = 0.0
    pre_calibration_phase = GamePhase.TITLE
    last_render_ms = 0.0
    frames_rendered = 0
    running = True

    def start_run() -> None:
        nonlocal phase, tick_accumulator, new_record, last_export_msg
        engine.reset(difficulty=difficulty)
        telemetry.reset()
        recorder.clear()
        if recording:
            recorder.record(engine.export_frame())
        if tracker is not None:
            tracker.reset_metrics()
        tick_accumulator = 0.0
        new_record = False
        last_export_msg = ""
        phase = GamePhase.PLAYING
        logger.info("Run started", extra={"fields": {"difficulty": difficulty.value}})

    def finalize_run() -> None:
        nonlocal phase, new_record, last_export_msg
        phase = GamePhase.GAME_OVER
        new_record = leaderboard.record(
            difficulty=engine.difficulty,
            score=engine.score,
            foods_eaten=engine.foods_eaten,
            max_combo=engine.max_combo,
            input_mode=input_source.value,
            gesture_mode=gesture_mode.value,
        )
        turns, rejected = tracker.get_metrics_counts() if tracker is not None else (0, 0)
        summary = telemetry.summarize(
            score=engine.score,
            difficulty=engine.difficulty.value,
            input_mode=input_source.value,
            gesture_mode=gesture_mode.value,
            duration_sec=engine.elapsed_sec,
            turns_accepted=turns,
            noise_rejected=rejected,
        )
        log_path = telemetry.export_session(summary)
        last_export_msg = f"Telemetry saved: {log_path.name}"
        logger.info("Run finished", extra={"fields": summary})
        if recording and recorder.frames:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            json_path = paths.replays_dir / f"replay_{stamp}.json"
            recorder.save_json(json_path, metadata=summary)
            last_export_msg = f"Replay saved: {json_path.name}"

    def export_gif() -> None:
        nonlocal last_export_msg
        if not recorder.frames:
            renderer.show_banner("No replay frames yet — press R before playing")
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        gif_path = paths.replays_dir / f"snake_demo_{stamp}.gif"
        try:
            recorder.export_gif(gif_path, cell_px=16, fps=10)
            last_export_msg = f"GIF exported: {gif_path.name}"
            renderer.show_banner(f"Exported {gif_path.name}")
        except Exception as exc:
            logger.warning("GIF export failed", extra={"fields": {"error": str(exc)}})
            last_export_msg = f"GIF export failed: {exc}"
            renderer.show_banner("GIF export failed")

    try:
        while running:
            dt = min(clock.tick(game_config.target_fps) / 1000.0, 0.05)
            game_fps = clock.get_fps()
            renderer.update_effects(dt)

            if tracker is not None:
                snap, preview_rgb = tracker.get_latest()
            else:
                snap = TrackerSnapshot(
                    camera_available=False,
                    status_message="Keyboard / Autopilot mode (--no-camera)",
                )
                preview_rgb = None

            if phase == GamePhase.CALIBRATING and tracker is not None:
                calibration_progress, done_profile = tracker.poll_calibration()
                if done_profile is not None:
                    done_profile.save(paths.calibration_path)
                    sound.play("calibrate")
                    renderer.show_banner(
                        f"Calibrated! deadzone={done_profile.point_deadzone:.2f}"
                    )
                    phase = pre_calibration_phase

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and phase == GamePhase.TITLE
                ):
                    clicked_diff = renderer.hit_test_difficulty(event.pos)
                    if clicked_diff is not None:
                        difficulty = clicked_diff
                        engine.reset(difficulty=difficulty)
                        sound.play("turn")
                        renderer.show_banner(f"Difficulty: {difficulty.value}")
                    elif renderer.hit_test_start(event.pos):
                        start_run()
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_q:
                        running = False
                    elif key == pygame.K_c:
                        show_pip = not show_pip
                    elif key == pygame.K_t:
                        show_debug = not show_debug
                    elif key == pygame.K_m:
                        on = sound.toggle()
                        renderer.show_banner("SFX ON" if on else "SFX OFF")
                    elif key == pygame.K_p:
                        autopilot_enabled = not autopilot_enabled
                        input_source = (
                            InputSource.AUTOPILOT
                            if autopilot_enabled
                            else (InputSource.GESTURE if snap.camera_available else InputSource.KEYBOARD)
                        )
                        renderer.show_banner(
                            "A* Autopilot ON" if autopilot_enabled else "Autopilot OFF"
                        )
                    elif key == pygame.K_g:
                        gesture_mode = (
                            GestureMode.SWIPE
                            if gesture_mode == GestureMode.POINT
                            else GestureMode.POINT
                        )
                        if tracker is not None:
                            tracker.set_gesture_mode(gesture_mode)
                        renderer.show_banner(f"Gesture mode: {gesture_mode.value}")
                    elif key == pygame.K_r and phase != GamePhase.PAUSED:
                        recording = not recording
                        renderer.show_banner("Replay recording ON" if recording else "Recording OFF")
                    elif key == pygame.K_e and phase == GamePhase.GAME_OVER:
                        export_gif()
                    elif key == pygame.K_k and tracker is not None and snap.camera_available:
                        pre_calibration_phase = (
                            GamePhase.PAUSED if phase == GamePhase.PLAYING else phase
                        )
                        tracker.start_calibration(duration_sec=2.5)
                        phase = GamePhase.CALIBRATING
                    elif key == pygame.K_ESCAPE:
                        if phase == GamePhase.CALIBRATING:
                            if tracker is not None:
                                tracker.cancel_calibration()
                            phase = pre_calibration_phase
                        else:
                            phase = GamePhase.TITLE
                    elif key == pygame.K_RETURN and phase in (GamePhase.TITLE, GamePhase.GAME_OVER):
                        start_run()
                    elif key == pygame.K_SPACE and phase in (GamePhase.PLAYING, GamePhase.PAUSED):
                        sound.play("pause")
                        phase = GamePhase.PAUSED if phase == GamePhase.PLAYING else GamePhase.PLAYING
                    else:
                        picked_diff = _difficulty_from_key(key)
                        if picked_diff is not None and phase in (GamePhase.TITLE, GamePhase.GAME_OVER):
                            difficulty = picked_diff
                            engine.reset(difficulty=difficulty)
                            sound.play("turn")
                            renderer.show_banner(f"Difficulty: {difficulty.value}")
                        elif key in (pygame.K_LEFT, pygame.K_RIGHT) and phase in (
                            GamePhase.TITLE,
                            GamePhase.GAME_OVER,
                        ):
                            step = -1 if key == pygame.K_LEFT else 1
                            difficulty = _cycle_difficulty(difficulty, step)
                            engine.reset(difficulty=difficulty)
                            sound.play("turn")
                            renderer.show_banner(f"Difficulty: {difficulty.value}")
                        elif phase == GamePhase.PLAYING:
                            direction = _direction_from_key(key)
                            if direction is not None and engine.queue_direction(direction):
                                autopilot_enabled = False
                                input_source = InputSource.KEYBOARD
                                sound.play("turn")

            if tracker is not None and snap.hand_detected:
                if snap.gesture.action == GestureAction.START_OR_RESTART and phase in (
                    GamePhase.TITLE,
                    GamePhase.GAME_OVER,
                ):
                    input_source = InputSource.GESTURE
                    start_run()
                elif snap.gesture.action == GestureAction.PAUSE_TOGGLE and phase in (
                    GamePhase.PLAYING,
                    GamePhase.PAUSED,
                ):
                    sound.play("pause")
                    phase = GamePhase.PAUSED if phase == GamePhase.PLAYING else GamePhase.PLAYING
                elif (
                    phase == GamePhase.PLAYING
                    and not autopilot_enabled
                    and snap.gesture.direction is not None
                    and engine.queue_direction(snap.gesture.direction)
                ):
                    input_source = InputSource.GESTURE

            if phase == GamePhase.PLAYING:
                timer_events = engine.advance_timers(dt)
                for ev in timer_events:
                    if ev.kind == "bonus_expired" and ev.pos is not None:
                        renderer.spawn_burst(ev.pos, (148, 163, 184), count=8)

                tick_interval = 1.0 / engine.current_tps
                tick_accumulator += dt
                while tick_accumulator >= tick_interval and engine.alive:
                    tick_accumulator -= tick_interval
                    if autopilot_enabled:
                        ai_dir = choose_next_direction(engine)
                        if ai_dir is not None:
                            engine.queue_direction(ai_dir)
                            input_source = InputSource.AUTOPILOT
                    events = engine.step()
                    if recording:
                        recorder.record(engine.export_frame())
                    for ev in events:
                        if ev.kind == "ate_food" and ev.pos is not None:
                            renderer.spawn_burst(ev.pos, FOOD_RED, count=14)
                            sound.play("eat")
                        elif ev.kind == "ate_bonus" and ev.pos is not None:
                            renderer.spawn_burst(ev.pos, BONUS_GOLD, count=24)
                            sound.play("bonus")
                        elif ev.kind == "game_over":
                            renderer.trigger_shake(strength=8.0, duration_sec=0.28)
                            sound.play("game_over")
                            finalize_run()
                            break
                    tick_interval = 1.0 / engine.current_tps

                sample_timer += dt
                if sample_timer >= 0.25:
                    sample_timer = 0.0
                    telemetry.sample(
                        game_fps=game_fps,
                        cv_fps=snap.cv_fps,
                        inference_ms=snap.inference_ms,
                        dropped_frames=snap.dropped_frames,
                        capture_ms=snap.stages.capture_ms,
                        preprocess_ms=snap.stages.preprocess_ms,
                        filter_ms=snap.stages.filter_classify_ms,
                        render_ms=last_render_ms,
                    )

            alpha = (tick_accumulator * engine.current_tps) if phase == GamePhase.PLAYING else 0.0
            t_ren_start = time.perf_counter_ns()
            renderer.render(
                engine=engine,
                phase=phase,
                alpha=alpha,
                best_score=leaderboard.top_score(engine.difficulty),
                game_fps=game_fps,
                tracker=snap,
                preview_rgb=preview_rgb,
                gesture_config=gesture_config,
                gesture_mode=gesture_mode,
                input_source=input_source,
                show_pip=show_pip,
                show_debug=show_debug,
                sound_enabled=sound.enabled,
                recording=recording,
                calibration_progress=calibration_progress,
                leaderboard=leaderboard.entries_for(engine.difficulty),
                new_record=new_record,
                last_export_msg=last_export_msg,
                render_ms=last_render_ms,
            )
            last_render_ms = (time.perf_counter_ns() - t_ren_start) / 1_000_000.0
            frames_rendered += 1
            if max_frames is not None and frames_rendered >= max_frames:
                running = False
    finally:
        if owns_tracker and tracker is not None:
            tracker.stop()
        elif dataset_recorder is not None:
            dataset_recorder.close()
        pygame.quit()

    return {
        "phase": phase.value,
        "difficulty": engine.difficulty.value,
        "score": engine.score,
        "ticks": engine.ticks,
        "frames_rendered": frames_rendered,
        "replay_frames": len(recorder.frames),
        "last_export_msg": last_export_msg,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = AppPaths(root=Path.cwd())
    if args.download_model:
        target = ensure_model_file(paths.model_path)
        print(f"Downloaded MediaPipe HandLandmarker model to {target}")
        return 0
    run_app(args, root=paths.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
