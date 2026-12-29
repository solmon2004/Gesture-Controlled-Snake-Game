"""Unit tests for leaderboard persistence, telemetry stats, and replay/GIF export."""

from __future__ import annotations

import json
from pathlib import Path

from gesture_snake.game import SnakeEngine
from gesture_snake.models import Difficulty
from gesture_snake.storage import LeaderboardStore, ReplayRecorder, TelemetryLogger, percentile


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([12.0], 95) == 12.0
    assert percentile([0.0, 10.0, 20.0, 30.0], 50) == 15.0
    assert abs(percentile([0.0, 10.0, 20.0, 30.0], 95) - 28.5) < 1e-6


def test_leaderboard_ranks_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    store = LeaderboardStore(path, limit_per_difficulty=3)
    assert store.record(Difficulty.NORMAL, 100, 5, 2, "GESTURE", "POINT")
    assert not store.record(Difficulty.NORMAL, 50, 3, 1, "KEYBOARD", "POINT")
    assert store.record(Difficulty.NORMAL, 200, 9, 4, "GESTURE", "SWIPE")
    assert not store.record(Difficulty.NORMAL, 120, 6, 3, "GESTURE", "POINT")

    reloaded = LeaderboardStore(path, limit_per_difficulty=3)
    entries = reloaded.entries_for(Difficulty.NORMAL)
    assert [e.score for e in entries] == [200, 120, 100]
    assert reloaded.top_score(Difficulty.NORMAL) == 200


def test_telemetry_logger_exports_json_and_csv(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path / "sessions")
    logger.sample(game_fps=59.5, cv_fps=29.2, inference_ms=14.0, dropped_frames=1)
    logger.sample(game_fps=60.0, cv_fps=30.0, inference_ms=22.0, dropped_frames=2)

    summary = logger.summarize(
        score=180,
        difficulty="NORMAL",
        input_mode="GESTURE",
        gesture_mode="POINT",
        duration_sec=42.5,
        turns_accepted=40,
        noise_rejected=10,
    )
    json_path = logger.export_session(summary)
    assert json_path.exists()
    assert (tmp_path / "sessions" / "sessions_summary.csv").exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["inference_p50_ms"] == 18.0
    assert parsed["jitter_rejection_rate"] == 0.2


def test_replay_recorder_json_and_gif_export(tmp_path: Path) -> None:
    engine = SnakeEngine(difficulty=Difficulty.EASY, seed=5)
    recorder = ReplayRecorder(engine.config.grid_width, engine.config.grid_height)
    for _ in range(5):
        engine.step()
        recorder.record(engine.export_frame())

    json_path = tmp_path / "replay.json"
    recorder.save_json(json_path, metadata={"score": engine.score})
    loaded = ReplayRecorder.load_json(json_path)
    assert len(loaded.frames) == 5

    gif_path = tmp_path / "demo.gif"
    try:
        import PIL  # noqa: F401
    except ImportError:
        return
    loaded.export_gif(gif_path, cell_px=8, fps=5)
    assert gif_path.exists() and gif_path.stat().st_size > 100
