"""Tests for Safe A* autopilot, adaptive quality controller, dataset I/O, and logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from gesture_snake.autopilot import a_star_path, choose_next_direction
from gesture_snake.config import GameConfig
from gesture_snake.dataset import DatasetRecorder, load_dataset
from gesture_snake.game import SnakeEngine
from gesture_snake.logging_setup import configure_logging
from gesture_snake.models import Difficulty, Direction, Landmark3D
from gesture_snake.resilience import AdaptiveQualityController


def test_a_star_finds_shortest_path_around_obstacle() -> None:
    blocked = {(2, 0), (2, 1), (2, 2)}
    path = a_star_path((0, 1), (4, 1), blocked, width=6, height=5, wrap=False)
    assert path is not None
    assert len(path) == 8


def test_safe_autopilot_reaches_food_and_survives_endless() -> None:
    cfg = GameConfig(grid_width=14, grid_height=12, initial_length=4)
    engine = SnakeEngine(config=cfg, difficulty=Difficulty.NORMAL, seed=11)
    for _ in range(120):
        move = choose_next_direction(engine)
        if move is not None:
            engine.queue_direction(move)
        engine.step()
        if not engine.alive:
            break
    assert engine.foods_eaten >= 3

    # Wrap-around endless mode sanity
    endless = SnakeEngine(config=cfg, difficulty=Difficulty.ENDLESS, seed=12)
    for _ in range(80):
        move = choose_next_direction(endless)
        if move is not None:
            endless.queue_direction(move)
        endless.step()
        if not endless.alive:
            break
    assert endless.ticks >= 40


def test_a_star_direct_route_and_unreachable_case() -> None:
    assert a_star_path((1, 1), (1, 1), set(), 5, 5, False) == []
    walled = {(1, 0), (0, 1), (2, 1), (1, 2)}
    assert a_star_path((1, 1), (4, 4), walled, 5, 5, False) is None
    assert Direction.RIGHT in Direction


def test_adaptive_quality_controller_hysteresis() -> None:
    ctrl = AdaptiveQualityController(
        target_p95_ms=45.0,
        recover_p95_ms=25.0,
        degrade_patience=2,
        recover_patience=3,
    )
    assert ctrl.current.level_name == "HIGH"
    assert ctrl.update(60.0) is None
    step_down = ctrl.update(62.0)
    assert step_down is not None and step_down.level_name == "BALANCED"

    # Neutral zone resets streaks without oscillating
    assert ctrl.update(35.0) is None
    assert ctrl.update(18.0) is None
    assert ctrl.update(18.0) is None
    step_up = ctrl.update(18.0)
    assert step_up is not None and step_up.level_name == "HIGH"
    assert ctrl.transitions == 2


def test_dataset_recorder_and_loader_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "up.jsonl"
    lms = [Landmark3D(i * 0.01, i * 0.02, 0.0) for i in range(21)]
    with DatasetRecorder(out, label="up") as rec:
        rec.record(lms, 0.5)
        rec.record(lms, 0.533)
        assert rec.count == 2

    loaded = load_dataset(tmp_path)
    assert len(loaded) == 2
    assert loaded[0].label == "UP"
    assert len(loaded[0].landmarks) == 21
    assert load_dataset(tmp_path / "missing.jsonl") == []


def test_structured_logging_writes_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "app.log"
    logger = configure_logging(level="INFO", log_json=True, log_file=log_file)
    logger.info("hello", extra={"fields": {"score": 42}})
    for h in logger.handlers:
        h.flush()
        h.close()
    logger.handlers.clear()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["msg"] == "hello"
    assert parsed["score"] == 42
    assert logging.getLogger("gesture_snake").name == "gesture_snake"


def test_safe_autopilot_fallback_when_food_is_trapped() -> None:
    cfg = GameConfig(grid_width=10, grid_height=8, initial_length=4)
    engine = SnakeEngine(config=cfg, difficulty=Difficulty.EASY, seed=1)
    engine.snake = [(2, 4), (1, 4), (1, 3), (1, 2)]
    engine.direction = Direction.RIGHT
    # Seal food inside right-hand dead-end pocket so greedy A* fails tail safety check.
    engine.food = (8, 4)
    engine.obstacles = {(7, 3), (7, 5), (8, 3), (8, 5), (9, 3), (9, 5)}
    move = choose_next_direction(engine, greedy_only=False)
    assert move is not None
    assert not move.is_opposite(engine.direction)

    # Completely unreachable food still selects safest legal stalling move.
    engine.obstacles.add((7, 4))
    stall = choose_next_direction(engine, greedy_only=False)
    assert stall is not None
    assert not stall.is_opposite(engine.direction)


def test_calibration_profile_roundtrip_and_fallback(tmp_path: Path) -> None:
    from gesture_snake.config import CalibrationProfile, GestureConfig

    path = tmp_path / "cal.json"
    assert CalibrationProfile.load(path).samples == 0

    prof = CalibrationProfile(
        neutral_offset_x=0.05,
        neutral_offset_y=-0.03,
        point_deadzone=0.31,
        baseline_jitter=0.02,
        samples=45,
    )
    prof.save(path)
    loaded = CalibrationProfile.load(path)
    assert loaded == prof

    gcfg = GestureConfig()
    loaded.apply_to(gcfg)
    assert gcfg.point_deadzone == 0.31

    # Corrupt file falls back cleanly
    path.write_text("{not-json", encoding="utf-8")
    assert CalibrationProfile.load(path).samples == 0
