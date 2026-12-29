"""Unit tests for the pure headless SnakeEngine."""

from __future__ import annotations

from collections import deque

from gesture_snake.config import GameConfig
from gesture_snake.game import ReplayFrame, SnakeEngine
from gesture_snake.models import Difficulty, Direction


def test_initial_state_and_safe_obstacles() -> None:
    cfg = GameConfig(grid_width=20, grid_height=16)
    engine = SnakeEngine(config=cfg, difficulty=Difficulty.HARD, seed=42)
    assert engine.alive
    assert len(engine.snake) == cfg.initial_length
    assert len(engine.obstacles) == engine.spec.obstacle_count
    assert engine.food is not None
    assert engine.food not in engine.obstacles
    assert engine.food not in engine.snake

    # Confirm all empty cells are reachable via BFS from snake head.
    visited = {engine.snake[0]}
    q = deque([engine.snake[0]])
    while q:
        cx, cy = q.popleft()
        for d in Direction:
            nx, ny = cx + d.dx, cy + d.dy
            if 0 <= nx < cfg.grid_width and 0 <= ny < cfg.grid_height:
                nxt = (nx, ny)
                if nxt not in visited and nxt not in engine.obstacles:
                    visited.add(nxt)
                    q.append(nxt)
    assert len(visited) == cfg.grid_width * cfg.grid_height - len(engine.obstacles)


def test_reversal_guard_and_input_buffer() -> None:
    engine = SnakeEngine(difficulty=Difficulty.EASY, seed=1)
    assert engine.direction == Direction.RIGHT

    # Direct 180-degree reversal is blocked.
    assert not engine.queue_direction(Direction.LEFT)
    # Rapid two-turn sequence (UP then LEFT) buffers properly across ticks.
    assert engine.queue_direction(Direction.UP)
    assert engine.queue_direction(Direction.LEFT)

    engine.step()
    assert engine.direction == Direction.UP
    engine.step()
    assert engine.direction == Direction.LEFT


def test_wall_collision_vs_endless_wrap() -> None:
    cfg = GameConfig(grid_width=10, grid_height=10, initial_length=3)

    normal = SnakeEngine(config=cfg, difficulty=Difficulty.EASY, seed=2)
    for _ in range(10):
        normal.step()
        if not normal.alive:
            break
    assert not normal.alive
    assert normal.death_reason == "wall"

    endless = SnakeEngine(config=cfg, difficulty=Difficulty.ENDLESS, seed=2)
    endless.obstacles.clear()
    for _ in range(15):
        endless.step()
    assert endless.alive
    assert 0 <= endless.snake[0][0] < cfg.grid_width


def test_eating_food_combo_and_bonus_spawn() -> None:
    cfg = GameConfig(grid_width=14, grid_height=12, initial_length=3)
    engine = SnakeEngine(config=cfg, difficulty=Difficulty.EASY, seed=7)
    engine.obstacles.clear()

    interval = engine.spec.bonus_spawn_interval
    initial_len = len(engine.snake)
    for i in range(interval):
        hx, hy = engine.snake[0]
        engine.food = (hx + engine.direction.dx, hy + engine.direction.dy)
        events = engine.step()
        assert any(e.kind == "ate_food" for e in events)
        assert engine.combo == i + 1

    assert len(engine.snake) == initial_len + interval
    assert engine.bonus_food is not None
    assert engine.score > 0

    # Expire bonus food via timer
    expired = engine.advance_timers(cfg.bonus_lifetime_sec + 0.5)
    assert any(e.kind == "bonus_expired" for e in expired)
    assert engine.bonus_food is None


def test_self_collision_and_obstacle_collision() -> None:
    cfg = GameConfig(grid_width=12, grid_height=12, initial_length=4)
    engine = SnakeEngine(config=cfg, difficulty=Difficulty.NORMAL, seed=3)
    engine.obstacles = {(engine.snake[0][0] + 1, engine.snake[0][1])}
    events = engine.step()
    assert not engine.alive
    assert engine.death_reason == "obstacle"
    assert any(e.kind == "game_over" for e in events)

    # Self-collision check using a tight 5-cell loop
    engine2 = SnakeEngine(config=cfg, difficulty=Difficulty.EASY, seed=3)
    engine2.snake = [(5, 5), (5, 4), (4, 4), (4, 5), (4, 6)]
    engine2.direction = Direction.LEFT
    engine2.step()
    assert not engine2.alive
    assert engine2.death_reason == "self"


def test_replay_frame_roundtrip() -> None:
    engine = SnakeEngine(difficulty=Difficulty.NORMAL, seed=9)
    frame = engine.export_frame()
    restored = ReplayFrame.from_dict(frame.to_dict())
    assert restored == frame
