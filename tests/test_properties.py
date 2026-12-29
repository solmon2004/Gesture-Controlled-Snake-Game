"""Property-based invariant tests using Hypothesis."""

from __future__ import annotations

import math
from collections import deque

from hypothesis import given, settings
from hypothesis import strategies as st

from gesture_snake.config import GameConfig
from gesture_snake.filters import OneEuroFilter
from gesture_snake.game import SnakeEngine
from gesture_snake.models import Difficulty, Direction
from gesture_snake.resilience import AdaptiveQualityController


@settings(max_examples=40, deadline=None)
@given(
    width=st.integers(min_value=10, max_value=24),
    height=st.integers(min_value=8, max_value=18),
    difficulty=st.sampled_from(list(Difficulty)),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_obstacle_generation_preserves_full_reachability(
    width: int,
    height: int,
    difficulty: Difficulty,
    seed: int,
) -> None:
    cfg = GameConfig(grid_width=width, grid_height=height, initial_length=4)
    engine = SnakeEngine(config=cfg, difficulty=difficulty, seed=seed)
    assert engine.food is not None
    assert engine.food not in engine.obstacles
    assert engine.food not in engine.snake

    visited = {engine.snake[0]}
    q = deque([engine.snake[0]])
    while q:
        cx, cy = q.popleft()
        for d in Direction:
            nx, ny = cx + d.dx, cy + d.dy
            if engine.spec.wrap_walls:
                nx %= width
                ny %= height
            elif nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            nxt = (nx, ny)
            if nxt not in visited and nxt not in engine.obstacles:
                visited.add(nxt)
                q.append(nxt)
    assert len(visited) == width * height - len(engine.obstacles)


@settings(max_examples=40, deadline=None)
@given(
    moves=st.lists(st.sampled_from(list(Direction)), min_size=5, max_size=40),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_engine_never_reverses_or_produces_negative_score(
    moves: list[Direction],
    seed: int,
) -> None:
    engine = SnakeEngine(difficulty=Difficulty.ENDLESS, seed=seed)
    prev_score = 0
    for m in moves:
        prev_dir = engine.direction
        engine.queue_direction(m)
        engine.step()
        assert engine.score >= prev_score
        prev_score = engine.score
        assert not engine.direction.is_opposite(prev_dir)
        if not engine.alive:
            break


@settings(max_examples=60, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
    dts=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=40,
    ),
)
def test_one_euro_never_emits_nan_or_inf(values: list[float], dts: list[float]) -> None:
    flt = OneEuroFilter(min_cutoff=1.4, beta=0.35, d_cutoff=1.0)
    t = 0.0
    for idx, val in enumerate(values):
        t += dts[idx % len(dts)]
        out = flt.filter(val, t)
        assert math.isfinite(out)


@settings(max_examples=50, deadline=None)
@given(latencies=st.lists(st.floats(min_value=0.0, max_value=200.0), min_size=1, max_size=50))
def test_quality_controller_always_within_valid_bounds(latencies: list[float]) -> None:
    ctrl = AdaptiveQualityController()
    for p95 in latencies:
        ctrl.update(p95)
        assert 0 <= ctrl.tier_index < len(ctrl.tiers)
        assert ctrl.current.width >= 320
        assert ctrl.current.inference_stride >= 1
