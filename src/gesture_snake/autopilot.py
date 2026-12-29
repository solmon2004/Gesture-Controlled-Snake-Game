"""Safe A* pathfinding autopilot with tail-reachability safety checks.

Provides both an interactive demo/comparison mode (``P`` key) and a headless
algorithmic benchmark showing how path safety outperforms naive greedy BFS.
"""

from __future__ import annotations

import heapq
from collections import deque

from .game import SnakeEngine
from .models import Direction, GridPos


def _step_pos(pos: GridPos, direction: Direction, w: int, h: int, wrap: bool) -> GridPos | None:
    nx = pos[0] + direction.dx
    ny = pos[1] + direction.dy
    if wrap:
        return (nx % w, ny % h)
    if 0 <= nx < w and 0 <= ny < h:
        return (nx, ny)
    return None


def _heuristic(a: GridPos, b: GridPos, w: int, h: int, wrap: bool) -> int:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    if wrap:
        dx = min(dx, w - dx)
        dy = min(dy, h - dy)
    return dx + dy


def a_star_path(
    start: GridPos,
    goal: GridPos,
    blocked: set[GridPos],
    width: int,
    height: int,
    wrap: bool,
) -> list[Direction] | None:
    """Find shortest cardinal path from ``start`` to ``goal`` avoiding ``blocked``."""
    if start == goal:
        return []

    open_heap: list[tuple[int, int, GridPos]] = [
        (_heuristic(start, goal, width, height, wrap), 0, start)
    ]
    g_score: dict[GridPos, int] = {start: 0}
    came_from: dict[GridPos, tuple[GridPos, Direction]] = {}

    while open_heap:
        _, g, current = heapq.heappop(open_heap)
        if g > g_score.get(current, 10**9):
            continue
        if current == goal:
            path: list[Direction] = []
            node = current
            while node != start:
                prev, direction = came_from[node]
                path.append(direction)
                node = prev
            path.reverse()
            return path

        for direction in Direction:
            nxt = _step_pos(current, direction, width, height, wrap)
            if nxt is None or (nxt in blocked and nxt != goal):
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, 10**9):
                g_score[nxt] = tentative_g
                came_from[nxt] = (current, direction)
                f = tentative_g + _heuristic(nxt, goal, width, height, wrap)
                heapq.heappush(open_heap, (f, tentative_g, nxt))
    return None


def _reachable_area(
    start: GridPos,
    target: GridPos | None,
    blocked: set[GridPos],
    width: int,
    height: int,
    wrap: bool,
) -> tuple[bool, int]:
    """Flood-fill from ``start`` returning ``(target_reachable, visited_count)``."""
    visited: set[GridPos] = {start}
    queue: deque[GridPos] = deque([start])
    found = start == target

    while queue:
        cx, cy = queue.popleft()
        for direction in Direction:
            nxt = _step_pos((cx, cy), direction, width, height, wrap)
            if nxt is None or nxt in visited:
                continue
            if nxt == target:
                found = True
            if nxt in blocked and nxt != target:
                continue
            visited.add(nxt)
            queue.append(nxt)

    return found, len(visited)


def _simulate_path(
    snake: list[GridPos],
    path: list[Direction],
    width: int,
    height: int,
    wrap: bool,
    grow_on_last: bool,
) -> list[GridPos]:
    body = deque(snake)
    last_idx = len(path) - 1
    for i, direction in enumerate(path):
        nxt = _step_pos(body[0], direction, width, height, wrap)
        if nxt is None:
            break
        body.appendleft(nxt)
        if not (grow_on_last and i == last_idx):
            body.pop()
    return list(body)


def choose_next_direction(engine: SnakeEngine, *, greedy_only: bool = False) -> Direction | None:
    """Select the next move for ``engine``.

    When ``greedy_only=False`` (default), verifies the snake can still reach its
    own tail after eating food; otherwise stalls toward the safest open region.
    """
    if not engine.alive or not engine.snake:
        return None

    w = engine.config.grid_width
    h = engine.config.grid_height
    wrap = engine.spec.wrap_walls
    head = engine.snake[0]
    tail = engine.snake[-1]
    body_blocked = engine.obstacles | set(engine.snake[:-1])

    # Prefer golden bonus food if close and safe, otherwise normal food.
    targets: list[GridPos] = []
    if engine.bonus_food is not None:
        targets.append(engine.bonus_food)
    if engine.food is not None:
        targets.append(engine.food)

    if not greedy_only:
        targets.sort(key=lambda t: _heuristic(head, t, w, h, wrap))

    for target in targets:
        path = a_star_path(head, target, body_blocked, w, h, wrap)
        if not path:
            continue
        if greedy_only:
            return path[0]
        # Verify tail remains reachable after taking this path and growing by 1.
        virtual_snake = _simulate_path(engine.snake, path, w, h, wrap, grow_on_last=True)
        virt_head = virtual_snake[0]
        virt_tail = virtual_snake[-1]
        virt_blocked = engine.obstacles | set(virtual_snake[1:-1])
        can_reach_tail, _ = _reachable_area(virt_head, virt_tail, virt_blocked, w, h, wrap)
        if can_reach_tail:
            return path[0]

    # Fallback: pick legal non-reversing move maximizing (tail_reachable, open_area, dist_to_tail).
    best_dir: Direction | None = None
    best_score: tuple[int, int, int] = (-1, -1, -1)

    for direction in Direction:
        if direction.is_opposite(engine.direction):
            continue
        nxt = _step_pos(head, direction, w, h, wrap)
        if nxt is None or nxt in engine.obstacles:
            continue
        growing = nxt == engine.food or nxt == engine.bonus_food
        collision_body = engine.snake if growing else engine.snake[:-1]
        if nxt in collision_body:
            continue

        new_snake = [nxt] + (engine.snake if growing else engine.snake[:-1])
        new_tail = new_snake[-1]
        new_blocked = engine.obstacles | set(new_snake[1:-1])
        tail_ok, area = _reachable_area(nxt, new_tail, new_blocked, w, h, wrap)
        tail_dist = _heuristic(nxt, tail, w, h, wrap)
        candidate_score = (1 if tail_ok else 0, area, tail_dist)
        if candidate_score > best_score:
            best_score = candidate_score
            best_dir = direction

    return best_dir
