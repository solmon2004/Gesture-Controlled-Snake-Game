"""Pure headless Snake game engine with zero CV or UI dependencies."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from .config import DIFFICULTY_SPECS, DifficultySpec, GameConfig
from .models import Difficulty, Direction, GridPos


@dataclass(frozen=True, slots=True)
class GameEvent:
    """Discrete gameplay event emitted during a simulation tick."""

    kind: str  # "ate_food" | "ate_bonus" | "bonus_spawned" | "bonus_expired" | "game_over" | "turn"
    pos: GridPos | None = None
    value: int = 0


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    """Compact serializable snapshot for session replay / GIF export."""

    tick: int
    score: int
    combo: int
    alive: bool
    direction: str
    snake: tuple[GridPos, ...]
    food: GridPos | None
    bonus_food: GridPos | None
    bonus_ratio: float
    obstacles: tuple[GridPos, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "tick": self.tick,
            "score": self.score,
            "combo": self.combo,
            "alive": self.alive,
            "direction": self.direction,
            "snake": [list(p) for p in self.snake],
            "food": list(self.food) if self.food is not None else None,
            "bonus_food": list(self.bonus_food) if self.bonus_food is not None else None,
            "bonus_ratio": round(self.bonus_ratio, 3),
            "obstacles": [list(p) for p in self.obstacles],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayFrame:
        food_raw = data.get("food")
        bonus_raw = data.get("bonus_food")
        return cls(
            tick=int(data["tick"]),
            score=int(data["score"]),
            combo=int(data["combo"]),
            alive=bool(data["alive"]),
            direction=str(data["direction"]),
            snake=tuple((int(p[0]), int(p[1])) for p in data["snake"]),
            food=(int(food_raw[0]), int(food_raw[1])) if food_raw is not None else None,
            bonus_food=(int(bonus_raw[0]), int(bonus_raw[1])) if bonus_raw is not None else None,
            bonus_ratio=float(data.get("bonus_ratio", 0.0)),
            obstacles=tuple((int(p[0]), int(p[1])) for p in data.get("obstacles", [])),
        )


class SnakeEngine:
    """Grid-based Snake engine with BFS-validated obstacles, bonus food, and input buffering."""

    def __init__(
        self,
        config: GameConfig | None = None,
        difficulty: Difficulty = Difficulty.NORMAL,
        seed: int | None = None,
    ) -> None:
        self.config = config or GameConfig()
        self.difficulty = difficulty
        self._rng = random.Random(seed)
        self._seed = seed

        self.snake: list[GridPos] = []
        self.prev_snake: list[GridPos] = []
        self.direction: Direction = Direction.RIGHT
        self._input_queue: deque[Direction] = deque(maxlen=2)

        self.obstacles: set[GridPos] = set()
        self.food: GridPos | None = None
        self.bonus_food: GridPos | None = None
        self.bonus_remaining_sec: float = 0.0

        self.score: int = 0
        self.foods_eaten: int = 0
        self.bonus_eaten: int = 0
        self.combo: int = 0
        self.max_combo: int = 0
        self.combo_remaining_sec: float = 0.0

        self.ticks: int = 0
        self.elapsed_sec: float = 0.0
        self.alive: bool = True
        self.victory: bool = False
        self.death_reason: str = ""
        self._pending_events: list[GameEvent] = []

        self.reset(difficulty=difficulty, seed=seed)

    @property
    def spec(self) -> DifficultySpec:
        return DIFFICULTY_SPECS[self.difficulty]

    @property
    def current_tps(self) -> float:
        spec = self.spec
        return min(spec.max_tps, spec.base_tps + self.foods_eaten * spec.speed_increment)

    @property
    def bonus_ratio(self) -> float:
        if self.bonus_food is None or self.config.bonus_lifetime_sec <= 0:
            return 0.0
        return max(0.0, min(1.0, self.bonus_remaining_sec / self.config.bonus_lifetime_sec))

    @property
    def combo_ratio(self) -> float:
        if self.combo <= 0 or self.config.combo_window_sec <= 0:
            return 0.0
        return max(0.0, min(1.0, self.combo_remaining_sec / self.config.combo_window_sec))

    def reset(
        self,
        difficulty: Difficulty | None = None,
        seed: int | None = None,
    ) -> None:
        if difficulty is not None:
            self.difficulty = difficulty
        if seed is not None:
            self._seed = seed
            self._rng = random.Random(seed)
        elif self._seed is not None:
            self._rng = random.Random(self._seed)

        cx = self.config.grid_width // 2
        cy = self.config.grid_height // 2
        length = min(self.config.initial_length, cx)
        self.snake = [(cx - i, cy) for i in range(length)]
        self.prev_snake = list(self.snake)
        self.direction = Direction.RIGHT
        self._input_queue.clear()

        self.obstacles = self._generate_obstacles(self.spec.obstacle_count)
        self.food = self._spawn_empty_cell()
        self.bonus_food = None
        self.bonus_remaining_sec = 0.0

        self.score = 0
        self.foods_eaten = 0
        self.bonus_eaten = 0
        self.combo = 0
        self.max_combo = 0
        self.combo_remaining_sec = 0.0

        self.ticks = 0
        self.elapsed_sec = 0.0
        self.alive = True
        self.victory = False
        self.death_reason = ""
        self._pending_events.clear()

    def queue_direction(self, new_dir: Direction) -> bool:
        """Buffer a direction change while blocking 180-degree reversals and duplicates."""
        if not self.alive:
            return False
        reference = self._input_queue[-1] if self._input_queue else self.direction
        if new_dir == reference or new_dir.is_opposite(reference):
            return False
        if len(self._input_queue) == self._input_queue.maxlen:
            self._input_queue[-1] = new_dir
        else:
            self._input_queue.append(new_dir)
        return True

    def advance_timers(self, dt: float) -> list[GameEvent]:
        """Update real-time timers (bonus countdown, combo window, elapsed time)."""
        if not self.alive or dt <= 0:
            return []

        events: list[GameEvent] = []
        self.elapsed_sec += dt

        if self.bonus_food is not None:
            self.bonus_remaining_sec -= dt
            if self.bonus_remaining_sec <= 0.0:
                expired_pos = self.bonus_food
                self.bonus_food = None
                self.bonus_remaining_sec = 0.0
                events.append(GameEvent(kind="bonus_expired", pos=expired_pos))

        if self.combo > 0:
            self.combo_remaining_sec -= dt
            if self.combo_remaining_sec <= 0.0:
                self.combo = 0
                self.combo_remaining_sec = 0.0

        return events

    def step(self) -> list[GameEvent]:
        """Advance the snake by exactly one grid tick and emit resulting events."""
        if not self.alive:
            return []

        events: list[GameEvent] = []
        self.prev_snake = list(self.snake)

        if self._input_queue:
            next_dir = self._input_queue.popleft()
            if not next_dir.is_opposite(self.direction):
                self.direction = next_dir
                events.append(GameEvent(kind="turn", pos=self.snake[0]))

        head_x, head_y = self.snake[0]
        nx = head_x + self.direction.dx
        ny = head_y + self.direction.dy

        if self.spec.wrap_walls:
            nx %= self.config.grid_width
            ny %= self.config.grid_height
        elif nx < 0 or nx >= self.config.grid_width or ny < 0 or ny >= self.config.grid_height:
            self.alive = False
            self.death_reason = "wall"
            events.append(GameEvent(kind="game_over", pos=(head_x, head_y)))
            return events

        new_head = (nx, ny)
        if new_head in self.obstacles:
            self.alive = False
            self.death_reason = "obstacle"
            events.append(GameEvent(kind="game_over", pos=new_head))
            return events

        ate_normal = new_head == self.food
        ate_bonus = new_head == self.bonus_food
        growing = ate_normal or ate_bonus

        # Moving into the tail cell is legal when not growing because the tail vacates it.
        body_to_check = self.snake if growing else self.snake[:-1]
        if new_head in body_to_check:
            self.alive = False
            self.death_reason = "self"
            events.append(GameEvent(kind="game_over", pos=new_head))
            return events

        self.snake.insert(0, new_head)
        if not growing:
            self.snake.pop()

        self.ticks += 1

        if ate_normal:
            self.foods_eaten += 1
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            self.combo_remaining_sec = self.config.combo_window_sec
            combo_factor = 1.0 + 0.15 * min(self.combo - 1, 8)
            points = round(
                self.config.base_food_points * self.spec.score_multiplier * combo_factor
            )
            self.score += points
            events.append(GameEvent(kind="ate_food", pos=new_head, value=points))

            self.food = self._spawn_empty_cell()
            if self.food is None:
                self.alive = False
                self.victory = True
                self.death_reason = "victory"
                events.append(GameEvent(kind="game_over", pos=new_head, value=1))
                return events

            if (
                self.bonus_food is None
                and self.foods_eaten % self.spec.bonus_spawn_interval == 0
            ):
                spawned = self._spawn_empty_cell()
                if spawned is not None:
                    self.bonus_food = spawned
                    self.bonus_remaining_sec = self.config.bonus_lifetime_sec
                    events.append(GameEvent(kind="bonus_spawned", pos=spawned))

        if ate_bonus:
            self.bonus_eaten += 1
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            self.combo_remaining_sec = self.config.combo_window_sec
            bonus_points = round(
                self.config.bonus_food_points
                * self.spec.score_multiplier
                * (1.0 + 0.5 * self.bonus_ratio)
            )
            self.score += bonus_points
            self.bonus_food = None
            self.bonus_remaining_sec = 0.0
            events.append(GameEvent(kind="ate_bonus", pos=new_head, value=bonus_points))

        return events

    def export_frame(self) -> ReplayFrame:
        return ReplayFrame(
            tick=self.ticks,
            score=self.score,
            combo=self.combo,
            alive=self.alive,
            direction=self.direction.name,
            snake=tuple(self.snake),
            food=self.food,
            bonus_food=self.bonus_food,
            bonus_ratio=self.bonus_ratio,
            obstacles=tuple(sorted(self.obstacles)),
        )

    def _spawn_empty_cell(self) -> GridPos | None:
        occupied = set(self.snake) | self.obstacles
        if self.food is not None:
            occupied.add(self.food)
        if self.bonus_food is not None:
            occupied.add(self.bonus_food)

        candidates = [
            (x, y)
            for x in range(self.config.grid_width)
            for y in range(self.config.grid_height)
            if (x, y) not in occupied
        ]
        if not candidates:
            return None
        return self._rng.choice(candidates)

    def _generate_obstacles(self, count: int) -> set[GridPos]:
        if count <= 0:
            return set()

        w, h = self.config.grid_width, self.config.grid_height
        head_x, head_y = self.snake[0]
        protected = set(self.snake)
        # Keep a generous safe runway directly in front of the initial spawn.
        for dx in range(-2, 6):
            for dy in range(-2, 3):
                px = (head_x + dx) % w if self.spec.wrap_walls else head_x + dx
                py = (head_y + dy) % h if self.spec.wrap_walls else head_y + dy
                if 0 <= px < w and 0 <= py < h:
                    protected.add((px, py))

        candidates = [
            (x, y)
            for x in range(1, w - 1)
            for y in range(1, h - 1)
            if (x, y) not in protected
        ]
        self._rng.shuffle(candidates)

        obstacles: set[GridPos] = set()
        for cell in candidates:
            if len(obstacles) >= count:
                break
            obstacles.add(cell)
            if not self._all_empty_cells_reachable(obstacles):
                obstacles.remove(cell)
        return obstacles

    def _all_empty_cells_reachable(self, obstacles: set[GridPos]) -> bool:
        """BFS check guaranteeing obstacles never seal off any pocket of the board."""
        w, h = self.config.grid_width, self.config.grid_height
        total_empty = w * h - len(obstacles)
        start = self.snake[0]
        if start in obstacles:
            return False

        visited: set[GridPos] = {start}
        queue: deque[GridPos] = deque([start])
        while queue:
            cx, cy = queue.popleft()
            for direction in Direction:
                nx = cx + direction.dx
                ny = cy + direction.dy
                if self.spec.wrap_walls:
                    nx %= w
                    ny %= h
                elif nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                nxt = (nx, ny)
                if nxt not in visited and nxt not in obstacles:
                    visited.add(nxt)
                    queue.append(nxt)

        return len(visited) == total_empty
