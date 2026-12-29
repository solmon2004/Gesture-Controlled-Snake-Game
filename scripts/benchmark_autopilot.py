"""Algorithmic benchmark comparing Safe A* (tail-reachable) vs Greedy A* + Demo GIF generator."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gesture_snake.autopilot import choose_next_direction  # noqa: E402
from gesture_snake.config import GameConfig  # noqa: E402
from gesture_snake.game import SnakeEngine  # noqa: E402
from gesture_snake.models import Difficulty, Direction  # noqa: E402
from gesture_snake.storage import ReplayRecorder  # noqa: E402


def _random_safe_direction(engine: SnakeEngine, rng: random.Random) -> Direction | None:
    w, h = engine.config.grid_width, engine.config.grid_height
    hx, hy = engine.snake[0]
    safe: list[Direction] = []
    for d in Direction:
        if d.is_opposite(engine.direction):
            continue
        nx, ny = hx + d.dx, hy + d.dy
        if engine.spec.wrap_walls:
            nx %= w
            ny %= h
        elif nx < 0 or nx >= w or ny < 0 or ny >= h:
            continue
        nxt = (nx, ny)
        if nxt in engine.obstacles or nxt in engine.snake[:-1]:
            continue
        safe.append(d)
    return rng.choice(safe) if safe else None


def run_agent(
    agent: str,
    difficulty: Difficulty,
    games: int,
    max_ticks: int = 250,
    record_best_gif: Path | None = None,
) -> dict[str, float]:
    cfg = GameConfig(grid_width=16, grid_height=12, initial_length=4)
    scores: list[int] = []
    foods: list[int] = []
    ticks_list: list[int] = []
    best_score = -1
    best_recorder: ReplayRecorder | None = None

    for g in range(games):
        engine = SnakeEngine(config=cfg, difficulty=difficulty, seed=100 + g)
        rng = random.Random(500 + g)
        rec = ReplayRecorder(cfg.grid_width, cfg.grid_height) if record_best_gif is not None else None
        if rec is not None:
            rec.record(engine.export_frame())

        for _ in range(max_ticks):
            if agent == "Safe A*":
                move = choose_next_direction(engine, greedy_only=False)
            elif agent == "Greedy A*":
                move = choose_next_direction(engine, greedy_only=True)
            else:
                move = _random_safe_direction(engine, rng)
            if move is not None:
                engine.queue_direction(move)
            engine.advance_timers(1.0 / max(1.0, engine.current_tps))
            engine.step()
            if rec is not None:
                rec.record(engine.export_frame())
            if not engine.alive:
                break

        scores.append(engine.score)
        foods.append(engine.foods_eaten)
        ticks_list.append(engine.ticks)
        if rec is not None and engine.score > best_score:
            best_score = engine.score
            best_recorder = rec

    if record_best_gif is not None and best_recorder is not None and best_recorder.frames:
        best_recorder.export_gif(record_best_gif, cell_px=20, fps=10, stride=1)

    return {
        "avg_score": round(statistics.fmean(scores), 1),
        "max_score": float(max(scores)),
        "avg_foods": round(statistics.fmean(foods), 1),
        "avg_survival_ticks": round(statistics.fmean(ticks_list), 1),
    }


def plot_comparison(results: dict[str, dict[str, float]], out_path: Path) -> None:
    agents = list(results.keys())
    avg_scores = [results[a]["avg_score"] for a in agents]
    avg_ticks = [results[a]["avg_survival_ticks"] for a in agents]
    colors = ["#94a3b8", "#38bdf8", "#34d399"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), facecolor="#0d1117")
    for ax, title, vals in (
        (ax1, "Average Score (higher is better)", avg_scores),
        (ax2, "Average Survival Ticks (max 250)", avg_ticks),
    ):
        ax.set_facecolor("#161b22")
        bars = ax.bar(agents, vals, color=colors, width=0.58)
        ax.set_title(title, color="#f1f5f9", fontsize=10, pad=10)
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        vmax = max(vals) if max(vals) > 0 else 1.0
        for bar, v in zip(bars, vals, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, v + vmax * 0.03, f"{v:.1f}", ha="center", color="#e2e8f0", fontsize=9)
        ax.set_ylim(0, vmax * 1.22)

    fig.suptitle("Autopilot Algorithm Comparison (16×12 Normal w/ Obstacles)", color="#34d399", fontsize=11.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="#0d1117")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Snake autopilot strategies.")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--max-ticks", type=int, default=250)
    parser.add_argument("--gif", type=Path, default=ROOT / "docs" / "assets" / "demo.gif")
    args = parser.parse_args()

    results = {
        "Random Safe": run_agent("Random Safe", Difficulty.NORMAL, args.games, args.max_ticks),
        "Greedy A*": run_agent("Greedy A*", Difficulty.NORMAL, args.games, args.max_ticks),
        "Safe A*": run_agent(
            "Safe A*",
            Difficulty.NORMAL,
            args.games,
            args.max_ticks,
            record_best_gif=args.gif,
        ),
    }

    docs = ROOT / "docs"
    (docs / "autopilot_results.json").write_text(
        json.dumps({"games_per_agent": args.games, "max_ticks": args.max_ticks, "agents": results}, indent=2),
        encoding="utf-8",
    )
    plot_comparison(results, docs / "assets" / "autopilot_comparison.png")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
