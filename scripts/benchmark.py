"""Deterministic headless benchmark for Gesture Snake's CV/math & engine pipeline.

Runs with zero webcam or display dependency so metrics are reproducible anywhere
(including CI) and honest for README / resume reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gesture_snake.config import GestureConfig  # noqa: E402
from gesture_snake.filters import OneEuroFilter  # noqa: E402
from gesture_snake.game import SnakeEngine  # noqa: E402
from gesture_snake.gestures import GestureClassifier  # noqa: E402
from gesture_snake.models import Difficulty, Direction, GestureMode, Landmark3D  # noqa: E402
from gesture_snake.storage import percentile  # noqa: E402


def _make_hand(vx: float, vy: float, scale: float = 0.16) -> list[Landmark3D]:
    """Construct a synthetic 21-landmark hand pointing along (vx, vy)."""
    lms = [Landmark3D(0.5, 0.6, 0.0) for _ in range(21)]
    # Wrist and palm reference
    lms[0] = Landmark3D(0.5, 0.6 + scale, 0.0)
    lms[9] = Landmark3D(0.5, 0.6, 0.0)
    lms[5] = Landmark3D(0.46, 0.60, 0.0)
    lms[17] = Landmark3D(0.56, 0.62, 0.0)
    # Thumb tucked slightly
    lms[3] = Landmark3D(0.44, 0.64, 0.0)
    lms[4] = Landmark3D(0.45, 0.62, 0.0)
    # Index extended along target vector
    lms[6] = Landmark3D(0.46 + vx * scale * 0.45, 0.60 + vy * scale * 0.45, 0.0)
    lms[8] = Landmark3D(0.46 + vx * scale, 0.60 + vy * scale, 0.0)
    # Other fingers curled near palm
    for pip, tip, bx in ((10, 12, 0.50), (14, 16, 0.53), (18, 20, 0.56)):
        lms[pip] = Landmark3D(bx, 0.61, 0.0)
        lms[tip] = Landmark3D(bx, 0.64, 0.0)
    return lms


def benchmark_one_euro(samples: int = 2000) -> dict[str, float]:
    rng = random.Random(42)
    flt = OneEuroFilter(min_cutoff=1.4, beta=0.35, d_cutoff=1.0)
    raw_errs: list[float] = []
    flt_errs: list[float] = []

    for i in range(samples):
        t = i / 60.0
        truth = 0.0 if (i // 300) % 2 == 0 else 1.0
        noise = rng.gauss(0.0, 0.035)
        obs = truth + noise
        est = flt.filter(obs, t)
        # Exclude transient 15 frames right after step transitions to measure steady jitter
        if (i % 300) > 15:
            raw_errs.append(abs(obs - truth))
            flt_errs.append(abs(est - truth))

    raw_mae = statistics.fmean(raw_errs)
    flt_mae = statistics.fmean(flt_errs)
    reduction_pct = (1.0 - flt_mae / raw_mae) * 100.0 if raw_mae > 0 else 0.0
    return {
        "raw_jitter_mae": round(raw_mae, 5),
        "filtered_jitter_mae": round(flt_mae, 5),
        "jitter_reduction_pct": round(reduction_pct, 1),
    }


def benchmark_gesture_classifier(frames: int = 5000) -> dict[str, float]:
    rng = random.Random(7)
    cfg = GestureConfig()
    clf = GestureClassifier(cfg)
    latencies_us: list[float] = []

    for i in range(frames):
        angle = (i // 250) * (math.pi / 2.0)
        vx = math.cos(angle) * 0.9 + rng.gauss(0.0, 0.06)
        vy = math.sin(angle) * 0.9 + rng.gauss(0.0, 0.06)
        hand = _make_hand(vx, vy)
        t = i / 30.0
        t0 = time.perf_counter_ns()
        clf.process(hand, t, GestureMode.POINT)
        t1 = time.perf_counter_ns()
        latencies_us.append((t1 - t0) / 1000.0)

    total = max(1, clf.turns_accepted + clf.noise_rejected)
    return {
        "frames": frames,
        "classifier_p50_us": round(percentile(latencies_us, 50), 2),
        "classifier_p95_us": round(percentile(latencies_us, 95), 2),
        "classifier_p99_us": round(percentile(latencies_us, 99), 2),
        "max_throughput_fps": round(1_000_000.0 / max(statistics.fmean(latencies_us), 1e-3), 0),
        "noise_rejection_pct": round((clf.noise_rejected / total) * 100.0, 2),
    }


def benchmark_engine(ticks: int = 10000) -> dict[str, float]:
    engine = SnakeEngine(difficulty=Difficulty.ENDLESS, seed=123)
    dirs = list(Direction)
    rng = random.Random(123)
    t0 = time.perf_counter()
    resets = 0
    for _ in range(ticks):
        if rng.random() < 0.25:
            engine.queue_direction(rng.choice(dirs))
        engine.advance_timers(1.0 / 60.0)
        engine.step()
        if not engine.alive:
            resets += 1
            engine.reset(difficulty=Difficulty.ENDLESS)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "ticks": ticks,
        "elapsed_ms": round(elapsed * 1000.0, 2),
        "ticks_per_sec": round(ticks / elapsed, 0),
        "resets": resets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Gesture Snake benchmarks.")
    parser.add_argument("--ticks", type=int, default=10000)
    parser.add_argument("--frames", type=int, default=5000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = {
        "one_euro_filter": benchmark_one_euro(),
        "gesture_classifier": benchmark_gesture_classifier(frames=args.frames),
        "snake_engine": benchmark_engine(ticks=args.ticks),
    }

    print(json.dumps(results, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
