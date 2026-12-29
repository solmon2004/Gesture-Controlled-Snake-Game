"""Offline Gesture Evaluation & Filter Ablation Study.

Evaluates GestureClassifier on a reproducible noisy landmark stress test
(or real recorded JSONL dataset via ``--dataset``), generates:
- Per-class Precision / Recall / F1 + Confusion Matrix PNG
- Filter Ablation (Raw vs Moving Avg vs EMA vs One-Euro) PNG + table
- ``docs/evaluation_results.json`` and ``docs/EVALUATION.md``
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gesture_snake.config import GestureConfig  # noqa: E402
from gesture_snake.dataset import LabeledFrame, load_dataset  # noqa: E402
from gesture_snake.filters import OneEuroFilter  # noqa: E402
from gesture_snake.gestures import GestureClassifier  # noqa: E402
from gesture_snake.models import GestureAction, GestureMode, Landmark3D  # noqa: E402

CLASSES = ["UP", "DOWN", "LEFT", "RIGHT", "FIST", "OPEN_PALM"]


def _synthetic_pose(
    label: str,
    rng: random.Random,
    *,
    noise_std: float = 0.012,
    scale_range: tuple[float, float] = (0.12, 0.22),
) -> list[Landmark3D]:
    scale = rng.uniform(*scale_range)
    ox = rng.uniform(0.35, 0.65)
    oy = rng.uniform(0.42, 0.68)
    lms = [Landmark3D(ox, oy, 0.0) for _ in range(21)]
    lms[0] = Landmark3D(ox, oy + scale, 0.0)
    lms[9] = Landmark3D(ox, oy, 0.0)
    lms[5] = Landmark3D(ox - scale * 0.25, oy, 0.0)
    lms[17] = Landmark3D(ox + scale * 0.35, oy + scale * 0.12, 0.0)

    if label == "OPEN_PALM":
        lms[3] = Landmark3D(ox - scale * 0.55, oy + scale * 0.35, 0.0)
        lms[4] = Landmark3D(ox - scale * 0.90, oy + scale * 0.15, 0.0)
        for mcp, pip, tip, dx in (
            (5, 6, 8, -0.25),
            (9, 10, 12, 0.0),
            (13, 14, 16, 0.20),
            (17, 18, 20, 0.38),
        ):
            lms[mcp] = Landmark3D(ox + scale * dx, oy, 0.0)
            lms[pip] = Landmark3D(ox + scale * dx, oy - scale * 0.45, 0.0)
            lms[tip] = Landmark3D(ox + scale * dx, oy - scale * 0.95, 0.0)
    elif label == "FIST":
        lms[3] = Landmark3D(ox - scale * 0.35, oy + scale * 0.25, 0.0)
        lms[4] = Landmark3D(ox - scale * 0.28, oy + scale * 0.15, 0.0)
        for pip, tip, dx in ((6, 8, -0.22), (10, 12, 0.0), (14, 16, 0.18), (18, 20, 0.34)):
            lms[pip] = Landmark3D(ox + scale * dx, oy + scale * 0.05, 0.0)
            lms[tip] = Landmark3D(ox + scale * dx, oy + scale * 0.30, 0.0)
    else:
        vec_map = {
            "UP": (0.0, -0.95),
            "DOWN": (0.0, 0.95),
            "LEFT": (-0.95, 0.0),
            "RIGHT": (0.95, 0.0),
        }
        vx, vy = vec_map[label]
        # Inject realistic angular tilt variation (+/- 18 degrees)
        jitter_ang = math.radians(rng.uniform(-18.0, 18.0))
        rx = vx * math.cos(jitter_ang) - vy * math.sin(jitter_ang)
        ry = vx * math.sin(jitter_ang) + vy * math.cos(jitter_ang)
        lms[3] = Landmark3D(ox - scale * 0.35, oy + scale * 0.25, 0.0)
        lms[4] = Landmark3D(ox - scale * 0.28, oy + scale * 0.15, 0.0)
        lms[6] = Landmark3D(lms[5].x + rx * scale * 0.45, lms[5].y + ry * scale * 0.45, 0.0)
        lms[8] = Landmark3D(lms[5].x + rx * scale, lms[5].y + ry * scale, 0.0)
        for pip, tip, dx in ((10, 12, 0.0), (14, 16, 0.18), (18, 20, 0.34)):
            lms[pip] = Landmark3D(ox + scale * dx, oy + scale * 0.08, 0.0)
            lms[tip] = Landmark3D(ox + scale * dx, oy + scale * 0.30, 0.0)

    return [
        Landmark3D(
            lm.x + rng.gauss(0.0, noise_std),
            lm.y + rng.gauss(0.0, noise_std),
            lm.z,
        )
        for lm in lms
    ]


def build_synthetic_dataset(episodes_per_class: int = 8, frames_per_episode: int = 24) -> list[LabeledFrame]:
    rng = random.Random(2026)
    frames: list[LabeledFrame] = []
    t = 0.0
    for _ in range(episodes_per_class):
        for label in CLASSES:
            for _ in range(frames_per_episode):
                lms = _synthetic_pose(label, rng, noise_std=0.010)
                frames.append(LabeledFrame(label=label, timestamp=t, landmarks=tuple(lms)))
                t += 1.0 / 30.0
    return frames


def evaluate_frames(frames: list[LabeledFrame]) -> dict[str, object]:
    cfg = GestureConfig(point_deadzone=0.28, axis_hysteresis=1.25, debounce_frames=2, pose_hold_frames=4, pose_cooldown_sec=0.0)
    clf = GestureClassifier(cfg)
    y_true: list[str] = []
    y_pred: list[str] = []
    activation_lags: list[int] = []
    accidental_reversals = 0
    prev_label: str | None = None
    episode_start_idx = 0
    activated_in_episode = False
    opposites = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}

    for idx, frame in enumerate(frames):
        if frame.label != prev_label:
            clf.reset_state()
            prev_label = frame.label
            episode_start_idx = idx
            activated_in_episode = False

        out = clf.process(frame.landmarks, frame.timestamp, GestureMode.POINT)
        if out.action == GestureAction.PAUSE_TOGGLE or out.pose_label == "FIST":
            pred = "FIST"
        elif out.action == GestureAction.START_OR_RESTART or out.pose_label == "OPEN_PALM":
            pred = "OPEN_PALM"
        elif out.direction is not None:
            pred = out.direction.name
        else:
            pred = "NEUTRAL"

        if pred == frame.label and not activated_in_episode:
            activation_lags.append(idx - episode_start_idx)
            activated_in_episode = True
        if frame.label in opposites and pred == opposites[frame.label]:
            accidental_reversals += 1

        y_true.append(frame.label)
        y_pred.append(pred)

    all_cols = CLASSES + ["NEUTRAL"]
    matrix = {t: {p: 0 for p in all_cols} for t in CLASSES}
    for t, p in zip(y_true, y_pred, strict=True):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    per_class: dict[str, dict[str, float]] = {}
    pred_counts = Counter(y_pred)
    true_counts = Counter(y_true)
    for cls in CLASSES:
        tp = matrix[cls][cls]
        prec = tp / pred_counts[cls] if pred_counts[cls] else 0.0
        rec = tp / true_counts[cls] if true_counts[cls] else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": true_counts[cls],
        }

    macro_f1 = statistics.fmean(m["f1"] for m in per_class.values())
    accuracy = sum(matrix[c][c] for c in CLASSES) / max(1, len(y_true))
    avg_lag_ms = (statistics.fmean(activation_lags) * (1000.0 / 30.0)) if activation_lags else 0.0

    return {
        "total_frames": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_activation_lag_ms": round(avg_lag_ms, 2),
        "accidental_reversals": accidental_reversals,
        "reversal_rate": round(accidental_reversals / max(1, len(y_true)), 5),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def run_filter_ablation(samples: int = 1800, fps: float = 60.0) -> list[dict[str, object]]:
    rng = random.Random(42)
    truths = [0.0 if (i // 300) % 2 == 0 else 1.0 for i in range(samples)]
    noisy = [truth + rng.gauss(0.0, 0.04) for truth in truths]

    def measure(name: str, filtered: list[float]) -> dict[str, object]:
        steady_errs = [
            abs(filtered[i] - truths[i])
            for i in range(samples)
            if (i % 300) > 25
        ]
        # Step response lag: frames to cross 0.90 after 0->1 transition at i=300, 900, 1500
        lags_ms: list[float] = []
        for step_idx in (300, 900, 1500):
            if step_idx >= samples:
                continue
            hit = next((k for k in range(step_idx, min(step_idx + 120, samples)) if filtered[k] >= 0.90), 120)
            lags_ms.append((hit - step_idx) * (1000.0 / fps))

        # False threshold crossings around deadzone (0.10) during 0-plateau
        crossings = 0
        prev_hi = False
        for i in range(samples):
            if 20 < (i % 600) < 290:
                hi = abs(filtered[i]) > 0.08
                if hi and not prev_hi:
                    crossings += 1
                prev_hi = hi

        return {
            "filter": name,
            "jitter_mae": round(statistics.fmean(steady_errs), 5),
            "step_lag_ms": round(statistics.fmean(lags_ms), 1),
            "false_triggers": crossings,
        }

    # 1. Raw
    raw_out = list(noisy)

    # 2. Moving Average (window=5)
    ma_buf: deque[float] = deque(maxlen=5)
    ma_out: list[float] = []
    for x in noisy:
        ma_buf.append(x)
        ma_out.append(sum(ma_buf) / len(ma_buf))

    # 3. EMA (alpha=0.25)
    ema_out: list[float] = []
    prev = noisy[0]
    for x in noisy:
        prev = 0.25 * x + 0.75 * prev
        ema_out.append(prev)

    # 4. One-Euro Filter (adaptive cutoff)
    oe = OneEuroFilter(min_cutoff=1.4, beta=0.8, d_cutoff=1.0)
    oe_out = [oe.filter(x, i / fps) for i, x in enumerate(noisy)]

    return [
        measure("Raw", raw_out),
        measure("Moving Avg (k=5)", ma_out),
        measure("EMA (alpha=0.25)", ema_out),
        measure("One-Euro (adaptive)", oe_out),
    ]


def plot_confusion_matrix(eval_data: dict[str, object], out_path: Path) -> None:
    matrix_dict = eval_data["confusion_matrix"]
    cols = CLASSES + ["NEUTRAL"]
    arr = np.array([[matrix_dict[r][c] for c in cols] for r in CLASSES], dtype=float)  # type: ignore[index]
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(8.2, 5.2), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    im = ax.imshow(norm, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(cols)), cols, rotation=28, ha="right", color="#e2e8f0", fontsize=9)
    ax.set_yticks(range(len(CLASSES)), CLASSES, color="#e2e8f0", fontsize=9)
    ax.set_xlabel("Predicted Class", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Ground Truth", color="#cbd5e1", fontsize=10)
    ax.set_title(
        f"Gesture Classification Confusion Matrix  (Accuracy: {eval_data['accuracy']:.1%}, Macro-F1: {eval_data['macro_f1']:.3f})",
        color="#34d399",
        fontsize=11,
        pad=12,
    )
    for r in range(len(CLASSES)):
        for c in range(len(cols)):
            val = int(arr[r, c])
            if val > 0:
                ax.text(
                    c, r, f"{val}\n({norm[r, c]:.0%})",
                    ha="center", va="center",
                    color="#0f172a" if norm[r, c] > 0.55 else "#f1f5f9",
                    fontsize=7.5,
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="#0d1117")
    plt.close(fig)


def plot_filter_ablation(ablation: list[dict[str, object]], out_path: Path) -> None:
    names = [str(row["filter"]) for row in ablation]
    maes = [float(row["jitter_mae"]) for row in ablation]  # type: ignore[arg-type]
    lags = [float(row["step_lag_ms"]) for row in ablation]  # type: ignore[arg-type]
    triggers = [int(row["false_triggers"]) for row in ablation]  # type: ignore[arg-type]
    colors = ["#94a3b8", "#38bdf8", "#f59e0b", "#34d399"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), facecolor="#0d1117")
    specs = [
        ("Steady-State Jitter MAE\n(lower is better)", maes, "{:.4f}"),
        ("Step-Response Lag (ms)\n(lower is better)", lags, "{:.1f}"),
        ("Deadzone False Triggers\n(lower is better)", triggers, "{:d}"),
    ]
    for ax, (title, vals, fmt) in zip(axes, specs, strict=True):
        ax.set_facecolor("#161b22")
        bars = ax.bar(range(len(names)), vals, color=colors, width=0.62)
        ax.set_xticks(range(len(names)), names, rotation=20, ha="right", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8.5)
        ax.set_title(title, color="#f1f5f9", fontsize=9.5, pad=10)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        vmax = max(vals) if max(vals) > 0 else 1.0
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + vmax * 0.03,
                fmt.format(v),
                ha="center", va="bottom", color="#e2e8f0", fontsize=8.2,
            )
        ax.set_ylim(0, vmax * 1.22)

    fig.suptitle("Smoothing Filter Ablation Study (σ=0.04 Gaussian Noise @ 60 Hz)", color="#34d399", fontsize=11.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="#0d1117")
    plt.close(fig)


def write_evaluation_markdown(
    eval_data: dict[str, object],
    ablation: list[dict[str, object]],
    source_label: str,
    out_path: Path,
) -> None:
    lines = [
        "# Gesture Pipeline Evaluation & Filter Ablation",
        "",
        f"> **Evaluation Source:** {source_label} (`{eval_data['total_frames']}` frames)",
        "> Reproduced via `python scripts/evaluate_gestures.py`",
        "",
        "## 1. Classification Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| **Overall Accuracy** | **{eval_data['accuracy']:.2%}** |",
        f"| **Macro-F1 Score** | **{eval_data['macro_f1']:.4f}** |",
        f"| **Mean Activation Lag (incl. debounce)** | **{eval_data['avg_activation_lag_ms']:.1f} ms** |",
        f"| **Accidental 180° Reversals** | **{eval_data['accidental_reversals']}** ({eval_data['reversal_rate']:.3%}) |",
        "",
        "### Per-Class Metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    per_class = eval_data["per_class"]
    for cls in CLASSES:
        m = per_class[cls]  # type: ignore[index]
        lines.append(f"| `{cls}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")

    lines.extend([
        "",
        "![Gesture Confusion Matrix](assets/confusion_matrix.png)",
        "",
        "## 2. Smoothing Filter Ablation Study",
        "",
        "Measured on a 1,800-sample square-wave step signal at 60 Hz with injected Gaussian noise (`σ = 0.04`):",
        "",
        "| Filter | Steady-State Jitter MAE ↓ | Step-Response Lag (ms) ↓ | Deadzone False Triggers ↓ |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for row in ablation:
        lines.append(
            f"| **{row['filter']}** | `{row['jitter_mae']:.5f}` | `{row['step_lag_ms']:.1f}` | `{row['false_triggers']}` |"
        )
    lines.extend([
        "",
        "![Filter Ablation Study](assets/filter_ablation.png)",
        "",
        "### Takeaway",
        "Static low-pass filters (`Moving Avg`, `EMA`) cut jitter at the cost of higher step-response lag. The **One-Euro filter** adapts its cutoff frequency proportionally to velocity (`fc = fc_min + β|dx/dt|`), keeping resting noise suppressed while snapping rapidly during intentional directional turns.",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate gesture classifier and smoothing filters.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional real recorded JSONL file or directory.")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args()

    if args.dataset is not None and args.dataset.exists():
        frames = load_dataset(args.dataset)
        source_label = f"Recorded JSONL dataset (`{args.dataset}`)"
    else:
        frames = build_synthetic_dataset()
        source_label = "Deterministic noisy synthetic landmark stress test (`σ=0.010`, ±18° tilt, scale 0.12–0.22)"

    eval_data = evaluate_frames(frames)
    ablation = run_filter_ablation()

    assets = args.docs_dir / "assets"
    plot_confusion_matrix(eval_data, assets / "confusion_matrix.png")
    plot_filter_ablation(ablation, assets / "filter_ablation.png")

    payload = {"source": source_label, "classification": eval_data, "filter_ablation": ablation}
    (args.docs_dir / "evaluation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_evaluation_markdown(eval_data, ablation, source_label, args.docs_dir / "EVALUATION.md")
    print(json.dumps({"accuracy": eval_data["accuracy"], "macro_f1": eval_data["macro_f1"], "ablation": ablation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
