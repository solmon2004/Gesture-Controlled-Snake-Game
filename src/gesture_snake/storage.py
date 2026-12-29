"""Persistence helpers: per-difficulty leaderboard, telemetry logs, replays, and GIF export."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .game import ReplayFrame
from .models import Difficulty


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass(frozen=True, slots=True)
class LeaderboardEntry:
    """Single saved high-score record."""

    score: int
    foods_eaten: int
    max_combo: int
    input_mode: str
    gesture_mode: str
    timestamp: str


class LeaderboardStore:
    """Stores top-N scores per difficulty preset as JSON."""

    def __init__(self, path: Path, limit_per_difficulty: int = 5) -> None:
        self.path = path
        self.limit = limit_per_difficulty
        self._data: dict[str, list[LeaderboardEntry]] = {}
        self.load()

    def load(self) -> None:
        self._data = {diff.value: [] for diff in Difficulty}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for key, entries in raw.items():
            if key not in self._data or not isinstance(entries, list):
                continue
            parsed: list[LeaderboardEntry] = []
            for item in entries:
                try:
                    parsed.append(
                        LeaderboardEntry(
                            score=int(item["score"]),
                            foods_eaten=int(item.get("foods_eaten", 0)),
                            max_combo=int(item.get("max_combo", 0)),
                            input_mode=str(item.get("input_mode", "KEYBOARD")),
                            gesture_mode=str(item.get("gesture_mode", "POINT")),
                            timestamp=str(item.get("timestamp", "")),
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            parsed.sort(key=lambda e: (-e.score, -e.max_combo))
            self._data[key] = parsed[: self.limit]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: [asdict(e) for e in v] for k, v in self._data.items()}
        self.path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def top_score(self, difficulty: Difficulty) -> int:
        entries = self._data.get(difficulty.value, [])
        return entries[0].score if entries else 0

    def entries_for(self, difficulty: Difficulty) -> list[LeaderboardEntry]:
        return list(self._data.get(difficulty.value, []))

    def record(
        self,
        difficulty: Difficulty,
        score: int,
        foods_eaten: int,
        max_combo: int,
        input_mode: str,
        gesture_mode: str,
    ) -> bool:
        """Insert a run if positive. Returns True if it set a new #1 record."""
        if score <= 0:
            return False
        prev_best = self.top_score(difficulty)
        entry = LeaderboardEntry(
            score=score,
            foods_eaten=foods_eaten,
            max_combo=max_combo,
            input_mode=input_mode,
            gesture_mode=gesture_mode,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        bucket = self._data.setdefault(difficulty.value, [])
        bucket.append(entry)
        bucket.sort(key=lambda e: (-e.score, -e.max_combo))
        del bucket[self.limit :]
        self.save()
        return score > prev_best


class TelemetryLogger:
    """Collects per-run performance telemetry and exports JSON + CSV reports."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.reset()

    def reset(self) -> None:
        self.game_fps_samples: list[float] = []
        self.cv_fps_samples: list[float] = []
        self.inference_ms_samples: list[float] = []
        self.capture_ms_samples: list[float] = []
        self.preprocess_ms_samples: list[float] = []
        self.filter_ms_samples: list[float] = []
        self.render_ms_samples: list[float] = []
        self.dropped_frames: int = 0

    def sample(
        self,
        game_fps: float,
        cv_fps: float,
        inference_ms: float,
        dropped_frames: int,
        *,
        capture_ms: float = 0.0,
        preprocess_ms: float = 0.0,
        filter_ms: float = 0.0,
        render_ms: float = 0.0,
    ) -> None:
        if game_fps > 0:
            self.game_fps_samples.append(game_fps)
        if cv_fps > 0:
            self.cv_fps_samples.append(cv_fps)
        if inference_ms > 0:
            self.inference_ms_samples.append(inference_ms)
        if capture_ms > 0:
            self.capture_ms_samples.append(capture_ms)
        if preprocess_ms > 0:
            self.preprocess_ms_samples.append(preprocess_ms)
        if filter_ms > 0:
            self.filter_ms_samples.append(filter_ms)
        if render_ms > 0:
            self.render_ms_samples.append(render_ms)
        self.dropped_frames = max(self.dropped_frames, dropped_frames)

    def summarize(
        self,
        *,
        score: int,
        difficulty: str,
        input_mode: str,
        gesture_mode: str,
        duration_sec: float,
        turns_accepted: int,
        noise_rejected: int,
    ) -> dict[str, object]:
        total_events = turns_accepted + noise_rejected
        filter_rate = (noise_rejected / total_events) if total_events > 0 else 0.0
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "difficulty": difficulty,
            "input_mode": input_mode,
            "gesture_mode": gesture_mode,
            "score": score,
            "duration_sec": round(duration_sec, 2),
            "game_fps_avg": round(sum(self.game_fps_samples) / len(self.game_fps_samples), 2)
            if self.game_fps_samples
            else 0.0,
            "cv_fps_avg": round(sum(self.cv_fps_samples) / len(self.cv_fps_samples), 2)
            if self.cv_fps_samples
            else 0.0,
            "inference_p50_ms": round(percentile(self.inference_ms_samples, 50), 2),
            "inference_p95_ms": round(percentile(self.inference_ms_samples, 95), 2),
            "inference_p99_ms": round(percentile(self.inference_ms_samples, 99), 2),
            "capture_p50_ms": round(percentile(self.capture_ms_samples, 50), 2),
            "preprocess_p50_ms": round(percentile(self.preprocess_ms_samples, 50), 2),
            "filter_p50_ms": round(percentile(self.filter_ms_samples, 50), 3),
            "render_p50_ms": round(percentile(self.render_ms_samples, 50), 2),
            "dropped_frames": self.dropped_frames,
            "turns_accepted": turns_accepted,
            "noise_rejected": noise_rejected,
            "jitter_rejection_rate": round(filter_rate, 3),
        }

    def export_session(self, summary: dict[str, object]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        json_path = self.output_dir / f"session_{stamp}.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        csv_path = self.output_dir / "sessions_summary.csv"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(summary)
        return json_path


class ReplayRecorder:
    """Records compact gameplay frames and supports JSON roundtrip + GIF rendering."""

    def __init__(self, grid_width: int, grid_height: int, max_frames: int = 3600) -> None:
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.max_frames = max_frames
        self.frames: list[ReplayFrame] = []

    def clear(self) -> None:
        self.frames.clear()

    def record(self, frame: ReplayFrame) -> None:
        if len(self.frames) < self.max_frames:
            self.frames.append(frame)

    def save_json(self, path: Path, metadata: dict[str, object] | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "metadata": metadata or {},
            "frames": [frame.to_dict() for frame in self.frames],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: Path) -> ReplayRecorder:
        data = json.loads(path.read_text(encoding="utf-8"))
        rec = cls(int(data["grid_width"]), int(data["grid_height"]))
        rec.frames = [ReplayFrame.from_dict(item) for item in data.get("frames", [])]
        return rec

    def export_gif(
        self,
        output_path: Path,
        cell_px: int = 16,
        fps: int = 10,
        stride: int = 1,
    ) -> Path:
        """Render recorded frames directly to an animated GIF for README/portfolio demos."""
        from PIL import Image, ImageDraw

        if not self.frames:
            raise ValueError("Cannot export GIF: no replay frames recorded.")

        w = self.grid_width * cell_px
        h = self.grid_height * cell_px
        images: list[Image.Image] = []

        selected = self.frames[:: max(1, stride)]
        for frame in selected:
            img = Image.new("RGB", (w, h), (13, 17, 23))
            draw = ImageDraw.Draw(img)

            # Subtle grid lines
            for gx in range(0, w, cell_px):
                draw.line([(gx, 0), (gx, h)], fill=(23, 30, 42))
            for gy in range(0, h, cell_px):
                draw.line([(0, gy), (w, gy)], fill=(23, 30, 42))

            for ox, oy in frame.obstacles:
                draw.rectangle(
                    [ox * cell_px + 1, oy * cell_px + 1, (ox + 1) * cell_px - 2, (oy + 1) * cell_px - 2],
                    fill=(71, 85, 105),
                )

            if frame.food is not None:
                fx, fy = frame.food
                draw.ellipse(
                    [fx * cell_px + 2, fy * cell_px + 2, (fx + 1) * cell_px - 3, (fy + 1) * cell_px - 3],
                    fill=(244, 63, 94),
                )

            if frame.bonus_food is not None:
                bx, by = frame.bonus_food
                draw.ellipse(
                    [bx * cell_px + 1, by * cell_px + 1, (bx + 1) * cell_px - 2, (by + 1) * cell_px - 2],
                    fill=(250, 204, 21),
                )

            for idx, (sx, sy) in enumerate(frame.snake):
                color = (52, 211, 153) if idx == 0 else (16, 185, 129)
                draw.rounded_rectangle(
                    [sx * cell_px + 1, sy * cell_px + 1, (sx + 1) * cell_px - 2, (sy + 1) * cell_px - 2],
                    radius=max(2, cell_px // 4),
                    fill=color,
                )

            draw.text((6, 4), f"SCORE {frame.score}  x{max(1, frame.combo)}", fill=(226, 232, 240))
            images.append(img)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = max(20, int(1000 / max(1, fps)))
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return output_path
