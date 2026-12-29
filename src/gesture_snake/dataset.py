"""Privacy-safe anonymized landmark dataset recorder and loader (JSONL)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .models import Landmark3D


@dataclass(frozen=True, slots=True)
class LabeledFrame:
    """Single anonymized 21-landmark observation paired with its ground-truth label."""

    label: str
    timestamp: float
    landmarks: tuple[Landmark3D, ...]

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "label": self.label,
                "t": round(self.timestamp, 5),
                "landmarks": [[round(lm.x, 5), round(lm.y, 5), round(lm.z, 5)] for lm in self.landmarks],
            }
        )

    @classmethod
    def from_json_line(cls, line: str) -> LabeledFrame:
        data = json.loads(line)
        lms = tuple(
            Landmark3D(float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) > 2 else 0.0)
            for pt in data["landmarks"]
        )
        return cls(label=str(data["label"]), timestamp=float(data["t"]), landmarks=lms)


class DatasetRecorder:
    """Appends labeled 21-keypoint frames to JSONL without storing any camera images."""

    def __init__(self, output_path: Path, label: str) -> None:
        self.output_path = output_path
        self.label = label.upper()
        self.count = 0
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_path.open("a", encoding="utf-8")

    def record(self, landmarks: Sequence[Landmark3D], timestamp: float) -> None:
        frame = LabeledFrame(label=self.label, timestamp=timestamp, landmarks=tuple(landmarks))
        self._handle.write(frame.to_json_line() + "\n")
        self.count += 1

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> DatasetRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_dataset(path: Path) -> list[LabeledFrame]:
    """Load all labeled JSONL frames from a single file or directory of ``*.jsonl`` files."""
    files: list[Path]
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
    elif path.exists():
        files = [path]
    else:
        return []

    frames: list[LabeledFrame] = []
    for file in files:
        for raw_line in file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            frames.append(LabeledFrame.from_json_line(line))
    return frames
