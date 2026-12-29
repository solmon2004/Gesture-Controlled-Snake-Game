"""PyInstaller build helper for creating a standalone Windows distribution."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    entry = ROOT / "src" / "gesture_snake" / "main.py"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        "GestureSnake",
        "--onedir",
        "--windowed",
        "--paths",
        str(ROOT / "src"),
        "--collect-all",
        "mediapipe",
        "--hidden-import",
        "pygame",
        str(entry),
    ]
    model_path = ROOT / "models" / "hand_landmarker.task"
    if model_path.exists():
        cmd.extend(["--add-data", f"{model_path};models"])
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
