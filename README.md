# Gesture-Controlled Snake Game v2.0

**Live Demo:** [gesture-controlled-snake-game-65fe.onrender.com](https://gesture-controlled-snake-game-65fe.onrender.com) · **Windows Release:** [v2.0.0 Standalone .exe + Model](https://github.com/solmon2004/Gesture-Controlled-Snake-Game/releases/tag/v2.0.0) · **Evaluation Report:** [Online Dashboard](https://gesture-controlled-snake-game-65fe.onrender.com/report) · **Deploy:** [render.yaml](render.yaml) (webcam stays 100% in-browser; only 21 landmarks stream to Python).

A production-structured, real-time **computer-vision Snake game** built with **Python**, **MediaPipe Tasks (`HandLandmarker`)**, **OpenCV**, and **Pygame CE**—featuring **One-Euro adaptive smoothing**, **dual scale-invariant gesture modes**, **per-user calibration**, **watchdog resilience & adaptive latency SLO control**, **safe A\* autopilot**, **empirical evaluation & filter ablation**, and **automated CI quality gates**.

<p align="center">
  <img src="docs/assets/demo.gif" alt="Gameplay Demo (Safe A* Autopilot)" width="360" />
</p>

> **100% Local & Private:** Webcam frames exist only in RAM and are never saved or uploaded. See [SECURITY.md](SECURITY.md).

---

## Highlights & Measured Engineering Results

| Area | Metric | Measured Result |
| :--- | :--- | ---: |
| **Gesture Evaluation** (1,152 noisy frames) | Overall Accuracy / Macro-F1 | **95.66% / 0.973** |
| **Filter Ablation** (60 Hz step, `σ=0.04`) | One-Euro vs. Raw Jitter MAE | **68.3% lower** (`0.03202 → 0.01016`) |
| **Filter Ablation** | One-Euro vs. EMA Step Lag | **2.4× faster** (`50.0 ms` vs. `122.2 ms`) |
| **Classifier Overhead** (5,000 frames) | Latency p50 / p95 / p99 | **6.6 µs / 7.6 µs / 12.7 µs** |
| **Engine Throughput** (10,000 ticks) | Simulation + BFS resets | **5,523 ticks/sec** |
| **Safe A\* Autopilot** (30 games, 16×12 Normal) | Avg Score (vs. Greedy A\* / Random) | **970.6** (vs. `900.7` / `14.2`) |

- Full evaluation & charts: [docs/EVALUATION.md](docs/EVALUATION.md)
- Self-contained offline HTML dashboard: [docs/report.html](docs/report.html)
- Architecture Decision Records: [ADR 001](docs/adr/001-mediapipe-tasks-over-legacy-solutions.md) · [ADR 002](docs/adr/002-one-euro-filter-and-ablation.md) · [ADR 003](docs/adr/003-decoupled-cv-thread-and-backpressure.md)
- Technical walkthrough & Q&A: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

---

## Evaluation & Ablation Visuals

| Gesture Confusion Matrix | Smoothing Filter Ablation |
| :---: | :---: |
| ![Confusion Matrix](docs/assets/confusion_matrix.png) | ![Filter Ablation](docs/assets/filter_ablation.png) |

![Autopilot Algorithm Comparison](docs/assets/autopilot_comparison.png)

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam (OpenCV)"] --> Wd["Watchdog & Adaptive SLO\n(resilience.py)"]
    Wd --> Thread["Background Thread\nHandTracker (LIVE_STREAM)"]
    Thread --> MP["MediaPipe HandLandmarker\n(21 3D Landmarks)"]
    MP --> Filter["2D One-Euro Filter\n(filters.py)"]
    Filter --> Clf["GestureClassifier\nPOINT / SWIPE / Poses"]
    Clf -->|thread-safe snapshot| Loop["Fixed-Timestep 60 FPS Loop\n(main.py)"]
    Keys["Keyboard Fallback\n(WASD / Arrows)"] --> Loop
    AI["Safe A* Autopilot\n(autopilot.py)"] --> Loop
    Loop --> Engine["Pure SnakeEngine\n(BFS Obstacles, Buffer)"]
    Engine --> Render["Pygame Renderer\n(Interpolation, PiP, HUD)"]
    Engine --> Store["Telemetry / Leaderboard\nJSON · CSV · Replay GIF"]
```

### Core Modules
| Module | Responsibility | Dependencies |
| :--- | :--- | :--- |
| `models.py` | Domain enums, `StageTimings`, `TrackerSnapshot` | Stdlib only |
| `config.py` | Presets, thresholds, calibration profile I/O | Stdlib only |
| `filters.py` | Scalar & 2D One-Euro adaptive low-pass filter | Stdlib only |
| `game.py` | Pure Snake engine, BFS-verified obstacles, replays | Stdlib only |
| `gestures.py` | Dual `POINT`/`SWIPE` modes, palm-center pose check, calibration | Stdlib only |
| `autopilot.py` | Safe A\* pathfinding with tail-reachability check | Stdlib only |
| `resilience.py` | Hysteresis-gated `AdaptiveQualityController` | Stdlib only |
| `dataset.py` | Anonymized JSONL landmark recorder/loader (no video) | Stdlib only |
| `logging_setup.py` | Structured console/JSONL rotating file logging | Stdlib only |
| `storage.py` | Top-5 leaderboard, telemetry JSON/CSV, GIF exporter | Stdlib (+ Pillow) |
| `audio.py` | In-memory procedural PCM synth SFX | Stdlib + Pygame |
| `tracker.py` | Threaded OpenCV + MediaPipe `LIVE_STREAM` + watchdog | OpenCV, MediaPipe |
| `renderer.py` | Neon-dark UI, interpolation, particles, PiP, compass | Pygame CE |
| `main.py` | Injectable `run_app()` loop & CLI entry point | All above |

---

## Quick Start

Tested on **Python 3.13.1** (Windows) with `mediapipe 1.5.0`, `opencv-python 5.1.0`, and `pygame-ce 2.5.9` (supports Python 3.11+).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Download official MediaPipe HandLandmarker model (~7.8 MB):
gesture-snake --download-model

# Launch with webcam gesture steering:
gesture-snake
```

### Useful CLI Flags
```powershell
gesture-snake --no-camera                         # Keyboard / Autopilot mode
gesture-snake --mode swipe                        # Start in swipe velocity mode
gesture-snake --difficulty endless                # Wrap-around endless mode
gesture-snake --autopilot                         # Start with Safe A* autopilot
gesture-snake --record                            # Record replay frames
gesture-snake --capture-label UP                  # Save anonymized landmarks (JSONL)
gesture-snake --target-p95-ms 40 --log-json       # Custom latency SLO + JSON logs
```

### Controls
| Action | Gesture | Keyboard |
| :--- | :--- | :--- |
| **Steer** | Index finger vector (`POINT`) or flick (`SWIPE`) | `WASD` / Arrows |
| **Start / Restart** | Hold **Open Palm** | `Enter` |
| **Pause / Resume** | Hold **Closed Fist** | `Space` |
| **Difficulty** | — | `1` Easy · `2` Normal · `3` Hard · `4` Endless |
| **Switch Point / Swipe** | — | `G` |
| **Toggle Safe A\* Autopilot** | — | `P` |
| **Calibrate Neutral Pose** | Hold neutral hand (2.5 s) | `K` |
| **Toggle Webcam PiP / Telemetry / SFX** | — | `C` / `T` / `M` |
| **Record Replay / Export GIF** | — | `R` / `E` (on Game Over) |
| **Menu / Quit** | — | `Esc` / `Q` |

---

## Reproducible Benchmarks, Quality Gates & Packaging

```powershell
# Quality gates (same as GitHub Actions CI)
ruff check src tests scripts packaging
mypy
pytest -v --cov=gesture_snake --cov-fail-under=85

# Regenerate evaluation charts, autopilot comparison, demo GIF, and HTML report
python scripts/benchmark.py --out data/benchmark_latest.json
python scripts/evaluate_gestures.py
python scripts/benchmark_autopilot.py --games 30 --max-ticks 250
python scripts/generate_report.py

# Build standalone Windows distribution (PyInstaller)
python packaging/build_exe.py

# Launch lightweight browser webcam + Safe A* web demo
pip install -r requirements-web.txt
uvicorn gesture_snake.web_server:app --host 0.0.0.0 --port 8000
```

---

## License
[MIT](LICENSE)
