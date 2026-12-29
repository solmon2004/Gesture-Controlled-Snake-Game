# Technical Interview Guide — Gesture-Controlled Snake v2.0

A concise reference for walking through architecture, tradeoffs, and measured metrics in technical interviews.

---

## 60-Second Architecture Walkthrough
1. **Input / CV Thread (`tracker.py`):** OpenCV captures webcam frames, mirrors horizontally, and feeds MediaPipe `HandLandmarker` (`RunningMode.LIVE_STREAM`). Native asynchronous inference keeps the 60 FPS game loop decoupled from variable camera/inference latency.
2. **Signal Conditioning (`filters.py`, `gestures.py`):** Normalized 21-keypoint vectors are scaled by palm length (`wrist → middle MCP`) for distance invariance, smoothed with a 2D **One-Euro adaptive filter**, and classified into `POINT` (virtual joystick with deadzone + axis hysteresis + 2-frame debounce), `SWIPE` (velocity impulse + cooldown), or discrete pose actions (`FIST` = pause, `OPEN_PALM` = start/restart).
3. **Resilience & Observability (`resilience.py`, `logging_setup.py`, `storage.py`):** Stall watchdog (`1.5 s`) reconnects with exponential backoff (`0.5 s → 5 s`); `AdaptiveQualityController` steps resolution/inference stride down if rolling `p95 > 45 ms`; structured JSONL logs and per-stage latency (`capture`, `preprocess`, `inference`, `filter/classify`, `render`) export to JSON/CSV.
4. **Pure Core & Algorithmic Mode (`game.py`, `autopilot.py`):** Zero-dependency `SnakeEngine` with BFS-validated procedural obstacles, 2-move input buffer, 180° reversal guard, and a **Safe A*** autopilot verifying tail reachability after eating.
5. **Verification & Distribution:** `ruff`, `mypy --strict` (10 core modules), `hypothesis` property-based tests, headless E2E lifecycle test with mock tracker, evaluation/ablation suite, offline HTML dashboard, and `PyInstaller` Windows build script.

---

## Top Interview Questions & Crisp Answers

### 1. *Why a One-Euro filter instead of a Moving Average or EMA?*
Static filters force a tradeoff between resting jitter and turning lag. One-Euro adapts its cutoff frequency dynamically (`fc = min_cutoff + β|dx/dt|`). On our 60 Hz step-signal ablation (`σ=0.04`):
- **Raw:** `0.03202` MAE, `40` false deadzone triggers
- **Moving Avg (`k=5`):** `0.01464` MAE, `66.7 ms` lag, `0` false triggers
- **EMA (`α=0.25`):** `0.01247` MAE, `122.2 ms` lag, `0` false triggers
- **One-Euro:** **`0.01016` MAE** (68.3% lower than raw), **`50.0 ms` lag** (2.4× faster than EMA), `0` false triggers

### 2. *Doesn't Python's GIL hurt multithreaded CV performance?*
Pure-Python bytecode contends on the GIL, but the heavy work—OpenCV resizing/colorspace conversion and MediaPipe's LiteRT/XNNPACK inference—executes in native C++ releasing the GIL. Our pure-Python `GestureClassifier` takes only **~6.6 µs median (p95: 7.6 µs)**, which is negligible relative to millisecond-scale inference. A thread also isolates blocking `VideoCapture.read()` calls from the 60 FPS Pygame loop.

### 3. *How did you handle edge cases and real-world failure modes?*
- **Pointing straight down:** Early wrist-distance finger checks misclassified downward pointing as a closed fist. Fixed by measuring from the **palm center** (`midpoint(wrist, middle_mcp)`), locked in with a regression test.
- **Unplugged/stalled camera:** Watchdog triggers exponential-backoff reconnect while degrading cleanly to keyboard or autopilot mode.
- **Slow hardware / latency spikes:** `AdaptiveQualityController` steps resolution from `640×480` → `320×240` → stride-2 inference when `p95 > 45 ms`, with hysteresis recovery below `25 ms`.
- **Trapped spawns:** Procedural obstacles undergo a BFS connectivity check ensuring 100% of empty cells remain reachable.

### 4. *Why report `p50`/`p95`/`p99` instead of average latency?*
Averages hide tail spikes that cause perceptible stutter or missed turns in interactive control loops. Tracking rolling `p95` drives the adaptive SLO controller directly.

### 5. *What about user privacy with a webcam app?*
Frames never leave RAM and are never written to disk or sent over the network. Optional dataset capture (`--capture-label`) stores only anonymized 21-point normalized landmark coordinates (JSONL).

### 6. *How does Safe A* differ from naive Greedy A*?*
Greedy A* takes the shortest path to food even if entering that cell traps the snake inside a dead-end. Safe A* simulates the virtual snake after eating and checks via BFS whether the tail remains reachable; if not, it chooses the legal move maximizing `(tail_reachable, reachable_area, distance_to_tail)`. Across 30 games (16×12 Normal w/ obstacles, 250-tick cap): **970.6 vs. 900.7 avg score** and **100% vs. 99.8% survival** (vs. **14.2** for random safe moves).
