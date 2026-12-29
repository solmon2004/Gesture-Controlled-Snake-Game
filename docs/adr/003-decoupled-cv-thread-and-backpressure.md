# ADR 003: Decoupled CV Thread, Watchdog, and Adaptive SLO Control

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
Webcam capture (`cv2.VideoCapture.read`) and landmark inference are variable-latency I/O and compute workloads. Running them inline inside the 60 FPS Pygame loop stalls rendering and causes choppy input feel.

## Decision
Run capture, preprocessing, and `LIVE_STREAM` inference in a dedicated daemon thread (`HandTracker`) publishing immutable `TrackerSnapshot` values under a short critical section. Pair it with:
1. A stall watchdog (`1.5 s`) that releases and reconnects the webcam with exponential backoff (`0.5 s` → `5.0 s`).
2. An `AdaptiveQualityController` with hysteresis stepping capture resolution/inference stride down when rolling `p95` exceeds `45 ms` and recovering calmly below `25 ms`.

## Consequences
- **Positive:** Game loop stays responsive even if camera frames stall or unplug; graceful degradation to keyboard or autopilot mode; transparent per-stage latency telemetry (`capture_ms`, `preprocess_ms`, `inference_ms`, `filter_classify_ms`, `render_ms`).
- **Negative:** Adds thread synchronization complexity and slight snapshot staleness (≤1 camera frame). Acceptable for arcade responsiveness and protected via explicit locks and bounded timestamp tracking.
