# ADR 002: One-Euro Adaptive Filter Over Static Smoothing

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
Raw landmark vectors from a webcam contain high-frequency jitter that causes accidental turns near axis boundaries and deadzones. Static low-pass filters (`Moving Average`, `EMA`) suppress jitter only by introducing perceptible lag on fast directional flicks.

## Decision
Apply a 2D One-Euro adaptive low-pass filter (`fc = min_cutoff + beta * |dx/dt|`) on normalized pointing vectors and swipe fingertip positions, combined with dominant-axis hysteresis and 2-frame debounce.

## Consequences
- **Positive:** Low jitter when holding a steady heading and snappy cutoff scaling during rapid directional changes. Quantified via `scripts/evaluate_gestures.py` (`docs/EVALUATION.md`).
- **Negative:** Introduces three tunable parameters (`min_cutoff`, `beta`, `d_cutoff`). Mitigated by sensible defaults and one-key per-user adaptive deadzone calibration (`K`).
