# ADR 001: MediaPipe Tasks `HandLandmarker` Over Legacy `mp.solutions`

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
Older Python vision tutorials rely on `mp.solutions.hands`. Starting with MediaPipe `0.10.30+` (and `1.5.0`), the legacy `mp.solutions` namespace was removed in favor of the MediaPipe Tasks API.

## Decision
Use `mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.LIVE_STREAM` with pure-OpenCV skeleton rendering (`HAND_CONNECTIONS` defined in-repo).

## Consequences
- **Positive:** Compatible with modern MediaPipe (`1.5.0`) on Python `3.13`; non-blocking asynchronous inference callback; zero dependency on deprecated drawing utilities.
- **Negative:** Requires distributing or downloading the ~7.8 MB `hand_landmarker.task` bundle on first run. Mitigated via `--download-model` and automatic startup download with offline fallback.
