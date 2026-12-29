# Security & Privacy Policy

## Local-Only Camera Processing
- **No video or image data is ever saved to disk or transmitted over the network.**
- Webcam frames exist strictly in volatile RAM for the duration of frame processing and PiP rendering.
- Optional dataset recording (`--capture-label`) persists **only anonymized 21-keypoint normalized coordinates** (JSONL), never RGB frames.
- Telemetry logs (`data/sessions/`) contain aggregate numeric timings (FPS, latency percentiles, score, turn counts) only.

## Reporting Issues
If you discover a security concern or dependency vulnerability, please open a private security advisory or issue in this repository without sharing sensitive personal data.
