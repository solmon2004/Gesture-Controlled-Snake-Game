"""Threaded OpenCV + MediaPipe HandLandmarker tracker with resilience & stage telemetry.

Uses the modern MediaPipe Tasks API (``HandLandmarker`` in ``LIVE_STREAM`` mode)
and pure-OpenCV landmark drawing—zero reliance on deprecated ``mp.solutions``.
Includes:
- Stage-by-stage timing breakdown (capture, preprocess, inference, filter/classify)
- Watchdog with exponential-backoff camera reconnect on stalls/disconnects
- Adaptive quality controller holding a rolling p95 latency SLO
- Optional privacy-safe anonymized landmark dataset recording
"""

from __future__ import annotations

import logging
import math
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from .config import DEFAULT_MODEL_URL, CalibrationProfile, GestureConfig
from .dataset import DatasetRecorder
from .gestures import CalibrationCollector, GestureClassifier
from .models import GestureMode, GestureOutput, Landmark3D, StageTimings, TrackerSnapshot
from .resilience import AdaptiveQualityController
from .storage import percentile

logger = logging.getLogger("gesture_snake.tracker")

# Standard 21-keypoint MediaPipe hand skeleton topology
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_model_file(model_path: Path, url: str = DEFAULT_MODEL_URL) -> Path:
    """Download the official MediaPipe HandLandmarker task bundle if missing."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".download")
    logger.info("Downloading HandLandmarker model", extra={"fields": {"url": url, "path": str(model_path)}})
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(model_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return model_path


class HandTracker:
    """Background CV thread capturing webcam frames and publishing smoothed gestures."""

    def __init__(
        self,
        model_path: Path,
        gesture_config: GestureConfig,
        gesture_mode: GestureMode = GestureMode.POINT,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        preview_width: int = 280,
        preview_height: int = 210,
        auto_download_model: bool = True,
        target_p95_ms: float = 45.0,
        stall_timeout_sec: float = 1.5,
        dataset_recorder: DatasetRecorder | None = None,
    ) -> None:
        self.model_path = model_path
        self.gesture_config = gesture_config
        self._gesture_mode = gesture_mode
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.preview_width = preview_width
        self.preview_height = preview_height
        self.auto_download_model = auto_download_model
        self.stall_timeout_sec = stall_timeout_sec
        self._dataset_recorder = dataset_recorder

        self._classifier = GestureClassifier(gesture_config)
        self._quality = AdaptiveQualityController(target_p95_ms=target_p95_ms)
        self._collector: CalibrationCollector | None = None
        self._calibration_done: CalibrationProfile | None = None
        self._calibration_progress: float = 0.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._snapshot = TrackerSnapshot(status_message="Starting tracker...")
        self._preview_rgb: Any = None

        # Latency and FPS accounting
        self._pending_timestamps: dict[int, float] = {}
        self._last_ts_ms: int = 0
        self._inference_samples: deque[float] = deque(maxlen=240)
        self._frame_times: deque[float] = deque(maxlen=60)
        self._dropped_frames: int = 0
        self._reconnect_attempts: int = 0
        self._latest_landmarks: tuple[Landmark3D, ...] = ()
        self._latest_gesture = GestureOutput()
        self._latest_filter_ms: float = 0.0
        self._latest_queue_ms: float = 0.0
        self._frame_counter: int = 0

    @property
    def gesture_mode(self) -> GestureMode:
        with self._lock:
            return self._gesture_mode

    def set_gesture_mode(self, mode: GestureMode) -> None:
        with self._lock:
            if mode != self._gesture_mode:
                self._gesture_mode = mode
                self._classifier.reset_state()
                logger.info("Switched gesture mode", extra={"fields": {"mode": mode.value}})

    def get_metrics_counts(self) -> tuple[int, int]:
        with self._lock:
            return self._classifier.turns_accepted, self._classifier.noise_rejected

    def reset_metrics(self) -> None:
        with self._lock:
            self._classifier.reset_metrics()

    def start_calibration(self, duration_sec: float = 2.5) -> None:
        with self._lock:
            self._collector = CalibrationCollector(duration_sec=duration_sec)
            self._calibration_done = None
            self._calibration_progress = 0.0

    def cancel_calibration(self) -> None:
        with self._lock:
            self._collector = None
            self._calibration_progress = 0.0

    def poll_calibration(self) -> tuple[float, CalibrationProfile | None]:
        """Return (progress [0..1], completed_profile_or_None)."""
        with self._lock:
            profile = self._calibration_done
            progress = self._calibration_progress
            if profile is not None:
                self._calibration_done = None
                self._calibration_progress = 0.0
            return progress, profile

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="hand-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        with self._lock:
            if self._dataset_recorder is not None:
                self._dataset_recorder.close()
                self._dataset_recorder = None

    def get_latest(self) -> tuple[TrackerSnapshot, Any]:
        with self._lock:
            return self._snapshot, self._preview_rgb

    def _set_unavailable(self, message: str) -> None:
        with self._lock:
            self._snapshot = TrackerSnapshot(
                camera_available=False,
                reconnect_attempts=self._reconnect_attempts,
                quality_tier=self._quality.current.level_name,
                status_message=message,
                timestamp=time.monotonic(),
            )
            self._preview_rgb = None

    def _open_camera(self, cv2: Any, width: int, height: int) -> Any:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:
            logger.warning("CV dependencies unavailable", extra={"fields": {"error": str(exc)}})
            self._set_unavailable(f"CV deps unavailable ({type(exc).__name__}); keyboard mode.")
            return

        if not self.model_path.exists():
            if not self.auto_download_model:
                self._set_unavailable("Model missing; run with --download-model.")
                return
            self._set_unavailable("Downloading hand_landmarker.task...")
            try:
                ensure_model_file(self.model_path)
            except Exception as exc:
                logger.warning("Model download failed", extra={"fields": {"error": str(exc)}})
                self._set_unavailable(f"Model download failed ({type(exc).__name__}).")
                return

        cap = self._open_camera(cv2, self.frame_width, self.frame_height)
        if cap is None:
            logger.warning("No webcam detected on startup; keyboard fallback active")
            self._set_unavailable("No webcam detected; keyboard mode active.")
            return

        def on_result(result: Any, output_image: Any, timestamp_ms: int) -> None:
            recv_time = time.monotonic()
            with self._lock:
                sent_time = self._pending_timestamps.pop(timestamp_ms, None)
                if sent_time is not None:
                    self._inference_samples.append((recv_time - sent_time) * 1000.0)
                if len(self._pending_timestamps) > 30:
                    cutoff = recv_time - 3.0
                    self._pending_timestamps = {
                        k: v for k, v in self._pending_timestamps.items() if v >= cutoff
                    }

                t_clf_start = time.perf_counter_ns()
                if result.hand_landmarks:
                    raw_hand = result.hand_landmarks[0]
                    landmarks = tuple(
                        Landmark3D(x=float(lm.x), y=float(lm.y), z=float(lm.z)) for lm in raw_hand
                    )
                    self._latest_landmarks = landmarks

                    if self._dataset_recorder is not None:
                        self._dataset_recorder.record(landmarks, recv_time)

                    if self._collector is not None:
                        done = self._collector.add_landmarks(landmarks, recv_time)
                        self._calibration_progress = self._collector.progress(recv_time)
                        if done:
                            profile = self._collector.finalize()
                            profile.apply_to(self.gesture_config)
                            self._classifier.reset_state()
                            self._calibration_done = profile
                            self._collector = None

                    self._latest_gesture = self._classifier.process(
                        landmarks, recv_time, self._gesture_mode
                    )
                else:
                    self._latest_landmarks = ()
                    self._latest_gesture = self._classifier.process(
                        None, recv_time, self._gesture_mode
                    )
                self._latest_filter_ms = (time.perf_counter_ns() - t_clf_start) / 1_000_000.0

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.5,
            result_callback=on_result,
        )

        last_good_frame = time.monotonic()
        backoff_sec = 0.5
        last_slo_check = time.monotonic()

        try:
            with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
                while not self._stop_event.is_set():
                    t_cap_start = time.perf_counter_ns()
                    ok, frame_bgr = cap.read() if cap is not None else (False, None)
                    t_cap_end = time.perf_counter_ns()
                    now = time.monotonic()

                    if not ok or frame_bgr is None:
                        with self._lock:
                            self._dropped_frames += 1
                        if (now - last_good_frame) >= self.stall_timeout_sec:
                            with self._lock:
                                self._reconnect_attempts += 1
                                attempt = self._reconnect_attempts
                            logger.warning(
                                "Webcam stalled; attempting reconnect",
                                extra={"fields": {"attempt": attempt, "backoff_s": backoff_sec}},
                            )
                            self._set_unavailable(f"Camera stalled — reconnecting (#{attempt})")
                            if cap is not None:
                                cap.release()
                            if self._stop_event.wait(timeout=min(backoff_sec, 5.0)):
                                break
                            tier = self._quality.current
                            cap = self._open_camera(cv2, tier.width, tier.height)
                            if cap is not None:
                                last_good_frame = time.monotonic()
                                backoff_sec = 0.5
                                logger.info("Webcam reconnected")
                            else:
                                backoff_sec = min(backoff_sec * 2.0, 5.0)
                        else:
                            self._stop_event.wait(timeout=0.01)
                        continue

                    last_good_frame = now
                    backoff_sec = 0.5
                    self._frame_counter += 1

                    # Mirror horizontally for intuitive selfie-view steering
                    t_pre_start = time.perf_counter_ns()
                    frame_bgr = cv2.flip(frame_bgr, 1)
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    t_pre_end = time.perf_counter_ns()

                    tier = self._quality.current
                    if self._frame_counter % tier.inference_stride == 0:
                        ts_ms = max(self._last_ts_ms + 1, int(now * 1000))
                        self._last_ts_ms = ts_ms
                        with self._lock:
                            self._pending_timestamps[ts_ms] = now
                            self._latest_queue_ms = max(0.0, (len(self._pending_timestamps) - 1) * 2.0)

                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                        try:
                            landmarker.detect_async(mp_image, ts_ms)
                        except Exception:
                            with self._lock:
                                self._dropped_frames += 1
                                self._pending_timestamps.pop(ts_ms, None)

                    self._frame_times.append(now)
                    cv_fps = 0.0
                    if len(self._frame_times) >= 2:
                        span = self._frame_times[-1] - self._frame_times[0]
                        if span > 1e-4:
                            cv_fps = (len(self._frame_times) - 1) / span

                    with self._lock:
                        landmarks = self._latest_landmarks
                        gesture = self._latest_gesture
                        samples = list(self._inference_samples)
                        dropped = self._dropped_frames
                        mode = self._gesture_mode
                        last_inf = samples[-1] if samples else 0.0
                        filter_ms = self._latest_filter_ms
                        queue_ms = self._latest_queue_ms

                    p50 = percentile(samples, 50)
                    p95 = percentile(samples, 95)
                    p99 = percentile(samples, 99)

                    # Adaptive quality check once per second
                    if (now - last_slo_check) >= 1.0 and len(samples) >= 10:
                        last_slo_check = now
                        new_tier = self._quality.update(p95)
                        if new_tier is not None:
                            logger.info(
                                "Adaptive quality tier changed",
                                extra={
                                    "fields": {
                                        "tier": new_tier.level_name,
                                        "res": f"{new_tier.width}x{new_tier.height}",
                                        "stride": new_tier.inference_stride,
                                        "p95_ms": round(p95, 2),
                                    }
                                },
                            )
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, new_tier.width)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, new_tier.height)

                    preview = cv2.resize(frame_rgb, (self.preview_width, self.preview_height))
                    if landmarks:
                        self._draw_overlay(cv2, preview, landmarks, gesture, mode)

                    stages = StageTimings(
                        capture_ms=(t_cap_end - t_cap_start) / 1_000_000.0,
                        preprocess_ms=(t_pre_end - t_pre_start) / 1_000_000.0,
                        inference_ms=last_inf,
                        filter_classify_ms=filter_ms,
                        queue_wait_ms=queue_ms,
                    )
                    snap = TrackerSnapshot(
                        hand_detected=bool(landmarks),
                        landmarks=landmarks,
                        gesture=gesture,
                        cv_fps=cv_fps,
                        inference_ms=last_inf,
                        p50_ms=p50,
                        p95_ms=p95,
                        p99_ms=p99,
                        dropped_frames=dropped,
                        reconnect_attempts=self._reconnect_attempts,
                        quality_tier=self._quality.current.level_name,
                        stages=stages,
                        camera_available=True,
                        status_message="Hand tracked" if landmarks else "Show hand to steer",
                        timestamp=now,
                    )
                    with self._lock:
                        self._snapshot = snap
                        self._preview_rgb = preview
        except Exception as exc:
            logger.exception("Fatal tracker error")
            self._set_unavailable(f"Tracker error: {exc}")
        finally:
            if cap is not None:
                cap.release()

    @staticmethod
    def _draw_overlay(
        cv2: Any,
        rgb: Any,
        landmarks: tuple[Landmark3D, ...],
        gesture: GestureOutput,
        mode: GestureMode,
    ) -> None:
        h, w = rgb.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        for a, b in HAND_CONNECTIONS:
            cv2.line(rgb, pts[a], pts[b], (56, 189, 248), 2, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            color = (250, 204, 21) if idx == 8 else (16, 185, 129)
            radius = 5 if idx == 8 else 3
            cv2.circle(rgb, pt, radius, color, -1, cv2.LINE_AA)

        if mode == GestureMode.POINT:
            ox, oy = pts[5]
            tx = int(ox + gesture.vector[0] * 48)
            ty = int(oy + gesture.vector[1] * 48)
            arrow_color = (52, 211, 153) if gesture.direction is not None else (148, 163, 184)
            cv2.arrowedLine(rgb, (ox, oy), (tx, ty), arrow_color, 3, cv2.LINE_AA, tipLength=0.28)
        elif gesture.magnitude > 0.4:
            cx, cy = w // 2, h // 2
            angle = math.atan2(gesture.vector[1], gesture.vector[0])
            tx = int(cx + math.cos(angle) * 45)
            ty = int(cy + math.sin(angle) * 45)
            cv2.arrowedLine(rgb, (cx, cy), (tx, ty), (250, 204, 21), 3, cv2.LINE_AA, tipLength=0.3)
