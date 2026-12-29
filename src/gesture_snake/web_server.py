"""Lightweight FastAPI + WebSocket server exposing the pure-Python Gesture Snake core.

Webcam frames stay strictly inside the user's browser: the browser runs MediaPipe
HandLandmarker locally via WebAssembly/WebGL and streams only the 21 normalized
3D landmarks to this backend, which runs the real One-Euro filter, GestureClassifier,
SnakeEngine, and Safe A* autopilot.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .autopilot import a_star_path, choose_next_direction
from .config import GestureConfig
from .game import SnakeEngine
from .gestures import CalibrationCollector, GestureClassifier
from .models import Difficulty, Direction, GestureAction, GestureMode, Landmark3D


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


class GameSession:
    """Isolated per-connection game + gesture classifier state."""

    def __init__(self) -> None:
        self.engine = SnakeEngine(difficulty=Difficulty.NORMAL)
        self.classifier = GestureClassifier(GestureConfig())
        self.mode: GestureMode = GestureMode.POINT
        self.paused: bool = False
        self.started: bool = False
        self.autopilot: bool = False
        self.show_path: bool = True
        self.calibrating: bool = False
        self._calibrator = CalibrationCollector(duration_sec=2.5)
        self.calibration_progress: float = 0.0
        self.last_gesture: dict[str, Any] = {
            "hand_detected": False,
            "pose_label": "NONE",
            "direction": None,
            "vector": [0.0, 0.0],
            "magnitude": 0.0,
            "noise_rejected": False,
            "turns_accepted": 0,
            "noise_rejected_total": 0,
        }
        self._accumulator: float = 0.0
        self._last_tick_time: float = time.monotonic()

    def apply_action(self, name: str, value: Any = None) -> None:
        if name == "start":
            if not self.engine.alive:
                self.engine.reset(difficulty=self.engine.difficulty)
            self.started = True
            self.paused = False
        elif name == "restart":
            self.engine.reset(difficulty=self.engine.difficulty)
            self.classifier.reset_state()
            self.started = True
            self.paused = False
        elif name == "pause":
            if self.started and self.engine.alive:
                self.paused = not self.paused
        elif name == "toggle_autopilot":
            self.autopilot = not self.autopilot
            if self.autopilot and not self.started:
                self.started = True
                self.paused = False
        elif name == "toggle_path":
            self.show_path = not self.show_path
        elif name == "calibrate":
            self.calibrating = True
            self._calibrator.reset()
            self.calibration_progress = 0.0
        elif name == "toggle_mode":
            self.mode = GestureMode.SWIPE if self.mode == GestureMode.POINT else GestureMode.POINT
            self.classifier.reset_state()
        elif name == "set_difficulty" and isinstance(value, str):
            try:
                diff = Difficulty(value.upper())
            except ValueError:
                return
            self.engine.reset(difficulty=diff)
            self.classifier.reset_state()
            self.paused = False

    def apply_key(self, direction_name: str) -> None:
        try:
            direction = Direction[direction_name.upper()]
        except KeyError:
            return
        if not self.started:
            self.started = True
            self.paused = False
        self.autopilot = False
        self.engine.queue_direction(direction)

    def apply_landmarks(self, points: list[list[float]], ts: float | None = None) -> None:
        if len(points) < 21:
            out = self.classifier.process(None, ts or time.monotonic(), mode=self.mode)
        else:
            landmarks = [
                Landmark3D(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
                for p in points[:21]
            ]
            now_ts = ts or time.monotonic()
            if self.calibrating:
                done = self._calibrator.add_landmarks(landmarks, now_ts)
                self.calibration_progress = self._calibrator.progress(now_ts)
                if done:
                    profile = self._calibrator.finalize()
                    self.classifier.config.point_deadzone = profile.point_deadzone
                    self.classifier.config.neutral_offset_x = profile.neutral_offset_x
                    self.classifier.config.neutral_offset_y = profile.neutral_offset_y
                    self.calibrating = False
                    self.calibration_progress = 1.0
            out = self.classifier.process(landmarks, now_ts, mode=self.mode)
            if out.action == GestureAction.START_OR_RESTART:
                self.apply_action("restart" if not self.engine.alive else "start")
            elif out.action == GestureAction.PAUSE_TOGGLE:
                self.apply_action("pause")
            if out.direction is not None and self.started and not self.paused and not self.autopilot:
                self.engine.queue_direction(out.direction)

        self.last_gesture = {
            "hand_detected": out.hand_detected,
            "pose_label": out.pose_label,
            "direction": out.direction.name if out.direction is not None else None,
            "vector": [round(out.vector[0], 3), round(out.vector[1], 3)],
            "magnitude": round(out.magnitude, 3),
            "noise_rejected": out.noise_rejected,
            "turns_accepted": self.classifier.turns_accepted,
            "noise_rejected_total": self.classifier.noise_rejected,
        }

    def advance(self, now: float | None = None) -> None:
        current = now if now is not None else time.monotonic()
        dt = min(0.1, max(0.0, current - self._last_tick_time))
        self._last_tick_time = current

        if not self.started or self.paused or not self.engine.alive:
            return

        self.engine.advance_timers(dt)
        interval = 1.0 / max(1.0, self.engine.current_tps)
        self._accumulator += dt
        steps_run = 0
        while self._accumulator >= interval and steps_run < 3 and self.engine.alive:
            self._accumulator -= interval
            if self.autopilot:
                chosen = choose_next_direction(self.engine)
                if chosen is not None:
                    self.engine.queue_direction(chosen)
            self.engine.step()
            steps_run += 1

    def _planned_path_cells(self) -> list[list[int]]:
        if not self.show_path or not self.engine.alive or not self.engine.snake:
            return []
        target = self.engine.bonus_food or self.engine.food
        if target is None:
            return []
        blocked = self.engine.obstacles | set(self.engine.snake[:-1])
        dirs = a_star_path(
            self.engine.snake[0],
            target,
            blocked,
            self.engine.config.grid_width,
            self.engine.config.grid_height,
            self.engine.spec.wrap_walls,
        )
        if not dirs:
            return []
        cx, cy = self.engine.snake[0]
        w, h = self.engine.config.grid_width, self.engine.config.grid_height
        cells: list[list[int]] = []
        for d in dirs:
            cx, cy = (cx + d.dx, cy + d.dy)
            if self.engine.spec.wrap_walls:
                cx %= w
                cy %= h
            cells.append([cx, cy])
        return cells

    def snapshot(self) -> dict[str, Any]:
        return {
            "started": self.started,
            "paused": self.paused,
            "alive": self.engine.alive,
            "victory": self.engine.victory,
            "death_reason": self.engine.death_reason,
            "score": self.engine.score,
            "foods_eaten": self.engine.foods_eaten,
            "bonus_eaten": self.engine.bonus_eaten,
            "combo": self.engine.combo,
            "max_combo": self.engine.max_combo,
            "combo_ratio": round(self.engine.combo_ratio, 3),
            "ticks": self.engine.ticks,
            "tps": round(self.engine.current_tps, 2),
            "direction": self.engine.direction.name,
            "difficulty": self.engine.difficulty.value,
            "mode": self.mode.value,
            "autopilot": self.autopilot,
            "show_path": self.show_path,
            "calibrating": self.calibrating,
            "calibration_progress": round(self.calibration_progress, 2),
            "planned_path": self._planned_path_cells(),
            "grid_width": self.engine.config.grid_width,
            "grid_height": self.engine.config.grid_height,
            "wrap_walls": self.engine.spec.wrap_walls,
            "snake": [list(p) for p in self.engine.snake],
            "prev_snake": [list(p) for p in self.engine.prev_snake],
            "food": list(self.engine.food) if self.engine.food is not None else None,
            "bonus_food": list(self.engine.bonus_food) if self.engine.bonus_food is not None else None,
            "bonus_ratio": round(self.engine.bonus_ratio, 3),
            "obstacles": [list(p) for p in self.engine.obstacles],
            "gesture": self.last_gesture,
        }


def create_app(root: Path | None = None) -> FastAPI:
    project_root = root or _find_root()
    web_dir = project_root / "web"
    docs_dir = project_root / "docs"
    assets_dir = docs_dir / "assets"
    data_dir = project_root / "data"

    app = FastAPI(
        title="Gesture-Controlled Snake v2.0",
        version="2.0.0",
        description="Browser webcam + Safe A* Autopilot + One-Euro smoothing powered by the pure-Python gesture_snake core.",
    )

    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.0.0",
            "modes": [m.value for m in GestureMode],
            "difficulties": [d.value for d in Difficulty],
            "privacy": "landmarks_only_webcam_stays_in_browser",
        }

    @app.get("/api/metrics")
    def metrics() -> JSONResponse:
        def _read_json(path: Path) -> Any:
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))

        return JSONResponse(
            {
                "evaluation": _read_json(docs_dir / "evaluation_results.json"),
                "autopilot": _read_json(docs_dir / "autopilot_results.json"),
                "benchmark": _read_json(data_dir / "benchmark_latest.json"),
            }
        )

    @app.get("/report")
    def report() -> FileResponse:
        report_file = docs_dir / "report.html"
        if not report_file.is_file():
            raise HTTPException(status_code=404, detail="Evaluation report not found.")
        return FileResponse(report_file, media_type="text/html")

    @app.get("/")
    def index() -> FileResponse:
        index_file = web_dir / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Web UI not found.")
        return FileResponse(index_file, media_type="text/html")

    @app.websocket("/ws/game")
    async def ws_game(websocket: WebSocket) -> None:
        await websocket.accept()
        session = GameSession()
        await websocket.send_json(session.snapshot())

        stop_event = asyncio.Event()

        async def _pump() -> None:
            while not stop_event.is_set():
                session.advance()
                await websocket.send_json(session.snapshot())
                await asyncio.sleep(0.05)

        pump_task = asyncio.create_task(_pump())
        try:
            while True:
                msg = await websocket.receive_json()
                mtype = msg.get("type")
                if mtype == "key":
                    session.apply_key(str(msg.get("direction", "")))
                elif mtype == "action":
                    session.apply_action(str(msg.get("name", "")), msg.get("value"))
                elif mtype == "landmarks":
                    pts = msg.get("points") or []
                    if isinstance(pts, list):
                        ts_raw = msg.get("ts")
                        ts_val = float(ts_raw) if isinstance(ts_raw, (int, float)) else None
                        session.apply_landmarks(pts, ts=ts_val)
        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            pump_task.cancel()

    return app


app = create_app()
