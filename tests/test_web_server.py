"""Offline tests for the FastAPI + WebSocket browser demo backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from gesture_snake.web_server import GameSession, app


def test_web_health_metrics_and_pages() -> None:
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["privacy"] == "landmarks_only_webcam_stays_in_browser"

    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert "evaluation" in m.json()

    idx = client.get("/")
    assert idx.status_code == 200
    assert "Gesture-Controlled Snake" in idx.text

    rep = client.get("/report")
    assert rep.status_code == 200


def test_game_session_actions_and_autopilot() -> None:
    session = GameSession()
    session.apply_action("set_difficulty", "EASY")
    session.apply_action("toggle_autopilot")
    assert session.started and session.autopilot

    now = session._last_tick_time
    for _ in range(12):
        now += 0.08
        session.advance(now=now)
    snap = session.snapshot()
    assert snap["ticks"] > 0
    assert isinstance(snap["planned_path"], list)

    session.apply_action("toggle_mode")
    assert session.mode.value == "SWIPE"
    session.apply_action("toggle_path")
    assert session.snapshot()["planned_path"] == []

    # Invalid landmark payload gracefully yields hand_detected=False
    session.apply_landmarks([])
    assert not session.snapshot()["gesture"]["hand_detected"]


def test_websocket_game_roundtrip() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/game") as ws:
        init = ws.receive_json()
        assert init["difficulty"] == "NORMAL"
        ws.send_json({"type": "action", "name": "toggle_autopilot"})
        ws.send_json({"type": "key", "direction": "UP"})
        ws.send_json({"type": "landmarks", "points": [[0.5, 0.5, 0.0]] * 21, "ts": 1.0})
        nxt = ws.receive_json()
        assert "snake" in nxt
        assert "gesture" in nxt
