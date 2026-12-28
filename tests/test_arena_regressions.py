"""Arena API tests without model weights, network, or a camera."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from arena import server
from arena.engine import MODEL_CATALOG, ArenaSession


@pytest.fixture
def client(monkeypatch):
    def predict(history):
        ids = {m["id"] for m in MODEL_CATALOG} | set(ArenaSession.META_EXPERTS_BASE)
        return {k: np.array([0.7, 0.2, 0.1]) for k in ids}, None, -1

    hub = SimpleNamespace(predict_pretrained=predict, meta={"training_cohort": {}, "paper_benchmarks": {}})
    monkeypatch.setattr(server, "_hub", hub)
    monkeypatch.setattr(server, "_sessions", {})
    return server.app.test_client()


def test_peek_is_sticky_and_only_blind_rounds_are_ranked(client):
    state = client.post("/api/session/new", json={"target_rounds": 4}).get_json()["state"]
    url = "/api/session/" + state["session_id"]
    assert "peek_bot_move" not in state["next_round"]
    assert client.post(url + "/peek", json={"enabled": True, "round": 2}).status_code == 409

    def post(route, **data):
        response = client.post(url + "/" + route, json=data)
        assert response.status_code == 200
        return response.get_json()["state"]

    first = post("peek", enabled=True, round=1)
    assert first["next_round"]["peek_probs"] and first["next_round"]["revealed"]
    hidden = post("peek", enabled=False, round=1)
    assert hidden["next_round"]["revealed"] and "peek_probs" not in hidden["next_round"]
    post("config", policy="pure_counter")
    one = post("play", human_move=1, teaching_peek=False)
    assert one["blind_score"]["rounds"] == 0 and one["peek_rounds"] == 1
    assert one["trajectory"][-1]["rolling10_meta_acc"] is None
    assert all(m["n"] == 0 for m in one["leaderboard"])
    two = post("play", human_move=0)
    assert all(m["n"] == 1 for m in two["leaderboard"])
    post("peek", enabled=True, round=3)
    three = post("play", human_move=2)
    assert three["leaderboard"] == two["leaderboard"]
    assert three["next_round"]["revealed"]
    final = post("play", human_move=0)
    assert final["phase"] == "finished" and final["score"]["rounds"] == 4
    assert final["blind_score"]["rounds"] == 1 and final["peek_rounds"] == 3
    assert final["leaderboard"] == two["leaderboard"]
    assert final["trajectory"][-1]["rolling10_meta_acc"] == two["trajectory"][-1]["rolling10_meta_acc"]
    assert "peek_bot_move" not in final["next_round"]
    assert client.post(url + "/peek", json={"enabled": True, "round": 5}).status_code == 409


def test_browser_assets_without_optional_python_packages(client, tmp_path, monkeypatch):
    model = tmp_path / "hand_landmarker.task"
    model.touch()
    vendor = tmp_path / "vendor/mediapipe"
    (vendor / "wasm").mkdir(parents=True)
    for path in ("vision_bundle.mjs", "wasm/vision_wasm_internal.wasm", "wasm/vision_wasm_internal.js"):
        (vendor / path).touch()
    monkeypatch.setattr(server, "HAND_MODEL_PATH", model)
    monkeypatch.setattr(server, "STATIC_DIR", tmp_path)
    monkeypatch.setattr(server, "find_spec", lambda _: None)
    monkeypatch.setattr(server, "_vision", None)
    monkeypatch.setattr(server._hub, "meta", {
        "training_cohort": {"total_players": 289, "total_valid_moves": 86552},
        "paper_benchmarks": {}, "val_metrics": {"ensemble_z3_cal": {"val_dyads_acc": 0.5}},
    })
    started = []
    monkeypatch.setattr(sys, "argv", ["server.py"])
    monkeypatch.setattr(server.app, "run", lambda **kwargs: started.append(kwargs))
    from werkzeug.serving import WSGIRequestHandler
    monkeypatch.setattr(WSGIRequestHandler, "protocol_version", "HTTP/1.0")
    server.main()
    assert started and server._vision is None
    status = client.get("/api/vision/status").get_json()
    assert status["browser_runtime_ready"] and not status["server_fallback_ready"]
    assert client.post("/api/vision/detect", data=b"x", content_type="image/jpeg").status_code == 503
    assert client.post("/api/session/new", json={}).get_json()["ok"]
