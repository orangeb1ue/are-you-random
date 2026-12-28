"""Flask REST API & Web Server for the Are-You-Really-Random RPS Arena."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import mimetypes
import sys
import threading
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, request, send_from_directory

from arena.engine import ArenaModelHub, ArenaSession, MODEL_CATALOG
from arena.vision import HAND_MODEL_PATH, ServerHandDetector

# Ensure .mjs and .wasm serve with exact MIME types on Windows!
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_ARENA_DIR = ROOT / "models" / "arena"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

_hub: ArenaModelHub | None = None
_vision: ServerHandDetector | None = None
_sessions: Dict[str, ArenaSession] = {}
_lock = threading.Lock()
_vision_lock = threading.Lock()


def get_hub() -> ArenaModelHub:
    global _hub
    if _hub is None:
        _hub = ArenaModelHub()
    return _hub


def get_vision() -> ServerHandDetector:
    global _vision
    if _vision is None:
        _vision = ServerHandDetector()
    return _vision


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/player-a.html")
def player_a_offline():
    return send_from_directory(STATIC_DIR, "player-a.html")


@app.route("/models/hand_landmarker.task")
def serve_hand_model():
    return send_from_directory(MODELS_ARENA_DIR, "hand_landmarker.task", mimetype="application/octet-stream")


def server_vision_available() -> bool:
    return HAND_MODEL_PATH.is_file() and all(find_spec(mod) is not None for mod in ("cv2", "mediapipe"))


@app.route("/api/vision/status", methods=["GET"])
def api_vision_status():
    vendor_mjs = STATIC_DIR / "vendor" / "mediapipe" / "vision_bundle.mjs"
    vendor_wasm = STATIC_DIR / "vendor" / "mediapipe" / "wasm" / "vision_wasm_internal.wasm"
    vis = get_vision()
    return jsonify(
        {
            "model_ready": HAND_MODEL_PATH.exists(),
            "browser_runtime_ready": HAND_MODEL_PATH.is_file() and vendor_mjs.is_file()
            and vendor_wasm.is_file() and vendor_wasm.with_suffix(".js").is_file(),
            "server_fallback_ready": server_vision_available(),
            "gpu": vis.using_gpu,
            "device": vis.device_name,
        }
    )


@app.route("/api/vision/detect", methods=["POST"])
def api_vision_detect():
    """Ultra-fast GPU LiteRT HandLandmarker endpoint (accepts raw binary JPEG or JSON base64)."""
    if not server_vision_available():
        return jsonify(ok=False, error="Install the vision extra and fetch assets, or use browser WASM."), 503
    try:
        ct = (request.content_type or "").lower()
        if "image/" in ct or "octet-stream" in ct:
            raw = request.get_data()
            if not raw:
                return jsonify({"ok": False, "error": "Empty binary frame"}), 400
            with _vision_lock:
                res = get_vision().detect_from_jpeg_bytes(raw)
            return jsonify(res)

        data = request.get_json(silent=True) or {}
        img = data.get("image")
        if not img:
            return jsonify({"ok": False, "error": "Missing image"}), 400
        with _vision_lock:
            res = get_vision().detect_from_data_url(str(img))
        return jsonify(res)
    except (ImportError, OSError, RuntimeError) as exc:
        return jsonify(ok=False, error=f"Server vision unavailable: {exc}"), 503
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/info", methods=["GET"])
def api_info():
    hub = get_hub()
    return jsonify(
        {
            "catalog": MODEL_CATALOG,
            "val_metrics": hub.meta.get("val_metrics", {}),
            "paper_benchmarks": hub.meta.get("paper_benchmarks", {}),
            "training_cohort": hub.meta.get("training_cohort", {}),
            "ensemble_weights": hub.meta.get("ensemble_weights", {}),
        }
    )


@app.route("/api/session/new", methods=["POST"])
def api_new_session():
    data = request.get_json(silent=True) or {}
    hub = get_hub()
    sess = ArenaSession(
        hub=hub,
        mode=str(data.get("mode", "direct")),
        active_model=str(data.get("active_model", "fixed_share_meta")),
        policy=str(data.get("policy", "bayes_optimal")),
        warmup_rounds=int(data.get("warmup_rounds", 20)),
        warmup_bot=str(data.get("warmup_bot", "uniform")),
        target_rounds=int(data.get("target_rounds", 0)),
        gauntlet_stage_len=int(data.get("gauntlet_stage_len", 10)),
    )
    with _lock:
        if len(_sessions) > 50:
            oldest = next(iter(_sessions))
            _sessions.pop(oldest, None)
        _sessions[sess.session_id] = sess
    return jsonify({"ok": True, "state": sess.get_state()})


@app.route("/api/session/<sid>/state", methods=["GET"])
def api_session_state(sid: str):
    sess = _sessions.get(sid)
    if not sess:
        return jsonify({"ok": False, "error": "Session not found"}), 404
    return jsonify({"ok": True, "state": sess.get_state()})


@app.route("/api/session/<sid>/peek", methods=["POST"])
def api_peek(sid: str):
    data = request.get_json(silent=True) or {}
    if not isinstance(data.get("enabled"), bool):
        return jsonify(ok=False, error="Expected a boolean enabled flag"), 400
    with _lock:
        sess = _sessions.get(sid)
        if not sess:
            return jsonify(ok=False, error="Session not found"), 404
        if data.get("round") != sess.pending["round"] or not sess.pending.get("commit_hash"):
            return jsonify(ok=False, error="Round no longer active", state=sess.get_state()), 409
        sess.set_peek(data["enabled"])
        return jsonify(ok=True, state=sess.get_state())


@app.route("/api/session/<sid>/play", methods=["POST"])
def api_play(sid: str):
    sess = _sessions.get(sid)
    if not sess:
        return jsonify({"ok": False, "error": "Session not found"}), 404
    data = request.get_json(silent=True) or {}
    human_move = int(data.get("human_move", -1))
    rt_ms = float(data.get("rt_ms", 700.0))
    viewtime_ms = float(data.get("viewtime_ms", 1200.0))
    teaching_peek = bool(data.get("teaching_peek", False))
    if human_move not in (0, 1, 2):
        return jsonify({"ok": False, "error": "Invalid move"}), 400
    with _lock:
        res = sess.play_round(
            human_move=human_move,
            rt_ms=rt_ms,
            viewtime_ms=viewtime_ms,
            teaching_peek=teaching_peek,
        )
    return jsonify(res)


@app.route("/api/session/preset_demo", methods=["POST"])
def api_preset_demo():
    """Run an explicitly labeled 12-round R-P-S mechanism demo against either L2 mimic or a predictive AI."""
    data = request.get_json(silent=True) or {}
    opponent = str(data.get("active_model", "fixed_share_meta"))
    policy = str(data.get("policy", "bayes_optimal"))
    moves = data.get("moves") or [0, 1, 2] * 4  # 12 rounds: 4x Rock, 4x Paper, 4x Scissors
    hub = get_hub()
    sess = ArenaSession(
        hub=hub,
        mode=str(data.get("mode", "classroom")),
        active_model=opponent,
        policy=policy,
        target_rounds=int(data.get("target_rounds", 0)),
    )
    sess.is_preset_demo = True
    opp_label = "L2 模仿上一拳" if opponent == "l2_mimic" else "预测型 AI"
    sess.preset_label = f"机制演示 · 预设 12 局石布剪循环（对手：{opp_label}）"
    last_res = None
    for mv in moves:
        last_res = sess.play_round(human_move=int(mv), rt_ms=620.0, viewtime_ms=900.0, teaching_peek=False)
    with _lock:
        if len(_sessions) > 50:
            oldest = next(iter(_sessions))
            _sessions.pop(oldest, None)
        _sessions[sess.session_id] = sess
    return jsonify({"ok": True, "last_round": last_res.get("last_round") if last_res else None, "state": sess.get_state()})


@app.route("/api/session/<sid>/start_showdown", methods=["POST"])
def api_start_showdown(sid: str):
    sess = _sessions.get(sid)
    if not sess:
        return jsonify({"ok": False, "error": "Session not found"}), 404
    data = request.get_json(silent=True) or {}
    challenger = data.get("active_model")
    with _lock:
        sess.start_showdown(challenger_model=challenger)
    return jsonify({"ok": True, "state": sess.get_state()})


@app.route("/api/session/<sid>/finetune", methods=["POST"])
def api_finetune(sid: str):
    sess = _sessions.get(sid)
    if not sess:
        return jsonify({"ok": False, "error": "Session not found"}), 404
    with _lock:
        res = sess.fit_personal_model()
        state = sess.get_state()
    return jsonify({**res, "state": state})


VALID_MODELS = {m["id"] for m in MODEL_CATALOG} | {"l2_mimic", "uniform_random", "personal_tuned"}
VALID_POLICIES = {"bayes_optimal", "pure_counter", "soft_exploit"}


@app.errorhandler(FileNotFoundError)
def handle_missing_models(exc: FileNotFoundError):
    return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/api/session/<sid>/config", methods=["POST"])
def api_config(sid: str):
    """Switch active model or counter policy live mid-match."""
    sess = _sessions.get(sid)
    if not sess:
        return jsonify({"ok": False, "error": "Session not found"}), 404
    data = request.get_json(silent=True) or {}
    with _lock:
        if "active_model" in data:
            candidate = str(data["active_model"])
            if candidate not in VALID_MODELS:
                return jsonify({"ok": False, "error": f"Unknown model: {candidate}"}), 400
            sess.active_model = candidate
        if "policy" in data:
            pol = str(data["policy"])
            if pol not in VALID_POLICIES:
                return jsonify({"ok": False, "error": f"Unknown policy: {pol}"}), 400
            sess.policy = pol
        if sess.phase not in ("finished", "ready_for_showdown"):
            sess._prepare_next_round()
        state = sess.get_state()
    return jsonify({"ok": True, "state": state})


def main() -> None:
    parser = argparse.ArgumentParser(description="Are-You-Really-Random RPS AI Arena Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print("[RPS Arena] Loading flagship trained models...")
    hub = get_hub()
    c = hub.meta["training_cohort"]
    print(
        f"[RPS Arena] Ready! Trained on {c['total_players']} real humans ({c['total_valid_moves']} moves). "
        f"Ensemble Val H-vs-H Acc={hub.meta['val_metrics']['ensemble_z3_cal']['val_dyads_acc']:.2%}"
    )
    print(f"[RPS Arena] HandLandmarker model present: {HAND_MODEL_PATH.exists()}")
    print(f"[RPS Arena] Open http://{args.host}:{args.port} in your browser!")
    from werkzeug.serving import WSGIRequestHandler
    WSGIRequestHandler.protocol_version = "HTTP/1.1"
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
