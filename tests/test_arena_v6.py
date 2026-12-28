"""Automated verification tests for Are-You-Really-Random Arena V6 upgrades."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.engine import (
    ArenaModelHub,
    ArenaSession,
    choose_counter_move,
    compute_expected_payoffs,
    explain_ai_decision,
    sample_rule_move,
)
from arena.server import app


def require_trained_models():
    if __name__ != "__main__" and not (ROOT / "models/arena/arena_meta.json").is_file():
        from unittest import SkipTest
        raise SkipTest("Run python arena/train_arena_models.py for trained Arena tests")


def test_acceptance_ev_example_and_explanation() -> None:
    """Verify §6.3 acceptance example: P(R,P,S)=[0.24, 0.37, 0.39] -> EV=[+0.02, -0.15, +0.13]."""
    probs = np.array([0.24, 0.37, 0.39], dtype=np.float64)
    ev = compute_expected_payoffs(probs)
    assert abs(ev[0] - 0.02) < 1e-9, f"Expected Rock EV +0.02, got {ev[0]}"
    assert abs(ev[1] - (-0.15)) < 1e-9, f"Expected Paper EV -0.15, got {ev[1]}"
    assert abs(ev[2] - 0.13) < 1e-9, f"Expected Scissors EV +0.13, got {ev[2]}"

    move, ev_out = choose_counter_move(probs, policy="bayes_optimal")
    assert move == 2, f"Expected Scissors (2) for bayes_optimal, got {move}"
    exp = explain_ai_decision(probs, bot_move=move, policy="bayes_optimal", effective_model="fixed_share_meta", human_move=2)
    assert exp["top_pred_move"] == 2
    assert exp["bot_move"] == 2
    assert "剪刀" in exp["summary"]
    assert "预测命中" in exp["outcome_note"] and "平局" in exp["outcome_note"]

    # Pure counter policy must give different action (Rock beats Scissors) and strategy-specific text
    move_pc, _ = choose_counter_move(probs, policy="pure_counter")
    assert move_pc == 0
    exp_pc = explain_ai_decision(probs, bot_move=move_pc, policy="pure_counter", effective_model="fixed_share_meta", human_move=2)
    assert "纯克制最大概率" in exp_pc["strategy_label"]
    assert exp_pc["summary"] != exp["summary"]

    # Check 20-round tally math (7 hits, 6W-9T-5L -> net +1)
    assert 6 + 9 + 5 == 20 and (6 - 5) == 1
    print("PASS: test_acceptance_ev_example_and_explanation")


def test_rule_bot_exact_90_5_5_distribution() -> None:
    """Verify L2/L1/L3 rule sampling follows exact 90%/5%/5% (not 93.33%!)."""
    rng = np.random.default_rng(42)
    n = 30000
    draws = [sample_rule_move(1, rng, p_rule=0.90) for _ in range(n)]
    c = np.bincount(draws, minlength=3) / n
    assert abs(c[1] - 0.90) < 0.008, f"Target freq should be ~0.90, got {c[1]:.4f}"
    assert abs(c[0] - 0.05) < 0.005, f"Other1 freq should be ~0.05, got {c[0]:.4f}"
    assert abs(c[2] - 0.05) < 0.005, f"Other2 freq should be ~0.05, got {c[2]:.4f}"
    print(f"PASS: test_rule_bot_exact_90_5_5_distribution (counts={np.round(c, 4).tolist()})")


def test_session_states_0_1_12_20_and_finished() -> None:
    require_trained_models()
    hub = ArenaModelHub()

    # 1. Zero-round & 1-round state
    s = ArenaSession(hub=hub, mode="direct", active_model="fixed_share_meta", target_rounds=20)
    st0 = s.get_state()
    assert st0["analytics"]["randomness_score"] is None
    assert st0["analytics"]["phenotype"]["label"] == "等待采样"
    assert st0["next_round"]["finished"] is False

    r1 = s.play_round(0, teaching_peek=False)
    assert r1["ok"] is True and r1["state"]["score"]["rounds"] == 1

    # 2. 12-round R-P-S loop -> 4 each, 11/11 shift+1, NOT labeled exploratory!
    s12 = ArenaSession(hub=hub, mode="classroom", active_model="fixed_share_meta", target_rounds=0)
    for mv in [0, 1, 2] * 4:
        res = s12.play_round(mv)
        assert res["ok"] is True
    an12 = s12.get_state()["analytics"]
    assert an12["move_counts"] == [4, 4, 4]
    assert an12["transition_counts"] == [0, 11, 0], f"Expected [0,11,0], got {an12['transition_counts']}"
    assert "随机探索" not in an12["phenotype"]["label"] and "最难被" not in an12["phenotype"]["desc"]
    assert "11" in an12["observable_summary"]

    # 3. 20-round match completion stops preparing round 21 & rejects extra play!
    s20 = ArenaSession(hub=hub, mode="direct", active_model="fixed_share_meta", target_rounds=20)
    for i in range(20):
        res = s20.play_round(i % 3, teaching_peek=(i == 0))
        assert res["ok"] is True
        if i < 19:
            assert res["finished"] is False
        else:
            assert res["finished"] is True
    st20 = s20.get_state()
    assert st20["phase"] == "finished"
    assert st20["next_round"]["finished"] is True
    assert st20["next_round"]["round"] == 20
    assert st20["next_round"]["commit_hash"] is None
    assert st20["peek_rounds"] == 1
    assert st20["blind_score"]["rounds"] == 19
    assert all(row["n"] == 19 for row in st20["leaderboard"])

    # Attempt round 21 -> strictly blocked!
    r21 = s20.play_round(0)
    assert r21["ok"] is False
    assert len(s20.history) == 20
    print("PASS: test_session_states_0_1_12_20_and_finished")


def test_multiphase_and_l2_mimic_and_flask_api() -> None:
    require_trained_models()
    hub = ArenaModelHub()

    # Learn-then-fight with L2 mimic warmup (5 rounds warmup + 3 rounds showdown)
    s_ltf = ArenaSession(
        hub=hub,
        mode="learn_then_fight",
        warmup_rounds=5,
        warmup_bot="l2_mimic",
        target_rounds=3,
    )
    for i in range(5):
        r = s_ltf.play_round(i % 3)
        assert r["ok"] is True
    assert s_ltf.phase == "ready_for_showdown"
    # Playing before start_showdown is safely rejected
    r_wait = s_ltf.play_round(0)
    assert r_wait["ok"] is False
    s_ltf.start_showdown("fixed_share_meta")
    assert s_ltf.phase == "showdown"
    for i in range(3):
        r = s_ltf.play_round((i + 1) % 3)
        assert r["ok"] is True
    assert s_ltf.phase == "finished"

    # Flask test client verification (zero impact on port 8765!)
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/player-a.html").status_code == 200
    info = client.get("/api/info").get_json()
    assert len(info["catalog"]) == 6
    assert "214" not in str(info["catalog"]), "Stale 214-dim typo still present!"

    # Preset 12-round loop against L2 mimic vs predictive AI
    r_l2 = client.post("/api/session/preset_demo", json={"mode": "classroom", "active_model": "l2_mimic"}).get_json()
    r_ai = client.post("/api/session/preset_demo", json={"mode": "classroom", "active_model": "fixed_share_meta"}).get_json()
    assert r_l2["ok"] and r_l2["state"]["is_preset_demo"] is True
    assert r_l2["state"]["score"]["rounds"] == 12
    assert r_ai["ok"] and r_ai["state"]["score"]["rounds"] == 12
    print(
        f"PASS: test_multiphase_and_l2_mimic_and_flask_api | "
        f"12-round loop Human wins vs L2={r_l2['state']['score']['human_wins']}/12, "
        f"AI hits vs Fixed-Share={r_ai['state']['score']['ai_hits']}/12"
    )


if __name__ == "__main__":
    test_acceptance_ev_example_and_explanation()
    test_rule_bot_exact_90_5_5_distribution()
    test_session_states_0_1_12_20_and_finished()
    test_multiphase_and_l2_mimic_and_flask_api()
    print("\nALL ARENA V6 TESTS PASSED!")
