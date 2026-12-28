"""Core unit & invariant tests for the Are-You-Really-Random research pipeline.

Runs completely without private data or pretrained weights (`pytest tests/test_research_pipeline.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import compute_rps_outcome
from src.features import (
    FORBIDDEN_SUBSTRINGS,
    build_causal_features,
    build_z3_equivariant_features,
    verify_strict_causality,
    z3_probs_to_absolute_probs,
)
from src.metrics import evaluate_uniform_theoretical, normalize_probs
from src.splits import create_primary_splits, verify_split_integrity


def _make_synthetic_trials(n_players: int = 15, n_rounds: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    strats = ["prev_move_positive", "opponent_prev_move_nil", "win_nil_lose_positive"]
    rows, players = [], []
    for i in range(n_players):
        pid = f"p{i:02d}"
        gid = f"g{i:02d}"
        st = strats[i % 3]
        players.append({"player_id": pid, "game_id": gid, "bot_strategy": st})
        for r in range(1, n_rounds + 1):
            hm = int(rng.integers(0, 3))
            om = int(rng.integers(0, 3))
            if i == 0 and r == 10:
                rows.append({
                    "game_id": gid, "player_id": pid, "round_index": r, "bot_strategy": st,
                    "human_move": -1, "opp_move": om, "outcome": 0, "player_rt": np.nan,
                    "outcome_viewtime": 800.0, "player_points": -1.0, "is_valid_target": False,
                })
            else:
                oc = compute_rps_outcome(hm, om)
                rows.append({
                    "game_id": gid, "player_id": pid, "round_index": r, "bot_strategy": st,
                    "human_move": hm, "opp_move": om, "outcome": oc,
                    "player_rt": 650.0, "outcome_viewtime": 900.0,
                    "player_points": float(3.0 if oc == 2 else (-1.0 if oc == 0 else 0.0)),
                    "is_valid_target": True,
                })
    return pd.DataFrame(rows), pd.DataFrame(players)


def test_rps_payoff_and_outcome_rules():
    # Rock(0) beats Scissors(2), Paper(1) beats Rock(0), Scissors(2) beats Paper(1)
    assert compute_rps_outcome(0, 2) == 2
    assert compute_rps_outcome(1, 0) == 2
    assert compute_rps_outcome(2, 1) == 2
    assert compute_rps_outcome(0, 0) == 1
    assert compute_rps_outcome(0, 1) == 0


def test_causality_and_zero_forbidden_features():
    trials, players = _make_synthetic_trials()
    abs_df, groups = build_causal_features(trials, window=5, alpha=1.0)
    z3_df, z3_cols = build_z3_equivariant_features(abs_df, window=5)
    all_cols = [c for g in groups.values() for c in g] + z3_cols
    assert not any(any(sub in col for sub in FORBIDDEN_SUBSTRINGS) for col in all_cols)
    rep = verify_strict_causality(trials, window=5)
    assert rep["causality_test_passed"] is True
    assert rep["max_abs_diff_up_to_perturbed_round"] == 0.0


def test_z3_inverse_mapping_and_missing_ref_uniform():
    p_rel = np.array([[0.1, 0.7, 0.2], [0.2, 0.5, 0.3], [0.3, 0.6, 0.1], [0.8, 0.1, 0.1]])
    ref = np.array([0, 1, 2, -1])
    p_abs = z3_probs_to_absolute_probs(p_rel, ref)
    assert np.allclose(p_abs[0], [0.1, 0.7, 0.2])
    assert np.allclose(p_abs[1], [0.3, 0.2, 0.5])
    assert np.allclose(p_abs[2], [0.6, 0.1, 0.3])
    assert np.allclose(p_abs[3], [1 / 3, 1 / 3, 1 / 3])
    normed = normalize_probs(p_abs)
    assert np.allclose(normed.sum(axis=1), 1.0)


def test_group_splits_disjoint():
    trials, players = _make_synthetic_trials(n_players=24, n_rounds=20)
    splits = create_primary_splits(players, n_cv_folds=3, random_seed=42)
    audit = verify_split_integrity(trials, splits, group_col="player_id")
    assert sum(v["n_groups"] for v in audit.values()) == 24


def test_uniform_theoretical_exact():
    y = np.array([0, 1, 2, 0, 1, 2])
    pids = np.array(["a", "a", "a", "b", "b", "b"])
    m = evaluate_uniform_theoretical(y, pids)
    assert abs(m["accuracy"] - 1.0 / 3.0) < 1e-12
    assert abs(m["log_loss"] - np.log(3.0)) < 1e-12
    assert abs(m["brier_score"] - 2.0 / 3.0) < 1e-12
    assert m["ece"] == 0.0


def test_configs_and_reference_sanitized():
    import re
    manifest = json.loads((ROOT / "configs" / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["datasets"]["hm_rps_public"]["commit"] == "77edd3a54741433e550a68bd5c9248086b05e676"
    assert manifest["datasets"]["rps-dyads"]["commit"] == "a628d10631cd3d9bdcaf929d7ae97d0e1f60dbc3"
    s5_ref = (ROOT / "results" / "reference" / "s5_innovations_summary.json").read_text(encoding="utf-8")
    uuid_pat = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    assert uuid_pat.search(s5_ref) is None, "Found raw UUID in sanitized s5_innovations_summary.json"
