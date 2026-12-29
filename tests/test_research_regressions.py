"""Falsification checks for fold selection and matched behavioral estimates."""
import numpy as np
import pandas as pd
import pytest

from experiments.step4_ablations_and_stats import nested_oof
from experiments.step6_generalization_deepening import matched_did


def test_outer_targets_cannot_change_their_predictions():
    rows = []
    for fold in range(5):
        for i in range(120):
            rows.append((fold, fold, i % 3, 0, i % 3))
    d = pd.DataFrame(rows, columns=["all183_fold", "player_id", "target_z3", "ref_move", "feature"])
    p, audit = nested_oof(d, ["feature"], 7, 1)
    outer = d.all183_fold == 0
    d.loc[outer, "target_z3"] = (d.loc[outer, "target_z3"] + 1) % 3
    changed, audit_changed = nested_oof(d, ["feature"], 7, 1)
    np.testing.assert_array_equal(p[outer], changed[outer])
    pd.testing.assert_series_equal(audit.iloc[0], audit_changed.iloc[0])
    d.loc[0, "all183_fold"] = 1
    with pytest.raises(ValueError):
        nested_oof(d, ["feature"], 7, 1)


def test_exact_matches_and_player_bootstrap_use_same_contrast():
    cp = pd.DataFrame({"player_id": list("abcd"), "is_aha_player": [True, True, False, False],
                       "tau_round": [40, 120, 0, 0]})
    rounds = np.arange(1, 161)
    df = pd.concat([pd.DataFrame({"player_id": p, "round_index": rounds, "log_rt_c": 0.0,
                                  "ml_correct": (rounds > t).astype(float)})
                    for p, t in zip("abcd", [40, 120, 40, 200])])
    result = matched_did(df, cp, 42)
    # The first control jumps at only one of the two shift times. Other pairs have zero change.
    row = result["acc_jump"]
    assert row["matched_ctrl_mean"] == 0.25
    assert row["did_shift_minus_ctrl"] == 0.75
    assert row["ci95_lo"] < 0.75 < row["ci95_hi"]
    assert result == matched_did(df, cp.iloc[::-1], 42)
    assert result["rt_peak_drop"]["ci95_hi"] == 0
