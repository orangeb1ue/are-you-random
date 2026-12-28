"""Automated Scientific Integrity, Anti-Leakage, and Artifact Verification Suite.

Decoupled strictly from presentation/slide deliverables so the research codebase can be
verified independently on any clean clone.

Usage:
  python experiments/verify_reproducibility.py                 # Core scientific checks on results/
  python experiments/verify_reproducibility.py --check-figures # Also verify all 13 figure stems (PNG/SVG)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.deep_models import CausalRNNModel, CausalTransformerModel, verify_sequence_model_causality
from src.features import FORBIDDEN_SUBSTRINGS, verify_strict_causality
from src.splits import verify_split_integrity


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify scientific anti-leakage and pipeline outputs.")
    parser.add_argument("--check-figures", action="store_true", help="Also verify all 13 figures exist.")
    parser.add_argument("--allow-partial", action="store_true", help="Allow missing S4/S5/S9 CSVs if only baseline/main ran.")
    args = parser.parse_args()

    proc_dir = ROOT / "data/processed"
    res_dir = ROOT / "results"
    fig_dir = ROOT / "figures"

    checks: dict = {}

    # 1. Verify player/dyad split disjointness
    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")
    dyad_trials = pd.read_parquet(proc_dir / "dyads_trials.parquet")
    dyad_splits = pd.read_csv(proc_dir / "dyads_splits.csv")

    checks["primary_split_integrity"] = verify_split_integrity(trials, splits, group_col="player_id")
    checks["dyad_split_integrity"] = verify_split_integrity(dyad_trials, dyad_splits, group_col="game_id")

    # 2. Verify zero forbidden features in tabular feature metadata
    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    all_feat_names = [c for grp in s1["feature_groups"].values() for c in grp] + s1["z3_feature_names"]
    bad_hits = [c for c in all_feat_names if any(b in c for b in FORBIDDEN_SUBSTRINGS)]
    assert len(bad_hits) == 0, f"Forbidden features found: {bad_hits}"
    checks["zero_forbidden_features"] = True

    # 3. Verify strict causal perturbation invariance (tabular + PyTorch GRU/LSTM/Transformer)
    checks["tabular_causality"] = verify_strict_causality(trials, window=10)
    assert verify_sequence_model_causality(CausalRNNModel(27, 64, 2, 0.2, "gru"), 27)
    assert verify_sequence_model_causality(CausalRNNModel(23, 64, 2, 0.2, "lstm"), 23)
    assert verify_sequence_model_causality(CausalTransformerModel(23, 64, 4, 2, 128, 0.2), 23)
    checks["neural_sequence_causality"] = True

    # 4. Verify generated prediction probability arrays are finite, valid simplices
    pred_files = sorted((res_dir / "preds").glob("*.npz")) if (res_dir / "preds").exists() else []
    pred_audit = {}
    for pf in pred_files:
        z = np.load(pf, allow_pickle=True)
        for k in z.files:
            arr = z[k]
            if arr.ndim == 2 and arr.shape[1] == 3 and np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), f"Non-finite values in {pf.name}:{k}"
                assert (arr >= -1e-6).all() and (arr <= 1.0 + 1e-6).all(), f"Out-of-range probs in {pf.name}:{k}"
                row_sums = arr.sum(axis=1)
                assert np.max(np.abs(row_sums - 1.0)) < 1e-3, f"Probs don't sum to 1 in {pf.name}:{k}"
                pred_audit[f"{pf.name}:{k}"] = {"shape": list(arr.shape), "valid_simplex": True}
    checks["prediction_arrays_verified"] = len(pred_audit)

    # 5. Verify expected scientific CSVs (zero dependency on PPTX/PDF/slides)
    core_csvs = [
        "s1_bot_strategy_summary.csv",
        "s2_baseline_and_default_ml.csv",
        "s3_tuned_ml_and_dl.csv",
    ]
    extended_csvs = [
        "s4_null_controls.csv",
        "s4_window_sweep.csv",
        "s4_feature_ablations.csv",
        "s4_all183_by_bot_strategy.csv",
        "s4_dyads_external_validation.csv",
        "s4_paired_significance_tests.csv",
        "s5_z3_sample_efficiency.csv",
        "s5_online_adaptation_trajectory.csv",
        "s5_cluster_summary.csv",
        "s5_shap_global_importance.csv",
        "s9_loso_by_strategy.csv",
        "s9_generalization_hierarchy.csv",
        "s9_moderation_by_strategy.csv",
        "s9_strengthened_controls_summary.csv",
        "s9_regime_signal_decomposition.csv",
    ]
    expected_csvs = core_csvs if args.allow_partial else (core_csvs + extended_csvs)
    missing_csvs = [c for c in expected_csvs if not (res_dir / c).exists() or (res_dir / c).stat().st_size == 0]
    assert len(missing_csvs) == 0, f"Missing/empty scientific CSVs: {missing_csvs}"
    checks["scientific_csvs_verified"] = len(expected_csvs)

    if args.check_figures:
        expected_figs = [
            "fig01_behavior_landscape",
            "fig02_model_benchmark",
            "fig03_z3_equivariance_innovation",
            "fig04_optuna_and_dl_convergence",
            "fig05_null_controls_and_ablations",
            "fig06_rational_predictability_paradox",
            "fig07_aha_changepoint_dynamics",
            "fig08_online_adaptation_meta",
            "fig09_info_theory_and_calibration",
            "fig10_player_phenotyping_and_survey",
            "fig11_shap_interpretability",
            "fig12_loso_and_moderation",
            "fig13_controls_and_did",
        ]
        missing_figs = []
        for stem in expected_figs:
            for ext in ("png", "svg"):
                p = fig_dir / f"{stem}.{ext}"
                if not p.exists() or p.stat().st_size == 0:
                    missing_figs.append(str(p.name))
        assert len(missing_figs) == 0, f"Missing/empty figures: {missing_figs}"
        checks["figures_verified"] = len(expected_figs) * 2

    out_path = res_dir / "s7_verification_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, ensure_ascii=False)

    print("=== [Verify] ALL SCIENTIFIC INTEGRITY & ANTI-LEAKAGE CHECKS PASSED ===")
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
