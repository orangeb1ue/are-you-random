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

from scripts.reproduce import stage_outputs
from scripts.verify_results import probabilities
from src.deep_models import CausalRNNModel, CausalTransformerModel, verify_sequence_model_causality
from src.features import FORBIDDEN_SUBSTRINGS, verify_strict_causality
from src.splits import verify_split_integrity


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify scientific anti-leakage and pipeline outputs.")
    parser.add_argument("--check-figures", action="store_true", help="Also verify all 13 figures exist.")
    parser.add_argument("--allow-partial", action="store_true", help="Verify only S1 through S3 after a main run.")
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
    stages = ["S2", "S3a", "S3b"]
    if not args.allow_partial:
        stages.extend(["S4", "S5"])
    pred_audit = {}
    for stage in stages:
        for path in stage_outputs(stage, "fixed"):
            if not path.endswith(".npz"):
                continue
            count = 54600 if stage == "S4" else (11046 if "_val_" in path else 11033)
            with np.load(ROOT / path) as z:
                keys = ["probs"] if stage in ("S4", "S5") else z.files
                if not keys:
                    raise ValueError(f"Empty prediction archive: {path}")
                for key in keys:
                    probabilities(z, key, count)
                    pred_audit[f"{path}:{key}"] = True
    checks["prediction_arrays_verified"] = len(pred_audit)

    # 5. Verify expected scientific CSVs (zero dependency on PPTX/PDF/slides)
    core_csvs = [
        "s1_bot_strategy_summary.csv",
        "s2_baseline_and_default_ml.csv",
        "s3_tuned_ml_and_dl.csv",
    ]
    extended_csvs = [
        "s4_nested_oof_folds.csv",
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
