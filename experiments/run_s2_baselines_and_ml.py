"""Stage S2: Baselines (Uniform -> VMM -> Online Individual) and Untuned Traditional ML Models.

Compares BOTH Standard Absolute-Frame and Z3-Equivariant Relative-Frame formulations
under strict player-grouped train/val/test evaluation (rounds 2..300, valid targets only).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from src.baselines import (
    GlobalPriorBaseline,
    OnlineIndividualVMM,
    PlayerOnlineFreqBaseline,
    PopulationMarkovChain,
    UniformBaseline,
    VariableOrderMarkovModel,
    WSLSRuleBaseline,
)
from src.data_loader import save_json
from src.features import z3_probs_to_absolute_probs
from src.metrics import (
    compute_player_level_metrics,
    evaluate_predictions,
    evaluate_uniform_theoretical,
)
from src.traditional_ml import fit_and_predict_tabular, make_default_traditional_models


def main() -> None:
    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["random_seed"]
    n_jobs = cfg["training"]["n_jobs"]
    min_round = cfg["splits"]["primary_eval_min_round"]
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)

    abs_feat_cols = [c for cols in s1_meta["feature_groups"].values() for c in cols]
    z3_feat_cols = s1_meta["z3_feature_names"]

    # Attach split labels strictly by player_id
    abs_df = abs_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")

    # Verify exact row alignment between abs_df and z3_df
    assert (abs_df["player_id"].values == z3_df["player_id"].values).all()
    assert (abs_df["round_index"].values == z3_df["round_index"].values).all()

    # Evaluation mask: rounds >= 2 and valid R/P/S target
    eval_mask = (abs_df["round_index"] >= min_round) & (abs_df["is_valid_target"])
    tr_mask = eval_mask & (abs_df["split"] == "train")
    va_mask = eval_mask & (abs_df["split"] == "val")
    te_mask = eval_mask & (abs_df["split"] == "test")

    # Note: for Z3 models, target_z3 requires ref_move >= 0 (true for all rounds >= 2 except rare round-1 timeout)
    tr_z3_mask = tr_mask & (z3_df["target_z3"] >= 0)

    print(
        f"Primary eval counts (round >= {min_round}, valid target): "
        f"Train={tr_mask.sum()}, Val={va_mask.sum()}, Test={te_mask.sum()}"
    )

    y_va = abs_df.loc[va_mask, "human_move"].values.astype(int)
    p_va_ids = abs_df.loc[va_mask, "player_id"].values
    y_te = abs_df.loc[te_mask, "human_move"].values.astype(int)
    p_te_ids = abs_df.loc[te_mask, "player_id"].values

    results_rows = []
    saved_val_probs = {}
    saved_test_probs = {}

    def record_model(
        name: str,
        family: str,
        frame: str,
        probs_va: np.ndarray,
        probs_te: np.ndarray,
        fit_s: float,
        inf_s: float,
    ) -> None:
        if name == "Uniform Random":
            m_va = evaluate_uniform_theoretical(y_va, p_va_ids)
            m_te = evaluate_uniform_theoretical(y_te, p_te_ids)
        else:
            m_va = evaluate_predictions(y_va, probs_va, p_va_ids, n_bootstrap=1000, seed=seed)
            m_te = evaluate_predictions(y_te, probs_te, p_te_ids, n_bootstrap=2000, seed=seed)
        row = {
            "model": name,
            "family": family,
            "frame": frame,
            "val_acc": m_va["accuracy"],
            "val_log_loss": m_va["log_loss"],
            "val_brier": m_va["brier_score"],
            "test_acc": m_te["accuracy"],
            "test_acc_ci_lo": m_te["player_acc_ci95_lo"],
            "test_acc_ci_hi": m_te["player_acc_ci95_hi"],
            "test_macro_f1": m_te["macro_f1"],
            "test_log_loss": m_te["log_loss"],
            "test_ll_ci_lo": m_te["player_ll_ci95_lo"],
            "test_ll_ci_hi": m_te["player_ll_ci95_hi"],
            "test_info_gain_bits": m_te["info_gain_bits_vs_uniform"],
            "test_brier": m_te["brier_score"],
            "test_ece": m_te["ece"],
            "test_player_acc_std": m_te["player_acc_std"],
            "fit_sec": fit_s,
            "infer_sec": inf_s,
        }
        results_rows.append(row)
        key = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        saved_val_probs[key] = probs_va.astype(np.float32)
        saved_test_probs[key] = probs_te.astype(np.float32)
        print(
            f"  [{family:12s}] {name:34s} | Val Acc={m_va['accuracy']:.4f} LL={m_va['log_loss']:.4f} | "
            f"Test Acc={m_te['accuracy']:.4f} [{m_te['player_acc_ci95_lo']:.4f},{m_te['player_acc_ci95_hi']:.4f}] "
            f"LL={m_te['log_loss']:.4f} Brier={m_te['brier_score']:.4f} ECE={m_te['ece']:.4f} ({fit_s:.2f}s)"
        )

    # =========================================================================
    # 1. BASELINE & MARKOV MODELS
    # =========================================================================
    print("\n=== [S2] Running Baselines & Markov Models ===")
    baselines = [
        ("Uniform Random", "Baseline", "Absolute", UniformBaseline()),
        ("Global Empirical Prior", "Baseline", "Absolute", GlobalPriorBaseline(alpha=1.0)),
        ("Player Online Frequency", "Baseline", "Online", PlayerOnlineFreqBaseline(alpha=1.0)),
        ("WSLS Heuristic Rule", "Baseline", "Z3-Rule", WSLSRuleBaseline(alpha=1.0)),
        ("Markov-1 (Own)", "Markov", "Absolute", PopulationMarkovChain(order=1, include_opp=False, alpha=1.0)),
        ("Markov-1 (Joint Own+Opp)", "Markov", "Absolute", PopulationMarkovChain(order=1, include_opp=True, alpha=1.0)),
        ("Markov-2 (Joint Own+Opp)", "Markov", "Absolute", PopulationMarkovChain(order=2, include_opp=True, alpha=2.0)),
        ("Variable-Order Markov (VMM-Z3)", "Markov", "Z3-Equiv", VariableOrderMarkovModel(alpha=2.0)),
        ("Online Individual VMM", "Online-Only", "Online-Z3", OnlineIndividualVMM(alpha=1.5)),
    ]

    # Note: OnlineIndividualVMM needs full chronological sequence per player before masking eval rows
    for name, family, frame, mdl in baselines:
        t0 = time.perf_counter()
        mdl.fit(abs_df.loc[tr_mask])
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        if isinstance(mdl, OnlineIndividualVMM):
            # Predict chronologically across all rounds of val/test players, then slice eval_mask
            va_full = abs_df.loc[abs_df["split"] == "val"].copy().reset_index(drop=True)
            te_full = abs_df.loc[abs_df["split"] == "test"].copy().reset_index(drop=True)
            p_va_all = mdl.predict_proba(va_full)
            p_te_all = mdl.predict_proba(te_full)
            va_sub = (va_full["round_index"] >= min_round) & (va_full["is_valid_target"])
            te_sub = (te_full["round_index"] >= min_round) & (te_full["is_valid_target"])
            p_va = p_va_all[va_sub.values]
            p_te = p_te_all[te_sub.values]
        else:
            p_va = mdl.predict_proba(abs_df.loc[va_mask])
            p_te = mdl.predict_proba(abs_df.loc[te_mask])
        inf_s = time.perf_counter() - t1
        record_model(name, family, frame, p_va, p_te, fit_s, inf_s)

    # =========================================================================
    # 2. DEFAULT TRADITIONAL ML MODELS (ABSOLUTE FRAME)
    # =========================================================================
    print("\n=== [S2] Training Untuned Traditional ML Models (Absolute Frame, 252 features) ===")
    X_tr = abs_df.loc[tr_mask, abs_feat_cols].values.astype(np.float32)
    y_tr = abs_df.loc[tr_mask, "human_move"].values.astype(int)
    X_va = abs_df.loc[va_mask, abs_feat_cols].values.astype(np.float32)
    X_te = abs_df.loc[te_mask, abs_feat_cols].values.astype(np.float32)

    default_models = make_default_traditional_models(seed=seed, n_jobs=n_jobs)
    for name, builder in default_models.items():
        mdl = builder()
        p_va, fit_s, inf_va = fit_and_predict_tabular(mdl, X_tr, y_tr, X_va)
        t1 = time.perf_counter()
        p_te = mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1
        record_model(name, "Traditional-ML", "Absolute", p_va, p_te, fit_s, inf_s)

    # =========================================================================
    # 3. DEFAULT TRADITIONAL ML MODELS (Z3-EQUIVARIANT FRAME — INNOVATION TEST)
    # =========================================================================
    print("\n=== [S2] Training Untuned Traditional ML Models (Z3-Equivariant Frame, 243 features) ===")
    X_tr_z3 = z3_df.loc[tr_z3_mask, z3_feat_cols].values.astype(np.float32)
    y_tr_z3 = z3_df.loc[tr_z3_mask, "target_z3"].values.astype(int)
    X_va_z3 = z3_df.loc[va_mask, z3_feat_cols].values.astype(np.float32)
    X_te_z3 = z3_df.loc[te_mask, z3_feat_cols].values.astype(np.float32)
    ref_va = z3_df.loc[va_mask, "ref_move"].values.astype(int)
    ref_te = z3_df.loc[te_mask, "ref_move"].values.astype(int)

    z3_subset = [
        "LogisticRegression (Default)",
        "RandomForest (Default)",
        "LightGBM (Default)",
        "XGBoost (Default)",
    ]
    for base_name in z3_subset:
        mdl = default_models[base_name]()
        p_va_rel, fit_s, _ = fit_and_predict_tabular(mdl, X_tr_z3, y_tr_z3, X_va_z3)
        t1 = time.perf_counter()
        p_te_rel = mdl.predict_proba(X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_abs = z3_probs_to_absolute_probs(p_va_rel, ref_va)
        p_te_abs = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        z3_name = base_name.replace("(Default)", "(Z3-Equiv Default)")
        record_model(z3_name, "Traditional-ML", "Z3-Equiv", p_va_abs, p_te_abs, fit_s, inf_s)

    res_df = pd.DataFrame(results_rows).sort_values("test_log_loss").reset_index(drop=True)
    res_df.to_csv(res_dir / "s2_baseline_and_default_ml.csv", index=False)
    np.savez_compressed(preds_dir / "s2_val_probs.npz", **saved_val_probs)
    np.savez_compressed(preds_dir / "s2_test_probs.npz", **saved_test_probs)

    print("\n=== [S2] Leaderboard Sorted by Test Log Loss ===")
    print(
        res_df[["model", "frame", "val_acc", "val_log_loss", "test_acc", "test_log_loss", "test_brier", "test_ece"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n[S2] Completed successfully!")


if __name__ == "__main__":
    main()
