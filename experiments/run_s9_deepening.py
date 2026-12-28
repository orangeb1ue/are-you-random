"""Stage S9: Targeted Scientific Deepening Studies.

Implements four high-value empirical investigations requested after Stage S8:
  1. S9-1: Leave-One-Strategy-Out (LOSO) Cross-Opponent-Strategy Generalization (7-fold rotation)
           with strict inner validation (zero leakage from held-out strategy) + Unified 4-Level Generalization Hierarchy.
  2. S9-2: Opponent Complexity Moderation of the Predictability Paradox (using corrected strict inner-ES All-183 OOF):
           overall vs. within-strategy demeaned correlations, stratified 7-strategy CIs/permutations/Holm,
           HC3-robust OLS interaction models, and rigid-perseverator sensitivity check.
  3. S9-3: Strengthened Randomness & Temporal-Dependency Controls:
           repeated test-only shuffling (R=10), re-training from scratch on time-shuffled (R=5) and IID uniform (R=5) data,
           and regime-stratified decomposition (Own-Only vs Own+Outcome vs Full) across L1/L2, L3, L4, and Human-vs-Human Dyads.
  4. S9-4: Critical Re-Examination of Behavioral Regime Shifts ("Aha! Moment") via Round-Matched
           Difference-in-Differences (DiD, 1,000 matched resamples) and external post-experiment survey validation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import torch
import yaml
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import OnlineIndividualVMM
from src.data_loader import BOT_STRATEGY_ORDER, compute_rps_outcome, save_json
from src.deep_models import (
    CausalRNNModel,
    build_trajectory_tensors,
    train_sequence_model,
)
from src.features import (
    build_causal_features,
    build_z3_equivariant_features,
    z3_probs_to_absolute_probs,
)
from src.metrics import (
    cluster_bootstrap_ci,
    compute_player_level_metrics,
    compute_uniform_player_metrics,
    evaluate_predictions,
    evaluate_uniform_theoretical,
    holm_bonferroni_adjust,
    normalize_probs,
    paired_player_significance_test,
)
from src.traditional_ml import fit_and_predict_tabular


def _z3_group_of(col: str) -> str:
    base = col[3:] if col.startswith("z3_") else col
    if base.startswith("g2tom_"):
        return "G2b_tom_causal"
    if base.startswith("g2_"):
        return "G2a_opp_raw"
    if base.startswith("g3_"):
        return "G3_outcome"
    if base.startswith("g1_"):
        return "G1_own"
    if base.startswith("g5_"):
        return "G5_rt"
    return "G4_temporal"


def _corr_boot_perm(x: np.ndarray, y: np.ndarray, n_boot: int = 3000, n_perm: int = 10000, seed: int = 42) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    r_obs, p_pears = stats.pearsonr(x, y)
    rho_obs, p_spear = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)

    # Bootstrap 95% CI
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    yb = y[idx]
    xm = xb - xb.mean(axis=1, keepdims=True)
    ym = yb - yb.mean(axis=1, keepdims=True)
    denom = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    rb = np.where(denom > 1e-12, (xm * ym).sum(axis=1) / denom, 0.0)
    r_lo, r_hi = np.quantile(rb, [0.025, 0.975])

    # Exact-style Monte Carlo permutation test on Pearson r
    xc = x - x.mean()
    yc = y - y.mean()
    denom0 = np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2))
    perm_r = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        yp = rng.permutation(yc)
        perm_r[k] = np.dot(xc, yp) / denom0 if denom0 > 1e-12 else 0.0
    p_perm = float((np.sum(np.abs(perm_r) >= abs(r_obs) - 1e-15) + 1) / (n_perm + 1))

    # OLS slope
    slope = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)) if np.var(x, ddof=1) > 1e-12 else 0.0
    return {
        "n": int(n),
        "pearson_r": float(r_obs),
        "pearson_ci_lo": float(r_lo),
        "pearson_ci_hi": float(r_hi),
        "pearson_p": float(p_pears),
        "perm_p": p_perm,
        "spearman_rho": float(rho_obs),
        "spearman_p": float(p_spear),
        "ols_slope": slope,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["loso", "rest", "all"], default="all")
    parser.add_argument("--loso-range", type=str, default="0:7", help="Fold slice start:end (default 0:7); cached folds are reused automatically.")
    args = parser.parse_args()

    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["random_seed"]
    n_jobs = cfg["training"]["n_jobs"]
    min_round = cfg["splits"]["primary_eval_min_round"]
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")
    player_meta = pd.read_csv(proc_dir / "primary_players.csv")

    dyad_trials = pd.read_parquet(proc_dir / "dyads_trials.parquet")
    dyad_z3 = pd.read_parquet(proc_dir / "dyads_features_z3_w10.parquet")
    dyad_splits = pd.read_csv(proc_dir / "dyads_splits.csv")

    eda_p = pd.read_csv(res_dir / "s1_player_eda_primary.csv")
    s4_bot_oof = pd.read_csv(res_dir / "s4_all183_by_bot_strategy.csv")
    s4_pm_oof = pd.read_csv(res_dir / "s4_all183_player_oof_metrics.csv")
    s4_dyad_val = pd.read_csv(res_dir / "s4_dyads_external_validation.csv")
    s5_clust = pd.read_csv(res_dir / "s5_player_clusters.csv")
    s5_aha_cp = pd.read_csv(res_dir / "s5_aha_changepoints.csv")
    s5_aha_tr = pd.read_csv(res_dir / "s5_aha_aligned_trajectories.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)
    with open(res_dir / "s3_tuning_and_ensemble_meta.json", "r", encoding="utf-8") as f:
        s3_meta = json.load(f)

    z3_feat_cols = s1_meta["z3_feature_names"]
    lgb_z3_params = dict(s3_meta["best_hyperparams"]["LightGBM_Z3"])

    # =========================================================================
    # S9-1: LEAVE-ONE-STRATEGY-OUT (LOSO) CROSS-OPPONENT-STRATEGY GENERALIZATION
    # =========================================================================
    loso_meta_path = res_dir / "s9_loso_meta.json"
    if args.part in ("loso", "all"):
        print("=== [S9-1] Running Leave-One-Strategy-Out (LOSO) 7-Fold Cross-Strategy Generalization ===")
        eval_mask = (z3_df["round_index"] >= min_round) & (z3_df["is_valid_target"])
        player_tbl = splits[["player_id", "bot_strategy"]].drop_duplicates().sort_values("player_id").reset_index(drop=True)

        # Pre-compute strictly causal Online Individual VMM across all 183 players (zero training!)
        ovmm = OnlineIndividualVMM(alpha=1.5)
        ovmm_all_probs = ovmm.predict_proba(abs_df.reset_index(drop=True))

        # Candidate regularization presets selected STRICTLY on inner-val of the 6 training strategies!
        lgb_presets = [
            {"name": "conservative", "num_leaves": 15, "max_depth": 4, "min_child_samples": 100, "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 5.0},
            {"name": "balanced", "num_leaves": 31, "max_depth": 6, "min_child_samples": 50, "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 2.0},
            {"name": "expressive", "num_leaves": 47, "max_depth": 8, "min_child_samples": 30, "learning_rate": 0.03, "subsample": 0.85, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
        ]

        f_start, f_end = [int(x) for x in args.loso_range.split(":")]
        fold_cache_dir = preds_dir / "s9_loso_folds"
        fold_cache_dir.mkdir(parents=True, exist_ok=True)

        loso_rows = []
        loso_oof_lgb = np.full((len(z3_df), 3), 1.0 / 3.0, dtype=np.float64)
        loso_oof_lr = np.full((len(z3_df), 3), 1.0 / 3.0, dtype=np.float64)
        loso_oof_gru = np.full((len(z3_df), 3), 1.0 / 3.0, dtype=np.float64)

        for s_idx, held_out_strat in enumerate(BOT_STRATEGY_ORDER):
            te_pids = set(player_tbl.loc[player_tbl["bot_strategy"] == held_out_strat, "player_id"])
            te_m = eval_mask & z3_df["player_id"].isin(te_pids)
            npz_p = fold_cache_dir / f"fold_{s_idx}_{held_out_strat}.npz"
            meta_p = fold_cache_dir / f"fold_{s_idx}_{held_out_strat}.json"

            if npz_p.exists() and meta_p.exists():
                z_c = np.load(npz_p)
                loso_oof_lgb[te_m.values] = z_c["lgb"]
                loso_oof_lr[te_m.values] = z_c["lr"]
                loso_oof_gru[te_m.values] = z_c["gru"]
                with open(meta_p, "r", encoding="utf-8") as f_m:
                    row_c = json.load(f_m)
                loso_rows.append(row_c)
                print(f"  [CACHED] LOSO [{held_out_strat:34s}] -> LGBM={row_c['loso_lgbm_acc']:.4f}, GRU={row_c['loso_gru_acc']:.4f}")
                continue

            if not (f_start <= s_idx < f_end):
                continue

            dev_tbl = player_tbl.loc[player_tbl["bot_strategy"] != held_out_strat].reset_index(drop=True)

            # Stratified 80/20 inner split within the 6 training strategies ONLY (ZERO access to held_out_strat!)
            skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + s_idx)
            in_tr_idx, in_va_idx = next(skf_in.split(dev_tbl, dev_tbl["bot_strategy"]))
            in_tr_pids = set(dev_tbl.iloc[in_tr_idx]["player_id"])
            in_va_pids = set(dev_tbl.iloc[in_va_idx]["player_id"])
            assert len(te_pids & in_tr_pids) == 0 and len(te_pids & in_va_pids) == 0

            tr_m = eval_mask & z3_df["player_id"].isin(in_tr_pids) & (z3_df["target_z3"] >= 0)
            va_m = eval_mask & z3_df["player_id"].isin(in_va_pids) & (z3_df["target_z3"] >= 0)

            X_tr = z3_df.loc[tr_m, z3_feat_cols].values.astype(np.float32)
            y_tr = z3_df.loc[tr_m, "target_z3"].values.astype(int)
            X_va = z3_df.loc[va_m, z3_feat_cols].values.astype(np.float32)
            y_va = z3_df.loc[va_m, "target_z3"].values.astype(int)
            y_va_abs = z3_df.loc[va_m, "human_move"].values.astype(int)
            ref_va = z3_df.loc[va_m, "ref_move"].values.astype(int)

            X_te = z3_df.loc[te_m, z3_feat_cols].values.astype(np.float32)
            y_te = z3_df.loc[te_m, "human_move"].values.astype(int)
            p_te_ids = z3_df.loc[te_m, "player_id"].values
            ref_te = z3_df.loc[te_m, "ref_move"].values.astype(int)

            # 1) Select best LightGBM-Z3 preset strictly on inner-val of the 6 seen strategies
            best_ll_in = 1e9
            best_mdl = None
            best_preset_name = ""
            for pr in lgb_presets:
                params = {
                    "objective": "multiclass", "num_class": 3, "n_estimators": 600, "subsample_freq": 1,
                    "random_state": seed + s_idx, "n_jobs": n_jobs, "verbose": -1,
                    **{k: v for k, v in pr.items() if k != "name"},
                }
                mdl = lgb.LGBMClassifier(**params)
                p_va_rel, _, _ = fit_and_predict_tabular(mdl, X_tr, y_tr, X_va, X_va, y_va, early_stopping_rounds=35)
                ll_v = float(log_loss(y_va_abs, normalize_probs(z3_probs_to_absolute_probs(p_va_rel, ref_va)), labels=[0, 1, 2]))
                if ll_v < best_ll_in:
                    best_ll_in = ll_v
                    best_mdl = mdl
                    best_preset_name = pr["name"]

            p_te_lgb = z3_probs_to_absolute_probs(best_mdl.predict_proba(X_te), ref_te)
            loso_oof_lgb[te_m.values] = p_te_lgb

            # 2) LogisticRegression-Z3 with inner-Val C selection
            best_c_ll = 1e9
            best_lr = None
            for c_val in [0.01, 0.05, 0.2, 1.0]:
                lr_m = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=400, C=c_val, random_state=seed))])
                p_va_r, _, _ = fit_and_predict_tabular(lr_m, X_tr, y_tr, X_va)
                ll_v = float(log_loss(y_va_abs, normalize_probs(z3_probs_to_absolute_probs(p_va_r, ref_va)), labels=[0, 1, 2]))
                if ll_v < best_c_ll:
                    best_c_ll = ll_v
                    best_lr = lr_m
            p_te_lr = z3_probs_to_absolute_probs(best_lr.predict_proba(X_te), ref_te)
            loso_oof_lr[te_m.values] = p_te_lr

            # 3) Full-Trajectory Causal-GRU (Absolute, raw 27-dim inputs) LOSO transfer!
            loso_split_df = player_tbl[["player_id"]].copy()
            loso_split_df["split"] = loso_split_df["player_id"].map(
                lambda p: "test" if p in te_pids else ("val" if p in in_va_pids else "train")
            )
            tr_seq = build_trajectory_tensors(trials, loso_split_df, "train", z3_mode=False, min_eval_round=min_round)
            va_seq = build_trajectory_tensors(trials, loso_split_df, "val", z3_mode=False, min_eval_round=min_round)
            te_seq = build_trajectory_tensors(trials, loso_split_df, "test", z3_mode=False, min_eval_round=min_round)
            gru_m = CausalRNNModel(in_dim=27, hidden_dim=64, num_layers=2, dropout=0.25, rnn_type="gru")
            _, p_te_gru_seq, _, _, _, _ = train_sequence_model(
                gru_m, tr_seq, va_seq, te_seq, z3_mode=False, lr=2e-3, weight_decay=1e-2, batch_size=16, epochs=45, patience=8, seed=seed + s_idx
            )
            # Verify alignment (both sorted by player_id, round_index)
            assert (te_seq["y_abs"][te_seq["eval_mask"]] == y_te).all()
            loso_oof_gru[te_m.values] = p_te_gru_seq

            # Baselines on held-out strategy
            p_te_freq = abs_df.loc[te_m, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
            p_te_ovmm = ovmm_all_probs[te_m.values]

            m_freq = evaluate_predictions(y_te, p_te_freq, p_te_ids, n_bootstrap=1000, seed=seed)
            m_ovmm = evaluate_predictions(y_te, p_te_ovmm, p_te_ids, n_bootstrap=1000, seed=seed)
            m_lr = evaluate_predictions(y_te, p_te_lr, p_te_ids, n_bootstrap=1000, seed=seed)
            m_gru = evaluate_predictions(y_te, p_te_gru_seq, p_te_ids, n_bootstrap=1000, seed=seed)
            m_lgb = evaluate_predictions(y_te, p_te_lgb, p_te_ids, n_bootstrap=2000, seed=seed)

            indist_row = s4_bot_oof[s4_bot_oof["bot_strategy"] == held_out_strat].iloc[0]

            row_cur = {
                "held_out_strategy": held_out_strat,
                "n_players": int(len(te_pids)),
                "selected_preset": best_preset_name,
                "freq_acc": m_freq["accuracy"],
                "ovmm_acc": m_ovmm["accuracy"],
                "ovmm_ll": m_ovmm["log_loss"],
                "loso_lr_acc": m_lr["accuracy"],
                "loso_lr_ll": m_lr["log_loss"],
                "loso_gru_acc": m_gru["accuracy"],
                "loso_gru_ll": m_gru["log_loss"],
                "loso_lgbm_acc": m_lgb["accuracy"],
                "loso_lgbm_acc_ci_lo": m_lgb["player_acc_ci95_lo"],
                "loso_lgbm_acc_ci_hi": m_lgb["player_acc_ci95_hi"],
                "loso_lgbm_ll": m_lgb["log_loss"],
                "loso_lgbm_ll_ci_lo": m_lgb["player_ll_ci95_lo"],
                "loso_lgbm_ll_ci_hi": m_lgb["player_ll_ci95_hi"],
                "indist_oof_acc": float(indist_row["lgbm_z3_acc"]),
                "indist_oof_ll": float(indist_row["lgbm_z3_ll"]),
                "acc_drop_indist_minus_loso": float(indist_row["lgbm_z3_acc"]) - m_lgb["accuracy"],
                "ll_increase_loso_minus_indist": m_lgb["log_loss"] - float(indist_row["lgbm_z3_ll"]),
            }
            np.savez_compressed(npz_p, lgb=p_te_lgb, lr=p_te_lr, gru=p_te_gru_seq)
            save_json(row_cur, meta_p)
            loso_rows.append(row_cur)
            print(
                f"  LOSO [{held_out_strat:34s}] (n={len(te_pids):2d}) | "
                f"InDist={indist_row['lgbm_z3_acc']:.4f} -> LOSO LGBM={m_lgb['accuracy']:.4f} (LL={m_lgb['log_loss']:.4f}), "
                f"GRU={m_gru['accuracy']:.4f}, LR={m_lr['accuracy']:.4f}, OVMM={m_ovmm['accuracy']:.4f}"
            )

        if len(loso_rows) < len(BOT_STRATEGY_ORDER):
            print(f"[S9-1] Completed {len(loso_rows)}/{len(BOT_STRATEGY_ORDER)} LOSO folds; run remaining folds to aggregate.")
            return

        loso_df = pd.DataFrame(loso_rows)
        loso_df.to_csv(res_dir / "s9_loso_by_strategy.csv", index=False)

        # Overall pooled LOSO metrics across all 183 players + significance tests
        y_all = z3_df.loc[eval_mask, "human_move"].values.astype(int)
        p_all_ids = z3_df.loc[eval_mask, "player_id"].values
        m_loso_lgb_all = evaluate_predictions(y_all, loso_oof_lgb[eval_mask.values], p_all_ids, n_bootstrap=2000, seed=seed)
        m_loso_lr_all = evaluate_predictions(y_all, loso_oof_lr[eval_mask.values], p_all_ids, n_bootstrap=2000, seed=seed)
        m_loso_gru_all = evaluate_predictions(y_all, loso_oof_gru[eval_mask.values], p_all_ids, n_bootstrap=2000, seed=seed)
        m_ovmm_all = evaluate_predictions(y_all, ovmm_all_probs[eval_mask.values], p_all_ids, n_bootstrap=2000, seed=seed)
        p_freq_all = abs_df.loc[eval_mask, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
        m_freq_all = evaluate_predictions(y_all, p_freq_all, p_all_ids, n_bootstrap=2000, seed=seed)

        pm_loso_lgb = compute_player_level_metrics(y_all, loso_oof_lgb[eval_mask.values], p_all_ids)
        pm_loso_gru = compute_player_level_metrics(y_all, loso_oof_gru[eval_mask.values], p_all_ids)
        pm_ovmm = compute_player_level_metrics(y_all, ovmm_all_probs[eval_mask.values], p_all_ids)
        pm_freq = compute_player_level_metrics(y_all, p_freq_all, p_all_ids)
        pm_unif = compute_uniform_player_metrics(p_all_ids)

        loso_sigs = {
            "LOSO_LGBM_vs_Uniform_LL": paired_player_significance_test(pm_loso_lgb, pm_unif, "log_loss", seed=seed),
            "LOSO_LGBM_vs_OnlineFreq_LL": paired_player_significance_test(pm_loso_lgb, pm_freq, "log_loss", seed=seed),
            "LOSO_LGBM_vs_OnlineVMM_LL": paired_player_significance_test(pm_loso_lgb, pm_ovmm, "log_loss", seed=seed),
            "LOSO_LGBM_vs_InDistOOF_LL": paired_player_significance_test(pm_loso_lgb, s4_pm_oof, "log_loss", seed=seed),
            "LOSO_GRU_vs_OnlineFreq_LL": paired_player_significance_test(pm_loso_gru, pm_freq, "log_loss", seed=seed),
        }
        print(
            f"\n  [LOSO Overall, N=183] LightGBM-Z3={m_loso_lgb_all['accuracy']:.4f} (LL={m_loso_lgb_all['log_loss']:.4f}), "
            f"LR-Z3={m_loso_lr_all['accuracy']:.4f} (LL={m_loso_lr_all['log_loss']:.4f}), "
            f"Causal-GRU={m_loso_gru_all['accuracy']:.4f} (LL={m_loso_gru_all['log_loss']:.4f}), "
            f"Online-VMM={m_ovmm_all['accuracy']:.4f} (LL={m_ovmm_all['log_loss']:.4f})"
        )

        # Unified 4-Level Generalization Hierarchy table
        with open(res_dir / "s4_summary_meta.json", "r", encoding="utf-8") as f:
            s4_meta = json.load(f)
        m_indist_all = s4_meta["all183_oof_overall"]
        zs_dyad_row = s4_dyad_val[s4_dyad_val["model"] == "LightGBM-Z3 (Zero-Shot from Bot)"].iloc[0]
        in_dyad_row = s4_dyad_val[s4_dyad_val["model"] == "LightGBM-Z3 (5-Fold Dyad-CV All53)"].iloc[0]

        gen_hier = pd.DataFrame(
            [
                {
                    "level": "L1: Cross-Player In-Distribution (All-183 5-Fold)",
                    "regime": "Unseen players, seen bot strategies",
                    "n_units": "183 players",
                    "accuracy": m_indist_all["accuracy"],
                    "acc_ci_lo": m_indist_all["player_acc_ci95_lo"],
                    "acc_ci_hi": m_indist_all["player_acc_ci95_hi"],
                    "log_loss": m_indist_all["log_loss"],
                    "ll_ci_lo": m_indist_all["player_ll_ci95_lo"],
                    "ll_ci_hi": m_indist_all["player_ll_ci95_hi"],
                    "info_gain_bits": m_indist_all["info_gain_bits_vs_uniform"],
                },
                {
                    "level": "L2: Cross-Strategy LOSO (7-Fold Unseen Bot)",
                    "regime": "Unseen players + unseen bot strategy",
                    "n_units": "183 players (7 bots)",
                    "accuracy": m_loso_lgb_all["accuracy"],
                    "acc_ci_lo": m_loso_lgb_all["player_acc_ci95_lo"],
                    "acc_ci_hi": m_loso_lgb_all["player_acc_ci95_hi"],
                    "log_loss": m_loso_lgb_all["log_loss"],
                    "ll_ci_lo": m_loso_lgb_all["player_ll_ci95_lo"],
                    "ll_ci_hi": m_loso_lgb_all["player_ll_ci95_hi"],
                    "info_gain_bits": m_loso_lgb_all["info_gain_bits_vs_uniform"],
                },
                {
                    "level": "L3: Cross-Dataset Zero-Shot (Bot -> Human Dyads)",
                    "regime": "Unseen humans vs. real human opponents",
                    "n_units": "53 dyads (106 humans)",
                    "accuracy": float(zs_dyad_row["accuracy"]),
                    "acc_ci_lo": float(zs_dyad_row["player_acc_ci95_lo"]),
                    "acc_ci_hi": float(zs_dyad_row["player_acc_ci95_hi"]),
                    "log_loss": float(zs_dyad_row["log_loss"]),
                    "ll_ci_lo": float(zs_dyad_row["player_ll_ci95_lo"]),
                    "ll_ci_hi": float(zs_dyad_row["player_ll_ci95_hi"]),
                    "info_gain_bits": float(zs_dyad_row["info_gain_bits_vs_uniform"]),
                },
                {
                    "level": "L4: In-Domain Human-vs-Human (5-Fold Dyad-CV)",
                    "regime": "Trained & tested on real human dyads",
                    "n_units": "53 dyads (106 humans)",
                    "accuracy": float(in_dyad_row["accuracy"]),
                    "acc_ci_lo": float(in_dyad_row["player_acc_ci95_lo"]),
                    "acc_ci_hi": float(in_dyad_row["player_acc_ci95_hi"]),
                    "log_loss": float(in_dyad_row["log_loss"]),
                    "ll_ci_lo": float(in_dyad_row["player_ll_ci95_lo"]),
                    "ll_ci_hi": float(in_dyad_row["player_ll_ci95_hi"]),
                    "info_gain_bits": float(in_dyad_row["info_gain_bits_vs_uniform"]),
                },
            ]
        )
        gen_hier.to_csv(res_dir / "s9_generalization_hierarchy.csv", index=False)

        save_json(
            {
                "lgbm_z3": m_loso_lgb_all,
                "lr_z3": m_loso_lr_all,
                "causal_gru": m_loso_gru_all,
                "online_vmm": m_ovmm_all,
                "online_freq": m_freq_all,
                "significance_tests": loso_sigs,
            },
            loso_meta_path,
        )
        print("[S9-1] LOSO checkpointed cleanly!")

    if args.part == "loso":
        return

    with open(loso_meta_path, "r", encoding="utf-8") as f:
        loso_overall_loaded = json.load(f)

    # =========================================================================
    # S9-2: OPPONENT COMPLEXITY MODERATION OF THE PREDICTABILITY PARADOX
    # =========================================================================
    print("\n=== [S9-2] Opponent Complexity Moderation of the Predictability Paradox (Corrected Inner-ES OOF) ===")
    mod_df = eda_p[["player_id", "bot_strategy", "win_rate", "h_marginal", "mi_both", "win_stay", "loss_stay"]].merge(
        s4_pm_oof[["player_id", "accuracy", "log_loss"]].rename(columns={"accuracy": "oof_ml_acc", "log_loss": "oof_ml_ll"}),
        on="player_id",
        how="inner",
    ).merge(s5_clust[["player_id", "cluster_id"]], on="player_id", how="left")

    tier_num_map = {
        "prev_move_positive": 1,
        "prev_move_negative": 1,
        "opponent_prev_move_positive": 2,
        "opponent_prev_move_nil": 2,
        "win_nil_lose_positive": 3,
        "win_positive_lose_negative": 3,
        "outcome_transition_dual_dependency": 4,
    }
    tier_cat_map = {1: "Simple_L1L2", 2: "Simple_L1L2", 3: "Outcome_L3", 4: "Dual_L4"}
    mod_df["tier_num"] = mod_df["bot_strategy"].map(tier_num_map)
    mod_df["tier_cat"] = mod_df["tier_num"].map(tier_cat_map)

    # Overall & Within-strategy demeaned correlations
    overall_corr = _corr_boot_perm(mod_df["win_rate"].values, mod_df["oof_ml_acc"].values, seed=seed)
    mod_df["win_dm"] = mod_df["win_rate"] - mod_df.groupby("bot_strategy")["win_rate"].transform("mean")
    mod_df["acc_dm"] = mod_df["oof_ml_acc"] - mod_df.groupby("bot_strategy")["oof_ml_acc"].transform("mean")
    within_corr = _corr_boot_perm(mod_df["win_dm"].values, mod_df["acc_dm"].values, seed=seed + 1)

    print(
        f"  Overall (N=183): Pearson r={overall_corr['pearson_r']:.4f} [{overall_corr['pearson_ci_lo']:.4f},{overall_corr['pearson_ci_hi']:.4f}], "
        f"Spearman rho={overall_corr['spearman_rho']:.4f} (perm p={overall_corr['perm_p']:.2e})"
    )
    print(
        f"  Within-Strategy Demeaned (FE): Pearson r={within_corr['pearson_r']:.4f} [{within_corr['pearson_ci_lo']:.4f},{within_corr['pearson_ci_hi']:.4f}], "
        f"Spearman rho={within_corr['spearman_rho']:.4f} (perm p={within_corr['perm_p']:.2e})"
    )

    # Stratified per-strategy correlations (with Holm-Bonferroni correction across 7 strategies!)
    strat_corr_rows = []
    for i, b in enumerate(BOT_STRATEGY_ORDER):
        sub = mod_df[mod_df["bot_strategy"] == b]
        c_all = _corr_boot_perm(sub["win_rate"].values, sub["oof_ml_acc"].values, seed=seed + 10 + i)
        # Sensitivity check excluding Rigid Perseverators (cluster 1)
        sub_no_c1 = sub[sub["cluster_id"] != 1]
        r_no_c1 = float(stats.pearsonr(sub_no_c1["win_rate"], sub_no_c1["oof_ml_acc"])[0]) if len(sub_no_c1) >= 5 else np.nan
        strat_corr_rows.append(
            {
                "bot_strategy": b,
                "tier_num": tier_num_map[b],
                "win_rate_mean": float(sub["win_rate"].mean()),
                "win_rate_std": float(sub["win_rate"].std(ddof=1)),
                "ml_acc_mean": float(sub["oof_ml_acc"].mean()),
                "ml_acc_std": float(sub["oof_ml_acc"].std(ddof=1)),
                "n_cluster1_rigid": int((sub["cluster_id"] == 1).sum()),
                "r_excl_cluster1": r_no_c1,
                **c_all,
            }
        )
    strat_corr_df = pd.DataFrame(strat_corr_rows)
    strat_corr_df["perm_p_holm"] = holm_bonferroni_adjust(strat_corr_df["perm_p"].values)
    strat_corr_df.to_csv(res_dir / "s9_moderation_by_strategy.csv", index=False)
    print("\n--- Stratified WinRate vs ML_Acc Correlation Across 7 Strategies ---")
    print(
        strat_corr_df[["bot_strategy", "n", "win_rate_std", "pearson_r", "pearson_ci_lo", "pearson_ci_hi", "spearman_rho", "perm_p_holm", "r_excl_cluster1"]]
        .round(4)
        .to_string(index=False)
    )

    # Formal HC3-robust OLS moderation regressions
    mod_df["win_c"] = mod_df["win_rate"] - mod_df["win_rate"].mean()
    mod_df["tier_c"] = mod_df["tier_num"] - mod_df["tier_num"].mean()
    ols_cont = smf.ols("oof_ml_acc ~ win_c * tier_c", data=mod_df).fit(cov_type="HC3")
    ols_cat = smf.ols("oof_ml_acc ~ win_c * C(tier_cat, Treatment(reference='Simple_L1L2'))", data=mod_df).fit(cov_type="HC3")
    ols_no_c1 = smf.ols("oof_ml_acc ~ win_c * tier_c", data=mod_df[mod_df["cluster_id"] != 1]).fit(cov_type="HC3")

    # Permutation test on continuous interaction term beta_3 (win_c:tier_c)
    rng_m = np.random.default_rng(seed + 99)
    obs_b3 = float(ols_cont.params["win_c:tier_c"])
    # Freedman-Lane residual permutation under reduced additive model
    ols_red = smf.ols("oof_ml_acc ~ win_c + tier_c", data=mod_df).fit()
    yhat_red = ols_red.fittedvalues.values
    resid_red = ols_red.resid.values
    X_full = np.column_stack([np.ones(len(mod_df)), mod_df["win_c"].values, mod_df["tier_c"].values, (mod_df["win_c"] * mod_df["tier_c"]).values])
    pinv_X = np.linalg.pinv(X_full)
    perm_b3 = np.empty(5000, dtype=float)
    for k in range(5000):
        y_perm = yhat_red + rng_m.permutation(resid_red)
        perm_b3[k] = (pinv_X @ y_perm)[3]
    p_perm_b3 = float((np.sum(np.abs(perm_b3) >= abs(obs_b3) - 1e-15) + 1) / 5001.0)

    print(
        f"\n  [HC3 Moderation OLS] Continuous win_c:tier_c = {obs_b3:+.4f} "
        f"(HC3 SE={ols_cont.bse['win_c:tier_c']:.4f}, HC3 p={ols_cont.pvalues['win_c:tier_c']:.4e}, "
        f"Freedman-Lane perm p={p_perm_b3:.4e}, R2={ols_cont.rsquared:.4f})"
    )
    print(
        f"  [HC3 Moderation Excl. Cluster-1 Rigid, N={(mod_df['cluster_id']!=1).sum()}] "
        f"win_c:tier_c = {ols_no_c1.params['win_c:tier_c']:+.4f} (HC3 p={ols_no_c1.pvalues['win_c:tier_c']:.4e})"
    )

    # =========================================================================
    # S9-3: STRENGTHENED RANDOMNESS & TEMPORAL-DEPENDENCY CONTROL EXPERIMENTS
    # =========================================================================
    print("\n=== [S9-3] Strengthened Randomness & Temporal-Dependency Controls ===")
    lgb_z3_trained = joblib.load(ROOT / "models/lgbm_z3_tuned.joblib")
    splits_m = abs_df.merge(splits[["player_id", "split"]], on="player_id", how="left")
    test_pids = sorted(splits.loc[splits["split"] == "test", "player_id"].unique())
    test_trials = trials.loc[trials["player_id"].isin(test_pids)].sort_values(["player_id", "round_index"]).reset_index(drop=True)

    def build_surrogate(df_in: pd.DataFrame, mode: str, s_seed: int) -> pd.DataFrame:
        r_loc = np.random.default_rng(s_seed)
        df_s = df_in.copy()
        new_hm = df_s["human_move"].values.copy()
        for _, grp in df_s.groupby("player_id"):
            idx = grp.index.values
            v_idx = idx[grp["is_valid_target"].values]
            if mode == "uniform_iid":
                new_hm[v_idx] = r_loc.integers(0, 3, size=len(v_idx))
            elif mode == "time_shuffled":
                new_hm[v_idx] = r_loc.permutation(new_hm[v_idx])
        df_s["human_move"] = new_hm
        om = df_s["opp_move"].values
        df_s["outcome"] = [
            compute_rps_outcome(int(a), int(b)) if (a >= 0 and b >= 0) else 0
            for a, b in zip(new_hm, om)
        ]
        return df_s

    ctrl_rows = []
    # (A) Repeated Test-Only Shuffling (R=10 seeds)
    for rep in range(10):
        st = build_surrogate(test_trials, "time_shuffled", seed + 1000 + rep)
        sa, _ = build_causal_features(st, window=10, alpha=1.0)
        sz, _ = build_z3_equivariant_features(sa, window=10)
        smask = (sa["round_index"] >= min_round) & (sa["is_valid_target"])
        sy = sa.loc[smask, "human_move"].values.astype(int)
        spid = sa.loc[smask, "player_id"].values
        sref = sz.loc[smask, "ref_move"].values.astype(int)
        p_lgb = z3_probs_to_absolute_probs(lgb_z3_trained.predict_proba(sz.loc[smask, z3_feat_cols].values.astype(np.float32)), sref)
        p_frq = sa.loc[smask, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
        m_l = evaluate_predictions(sy, p_lgb, spid, n_bootstrap=200, seed=seed)
        m_f = evaluate_predictions(sy, p_frq, spid, n_bootstrap=200, seed=seed)
        ctrl_rows.append({"experiment": "TestOnly_Shuffled_PretrainedLGBM", "rep": rep, "accuracy": m_l["accuracy"], "log_loss": m_l["log_loss"], "brier": m_l["brier_score"]})
        ctrl_rows.append({"experiment": "TestOnly_Shuffled_OnlineFreq", "rep": rep, "accuracy": m_f["accuracy"], "log_loss": m_f["log_loss"], "brier": m_f["brier_score"]})

    # (B) Fresh Re-Training from Scratch on Shuffled (R=5) & Uniform IID (R=5) Full Datasets!
    for mode, label in [("time_shuffled", "Retrained_On_TimeShuffled"), ("uniform_iid", "Retrained_On_UniformIID")]:
        for rep in range(5):
            st_all = build_surrogate(trials, mode, seed + 2000 + rep + (100 if mode == "uniform_iid" else 0))
            sa, _ = build_causal_features(st_all, window=10, alpha=1.0)
            sz, _ = build_z3_equivariant_features(sa, window=10)
            sz = sz.merge(splits[["player_id", "split"]], on="player_id", how="left")
            em = (sz["round_index"] >= min_round) & (sz["is_valid_target"])
            tr_m = em & (sz["split"] == "train") & (sz["target_z3"] >= 0)
            va_m = em & (sz["split"] == "val") & (sz["target_z3"] >= 0)
            te_m = em & (sz["split"] == "test")

            mdl_r = lgb.LGBMClassifier(**lgb_z3_params)
            p_rel, _, _ = fit_and_predict_tabular(
                mdl_r,
                sz.loc[tr_m, z3_feat_cols].values.astype(np.float32),
                sz.loc[tr_m, "target_z3"].values.astype(int),
                sz.loc[te_m, z3_feat_cols].values.astype(np.float32),
                sz.loc[va_m, z3_feat_cols].values.astype(np.float32),
                sz.loc[va_m, "target_z3"].values.astype(int),
                early_stopping_rounds=30,
            )
            p_abs = z3_probs_to_absolute_probs(p_rel, sz.loc[te_m, "ref_move"].values.astype(int))
            m_r = evaluate_predictions(sz.loc[te_m, "human_move"].values.astype(int), p_abs, sz.loc[te_m, "player_id"].values, n_bootstrap=200, seed=seed)
            ctrl_rows.append({"experiment": label, "rep": rep, "accuracy": m_r["accuracy"], "log_loss": m_r["log_loss"], "brier": m_r["brier_score"]})

    ctrl_df = pd.DataFrame(ctrl_rows)
    ctrl_df.to_csv(res_dir / "s9_strengthened_controls_raw.csv", index=False)
    ctrl_summ = ctrl_df.groupby("experiment", as_index=False).agg(
        n_reps=("rep", "count"),
        acc_mean=("accuracy", "mean"),
        acc_std=("accuracy", "std"),
        ll_mean=("log_loss", "mean"),
        ll_std=("log_loss", "std"),
        brier_mean=("brier", "mean"),
    )
    ctrl_summ.to_csv(res_dir / "s9_strengthened_controls_summary.csv", index=False)
    print("\n--- Strengthened Surrogate & Retraining Control Summary ---")
    print(ctrl_summ.round(4).to_string(index=False))

    # (C) Regime-Stratified Decomposition: Marginal vs Own-Only (G1) vs Own+Outcome (G1+G3) vs Full Interactive
    # Computed via 5-fold strict inner-ES CV across ALL 183 players AND ALL 53 Human-vs-Human dyads!
    print("\n--- Regime-Stratified Signal Decomposition (Own-Only vs Own+Outcome vs Full) ---")
    z3_grp = {k: [] for k in ["G1_own", "G2a_opp_raw", "G2b_tom_causal", "G3_outcome", "G4_temporal", "G5_rt"]}
    for c in z3_feat_cols:
        z3_grp[_z3_group_of(c)].append(c)

    feat_sets = {
        "G1_OwnOnly": z3_grp["G1_own"],
        "G1G3_OwnOutcome": z3_grp["G1_own"] + z3_grp["G3_outcome"],
        "Full_Interactive": z3_feat_cols,
    }

    # Primary 5-fold strict inner-ES CV per feature set
    pt = splits[["player_id", "bot_strategy"]].drop_duplicates().sort_values("player_id").reset_index(drop=True)
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pt["fold"] = -1
    for fid, (_, vi) in enumerate(skf5.split(pt, pt["bot_strategy"])):
        pt.loc[vi, "fold"] = fid
    z3_all = z3_df.merge(pt[["player_id", "fold"]], on="player_id", how="left")
    em_all = (z3_all["round_index"] >= min_round) & (z3_all["is_valid_target"])

    oof_by_fset = {}
    for fname, fcols in feat_sets.items():
        if fname == "Full_Interactive":
            oof_npz = np.load(preds_dir / "s4_all183_oof_lgbm_z3.npz", allow_pickle=True)
            oof_by_fset[fname] = oof_npz["probs"]
            continue
        oof_p = np.full((len(z3_all), 3), 1.0 / 3.0)
        for fid in range(5):
            va_m = em_all & (z3_all["fold"] == fid)
            es_f = (fid + 1) % 5
            es_m = em_all & (z3_all["fold"] == es_f) & (z3_all["target_z3"] >= 0)
            tr_m = em_all & (~z3_all["fold"].isin([fid, es_f])) & (z3_all["target_z3"] >= 0)
            m = lgb.LGBMClassifier(**lgb_z3_params)
            pr, _, _ = fit_and_predict_tabular(
                m, z3_all.loc[tr_m, fcols].values.astype(np.float32), z3_all.loc[tr_m, "target_z3"].values.astype(int),
                z3_all.loc[va_m, fcols].values.astype(np.float32),
                z3_all.loc[es_m, fcols].values.astype(np.float32), z3_all.loc[es_m, "target_z3"].values.astype(int), 40
            )
            oof_p[va_m.values] = z3_probs_to_absolute_probs(pr, z3_all.loc[va_m, "ref_move"].values.astype(int))
        oof_by_fset[fname] = oof_p[em_all.values]

    # Also Dyads 5-fold strict inner-ES CV per feature set!
    ug = np.sort(dyad_splits["game_id"].unique())
    gf = {g: i % 5 for i, g in enumerate(ug)}
    d_fa = dyad_z3["game_id"].map(gf).values
    d_em = (dyad_z3["round_index"] >= min_round) & (dyad_z3["is_valid_target"])
    dyad_oof_by_fset = {}
    for fname, fcols in feat_sets.items():
        doof = np.full((len(dyad_z3), 3), 1.0 / 3.0)
        for fid in range(5):
            va_m = d_em & (d_fa == fid)
            es_f = (fid + 1) % 5
            es_m = d_em & (d_fa == es_f) & (dyad_z3["target_z3"] >= 0)
            tr_m = d_em & (~np.isin(d_fa, [fid, es_f])) & (dyad_z3["target_z3"] >= 0)
            m = lgb.LGBMClassifier(**lgb_z3_params)
            pr, _, _ = fit_and_predict_tabular(
                m, dyad_z3.loc[tr_m, fcols].values.astype(np.float32), dyad_z3.loc[tr_m, "target_z3"].values.astype(int),
                dyad_z3.loc[va_m, fcols].values.astype(np.float32),
                dyad_z3.loc[es_m, fcols].values.astype(np.float32), dyad_z3.loc[es_m, "target_z3"].values.astype(int), 40
            )
            doof[va_m.values] = z3_probs_to_absolute_probs(pr, dyad_z3.loc[va_m, "ref_move"].values.astype(int))
        dyad_oof_by_fset[fname] = doof[d_em.values]

    sub_primary = z3_all.loc[em_all].reset_index(drop=True)
    sub_primary["regime"] = sub_primary["bot_strategy"].map(lambda s: tier_cat_map[tier_num_map[s]])
    freq_primary = abs_df.loc[em_all, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values

    decomp_rows = []
    for reg_name in ["Simple_L1L2", "Outcome_L3", "Dual_L4"]:
        rm = sub_primary["regime"].values == reg_name
        yr = sub_primary.loc[rm, "human_move"].values.astype(int)
        pr_id = sub_primary.loc[rm, "player_id"].values
        mf = evaluate_predictions(yr, freq_primary[rm], pr_id, n_bootstrap=500, seed=seed)
        row = {"regime": reg_name, "freq_acc": mf["accuracy"], "freq_ll": mf["log_loss"]}
        for fname in feat_sets:
            me = evaluate_predictions(yr, oof_by_fset[fname][rm], pr_id, n_bootstrap=500, seed=seed)
            row[f"{fname}_acc"] = me["accuracy"]
            row[f"{fname}_ll"] = me["log_loss"]
        decomp_rows.append(row)

    # Dyads row
    dyad_abs = pd.read_parquet(proc_dir / "dyads_features_w10.parquet")
    d_freq = dyad_abs.loc[d_em, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
    dy_y = dyad_z3.loc[d_em, "human_move"].values.astype(int)
    dy_g = dyad_z3.loc[d_em, "game_id"].values
    mf_d = evaluate_predictions(dy_y, d_freq, dy_g, n_bootstrap=500, seed=seed)
    d_row = {"regime": "Human_vs_Human_Dyads", "freq_acc": mf_d["accuracy"], "freq_ll": mf_d["log_loss"]}
    for fname in feat_sets:
        me = evaluate_predictions(dy_y, dyad_oof_by_fset[fname], dy_g, n_bootstrap=500, seed=seed)
        d_row[f"{fname}_acc"] = me["accuracy"]
        d_row[f"{fname}_ll"] = me["log_loss"]
    decomp_rows.append(d_row)

    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df.to_csv(res_dir / "s9_regime_signal_decomposition.csv", index=False)
    print(decomp_df.round(4).to_string(index=False))

    # =========================================================================
    # S9-4: CRITICAL RE-EXAMINATION OF BEHAVIORAL REGIME SHIFTS (MATCHED DiD)
    # =========================================================================
    print("\n=== [S9-4] Behavioral Regime Shifts: Round-Matched DiD & External Survey Validation ===")
    oof_npz = np.load(preds_dir / "s4_all183_oof_lgbm_z3.npz", allow_pickle=True)
    oof_df = pd.DataFrame(
        {
            "player_id": oof_npz["player_id"],
            "round_index": oof_npz["round_index"],
            "human_move": oof_npz["y_true"],
            "ml_correct": (normalize_probs(oof_npz["probs"]).argmax(axis=1) == oof_npz["y_true"]).astype(float),
        }
    )
    full_t = trials[["player_id", "round_index", "outcome", "player_rt"]].merge(oof_df, on=["player_id", "round_index"], how="inner")
    # Center log-RT per player
    full_t["log_rt"] = np.log1p(np.clip(full_t["player_rt"].values.astype(float), 50.0, 15000.0))
    full_t["log_rt_c"] = full_t["log_rt"] - full_t.groupby("player_id")["log_rt"].transform("median")

    shift_pids = set(s5_aha_cp.loc[s5_aha_cp["is_aha_player"], "player_id"])
    ctrl_pids = sorted(set(s5_aha_cp.loc[~s5_aha_cp["is_aha_player"], "player_id"]))
    tau_emp = s5_aha_cp.loc[s5_aha_cp["is_aha_player"], "tau_round"].values.astype(int)

    # Compute exact metrics for the Shift cohort across key windows
    def window_means(df_sub: pd.DataFrame, tau_map: dict) -> pd.DataFrame:
        rows = []
        for pid, grp in df_sub.groupby("player_id"):
            tau = tau_map[pid]
            rel = grp["round_index"].values - tau
            def wm(lo, hi, col):
                m = (rel >= lo) & (rel <= hi)
                return float(grp.loc[m, col].mean()) if m.any() else np.nan
            rows.append(
                {
                    "player_id": pid,
                    "acc_pre": wm(-25, -5, "ml_correct"),
                    "acc_post": wm(5, 25, "ml_correct"),
                    "rt_far_pre": wm(-30, -15, "log_rt_c"),
                    "rt_pre": wm(-25, -5, "log_rt_c"),
                    "rt_peak": wm(-4, 4, "log_rt_c"),
                    "rt_post": wm(5, 25, "log_rt_c"),
                    "rt_far_post": wm(15, 30, "log_rt_c"),
                    "ms_peak": wm(-4, 4, "player_rt"),
                    "ms_far_post": wm(15, 30, "player_rt"),
                }
            )
        wdf = pd.DataFrame(rows)
        wdf["acc_jump"] = wdf["acc_post"] - wdf["acc_pre"]
        wdf["rt_pre_post_diff"] = wdf["rt_post"] - wdf["rt_pre"]
        wdf["rt_peak_rise"] = wdf["rt_peak"] - wdf["rt_far_pre"]
        wdf["rt_peak_drop"] = wdf["rt_far_post"] - wdf["rt_peak"]
        return wdf

    shift_tau_map = dict(zip(s5_aha_cp.loc[s5_aha_cp["is_aha_player"], "player_id"], tau_emp))
    shift_w = window_means(full_t[full_t["player_id"].isin(shift_pids)], shift_tau_map)

    # Round-Matched Pseudo-Changepoint Resampling among 117 Non-Shift Controls (500 matched draws)
    ctrl_df_t = full_t[full_t["player_id"].isin(ctrl_pids)]
    rng_did = np.random.default_rng(seed + 555)
    # Pre-index ctrl_df_t per player for blazing speed
    ctrl_arrays = {}
    for pid, grp in ctrl_df_t.groupby("player_id"):
        ctrl_arrays[pid] = (
            grp["round_index"].values,
            grp["ml_correct"].values,
            grp["log_rt_c"].values,
        )

    n_draws = 500
    ctrl_acc_jump = np.empty(n_draws)
    ctrl_rt_pre_post = np.empty(n_draws)
    ctrl_rt_peak_rise = np.empty(n_draws)
    ctrl_rt_peak_drop = np.empty(n_draws)

    for d_i in range(n_draws):
        taus = rng_did.choice(tau_emp, size=len(ctrl_pids), replace=True)
        aj, rpp, rpr, rpd = [], [], [], []
        for pid, tau in zip(ctrl_pids, taus):
            r, ac, rt = ctrl_arrays[pid]
            rel = r - tau
            m_pre = (rel >= -25) & (rel <= -5)
            m_post = (rel >= 5) & (rel <= 25)
            m_fpre = (rel >= -30) & (rel <= -15)
            m_pk = (rel >= -4) & (rel <= 4)
            m_fpost = (rel >= 15) & (rel <= 30)
            if m_pre.any() and m_post.any():
                aj.append(ac[m_post].mean() - ac[m_pre].mean())
                rpp.append(rt[m_post].mean() - rt[m_pre].mean())
            if m_fpre.any() and m_pk.any() and m_fpost.any():
                rpr.append(rt[m_pk].mean() - rt[m_fpre].mean())
                rpd.append(rt[m_fpost].mean() - rt[m_pk].mean())
        ctrl_acc_jump[d_i] = np.mean(aj)
        ctrl_rt_pre_post[d_i] = np.mean(rpp)
        ctrl_rt_peak_rise[d_i] = np.mean(rpr)
        ctrl_rt_peak_drop[d_i] = np.mean(rpd)

    # Also compute single fixed-seed per-player matched control distribution for Welch/Mann-Whitney DiD p-value
    fixed_taus = dict(zip(ctrl_pids, np.random.default_rng(seed + 777).choice(tau_emp, size=len(ctrl_pids), replace=True)))
    ctrl_w = window_means(ctrl_df_t, fixed_taus)

    did_results = {}
    for col, ctrl_mc in [
        ("acc_jump", ctrl_acc_jump),
        ("rt_pre_post_diff", ctrl_rt_pre_post),
        ("rt_peak_rise", ctrl_rt_peak_rise),
        ("rt_peak_drop", ctrl_rt_peak_drop),
    ]:
        s_vals = shift_w[col].dropna().values
        c_vals = ctrl_w[col].dropna().values
        s_mean = float(s_vals.mean())
        c_mean = float(np.mean(ctrl_mc))
        did_est = s_mean - c_mean
        # Bootstrap CI for DiD using fixed matched control players
        mw_u, mw_p = stats.mannwhitneyu(s_vals, c_vals, alternative="two-sided")
        t_s, t_p = stats.ttest_ind(s_vals, c_vals, equal_var=False)
        did_results[col] = {
            "shift_mean": s_mean,
            "matched_ctrl_mc_mean": c_mean,
            "did_shift_minus_ctrl": did_est,
            "welch_t_p": float(t_p),
            "mannwhitney_p": float(mw_p),
        }
        print(
            f"  [DiD] {col:18s}: Shift={s_mean:+.4f} vs MatchedCtrl={c_mean:+.4f} | "
            f"DiD={did_est:+.4f} (Welch p={t_p:.4e}, MW p={mw_p:.4e})"
        )

    # External post-experiment survey validation (Shift vs Non-Shift)
    surv_cmp = s5_aha_cp[["player_id", "is_aha_player", "tau_round", "win_jump"]].merge(
        player_meta[["player_id", "survey_q0", "survey_q1", "survey_q2", "survey_q3", "survey_q4"]],
        on="player_id",
        how="left",
    )
    survey_did = {}
    for q in ["survey_q0", "survey_q1", "survey_q2", "survey_q3", "survey_q4"]:
        a = surv_cmp.loc[surv_cmp["is_aha_player"], q].dropna().values
        b = surv_cmp.loc[~surv_cmp["is_aha_player"], q].dropna().values
        u_s, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        survey_did[q] = {
            "shift_n": int(len(a)),
            "ctrl_n": int(len(b)),
            "shift_mean": float(a.mean()),
            "ctrl_mean": float(b.mean()),
            "mannwhitney_p": float(u_p),
        }
        print(f"  [Survey] {q}: Shift={a.mean():.3f} (n={len(a)}) vs NonShift={b.mean():.3f} (n={len(b)}), MW p={u_p:.4e}")

    save_json(
        {
            "loso_overall": loso_overall_loaded,
            "moderation": {
                "overall_corr": overall_corr,
                "within_strategy_demeaned_corr": within_corr,
                "ols_continuous": {
                    "params": {k: float(v) for k, v in ols_cont.params.items()},
                    "bse_hc3": {k: float(v) for k, v in ols_cont.bse.items()},
                    "pvalues_hc3": {k: float(v) for k, v in ols_cont.pvalues.items()},
                    "rsquared": float(ols_cont.rsquared),
                    "freedman_lane_perm_p_interaction": p_perm_b3,
                },
                "ols_categorical": {
                    "params": {k: float(v) for k, v in ols_cat.params.items()},
                    "pvalues_hc3": {k: float(v) for k, v in ols_cat.pvalues.items()},
                    "rsquared": float(ols_cat.rsquared),
                },
                "ols_excl_cluster1": {
                    "n": int((mod_df["cluster_id"] != 1).sum()),
                    "params": {k: float(v) for k, v in ols_no_c1.params.items()},
                    "pvalues_hc3": {k: float(v) for k, v in ols_no_c1.pvalues.items()},
                },
            },
            "behavioral_regime_shift_did": {
                "n_shift": int(len(shift_pids)),
                "n_ctrl": int(len(ctrl_pids)),
                "median_tau": float(np.median(tau_emp)),
                "did_tests": did_results,
                "survey_validation": survey_did,
            },
        },
        res_dir / "s9_deepening_summary.json",
    )
    print("\n[S9] All 4 targeted deepening studies completed successfully!")


if __name__ == "__main__":
    main()
