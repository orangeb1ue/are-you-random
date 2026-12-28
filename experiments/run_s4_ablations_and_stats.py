"""Stage S4: Comprehensive Ablations, Null Controls, Window Sweep, All-183 CV, Stats Tests, and H-vs-H External Validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

from src.baselines import (
    OnlineIndividualVMM,
    PlayerOnlineFreqBaseline,
    UniformBaseline,
    VariableOrderMarkovModel,
    WSLSRuleBaseline,
)
from src.data_loader import BOT_STRATEGY_ORDER, save_json
from src.deep_models import (
    CausalRNNModel,
    CausalTransformerModel,
    build_trajectory_tensors,
    train_sequence_model,
)
from src.features import (
    build_causal_features,
    build_z3_equivariant_features,
    z3_probs_to_absolute_probs,
)
from src.metrics import (
    compute_player_level_metrics,
    compute_uniform_player_metrics,
    evaluate_predictions,
    evaluate_uniform_theoretical,
    holm_bonferroni_adjust,
    paired_player_significance_test,
)
from src.traditional_ml import fit_and_predict_tabular


def build_lag_only_z3_columns(z3_df: pd.DataFrame, max_lag: int) -> list[str]:
    """Select ONLY pure short-term lag features up to `max_lag` (no cumulative running counters)."""
    cols = []
    for c in z3_df.columns:
        for lag in range(1, max_lag + 1):
            if (
                c.startswith(f"z3_g1_own_lag{lag}_")
                or c.startswith(f"z3_g2_opp_lag{lag}_")
                or c.startswith(f"g1_own_tr_lag{lag}_")
                or c.startswith(f"g2_opp_tr_lag{lag}_")
                or c.startswith(f"g2_cross_tr_lag{lag}_")
                or c.startswith(f"g3_oc_lag{lag}_")
            ):
                cols.append(c)
                break
    return sorted(set(cols))


def nested_oof(frame, features, seed, n_jobs):
    """Hold out a player fold before choosing both tree capacity and stopping time.

    The three capacity settings are fixed in advance. No S3 parameters, predictions
    or split labels enter this comparison. Each player is scored exactly once.
    """
    folds = frame["all183_fold"].to_numpy()
    if set(folds) != set(range(5)) or frame.groupby("player_id")["all183_fold"].nunique().max() != 1:
        raise ValueError("Expected five disjoint player folds")
    X = frame[features].to_numpy(dtype=np.float32)
    y = frame["target_z3"].to_numpy(dtype=int)
    ref = frame["ref_move"].to_numpy(dtype=int)
    probs = np.zeros((len(y), 3))
    rows = []
    for outer in range(5):
        inner = (outer + 1) % 5
        test = folds == outer
        valid = (folds == inner) & (y >= 0)
        train = (folds != inner) & ~test & (y >= 0)
        candidates = []
        for leaves in (7, 15, 31):
            model = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=600, learning_rate=0.04,
                num_leaves=leaves, min_child_samples=50, colsample_bytree=0.7,
                reg_lambda=2.0, n_jobs=n_jobs, verbose=-1, random_state=seed + outer,
            )
            p, _, _ = fit_and_predict_tabular(
                model, X[train], y[train], X[valid], X[valid], y[valid], early_stopping_rounds=40)
            loss = -np.log(np.clip(p[np.arange(len(p)), y[valid]], 1e-12, 1)).mean()
            candidates.append((loss, leaves, model))
        loss, leaves, best = min(candidates, key=lambda item: item[0])
        probs[test] = z3_probs_to_absolute_probs(best.predict_proba(X[test]), ref[test])
        rows.append(dict(outer_fold=outer, inner_fold=inner, num_leaves=leaves,
                         best_iteration=best.best_iteration_, inner_log_loss=float(loss),
                         n_players=frame.loc[test, "player_id"].nunique(), n_samples=int(test.sum())))
    return probs, pd.DataFrame(rows)


def main() -> None:
    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["random_seed"]
    n_jobs = cfg["training"]["n_jobs"]
    min_round = cfg["splits"]["primary_eval_min_round"]
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    models_dir = ROOT / "models"

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")

    dyad_trials = pd.read_parquet(proc_dir / "dyads_trials.parquet")
    dyad_abs = pd.read_parquet(proc_dir / "dyads_features_w10.parquet")
    dyad_z3 = pd.read_parquet(proc_dir / "dyads_features_z3_w10.parquet")
    dyad_splits = pd.read_csv(proc_dir / "dyads_splits.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)
    with open(res_dir / "s3_tuning_and_ensemble_meta.json", "r", encoding="utf-8") as f:
        s3_meta = json.load(f)

    abs_groups = s1_meta["feature_groups"]
    z3_feat_cols = s1_meta["z3_feature_names"]
    lgb_z3_params = dict(s3_meta["best_hyperparams"]["LightGBM_Z3"])

    abs_df = abs_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")

    eval_mask = (abs_df["round_index"] >= min_round) & (abs_df["is_valid_target"])
    tr_mask = eval_mask & (abs_df["split"] == "train")
    va_mask = eval_mask & (abs_df["split"] == "val")
    te_mask = eval_mask & (abs_df["split"] == "test")
    tr_z3_mask = tr_mask & (z3_df["target_z3"] >= 0)
    va_z3_mask = va_mask & (z3_df["target_z3"] >= 0)

    y_te = abs_df.loc[te_mask, "human_move"].values.astype(int)
    p_te_ids = abs_df.loc[te_mask, "player_id"].values
    ref_te = z3_df.loc[te_mask, "ref_move"].values.astype(int)
    bot_te = abs_df.loc[te_mask, "bot_strategy"].values

    # =========================================================================
    # 1. SYNTHETIC NULL CONTROLS (UNIFORM IID & WITHIN-PLAYER TIME-SHUFFLED)
    # =========================================================================
    print("=== [S4-1] Running Synthetic Null-Control Experiments ===")
    lgb_z3_model = joblib.load(models_dir / "lgbm_z3_tuned.joblib")
    rng = np.random.default_rng(seed)

    test_pids = sorted(splits.loc[splits["split"] == "test", "player_id"].unique())
    test_trials = trials.loc[trials["player_id"].isin(test_pids)].copy().sort_values(["player_id", "round_index"]).reset_index(drop=True)

    # Control A: Uniform IID random human moves (keep opponent moves, recompute outcomes causally!)
    from src.data_loader import compute_rps_outcome

    def make_surrogate_trials(mode: str) -> pd.DataFrame:
        df_s = test_trials.copy()
        new_hm = df_s["human_move"].values.copy()
        for pid, grp in df_s.groupby("player_id"):
            idx = grp.index.values
            valid_idx = idx[grp["is_valid_target"].values]
            if mode == "uniform_iid":
                new_hm[valid_idx] = rng.integers(0, 3, size=len(valid_idx))
            elif mode == "time_shuffled":
                # Preserve exact per-player marginal R/P/S counts, destroy temporal order!
                new_hm[valid_idx] = rng.permutation(new_hm[valid_idx])
        df_s["human_move"] = new_hm
        # Recompute outcomes consistent with surrogate human_move vs opp_move
        om = df_s["opp_move"].values
        new_oc = np.where(
            (new_hm >= 0) & (om >= 0),
            [compute_rps_outcome(int(a), int(b)) if (a >= 0 and b >= 0) else 0 for a, b in zip(new_hm, om)],
            0,
        )
        df_s["outcome"] = new_oc
        return df_s

    null_rows = []
    # Real test performance
    X_te_z3 = z3_df.loc[te_mask, z3_feat_cols].values.astype(np.float32)
    p_real_lgb = z3_probs_to_absolute_probs(lgb_z3_model.predict_proba(X_te_z3), ref_te)
    p_real_freq = abs_df.loc[te_mask, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
    for tag, probs in [("Real Human | Online Freq", p_real_freq), ("Real Human | LightGBM-Z3", p_real_lgb)]:
        m = evaluate_predictions(y_te, probs, p_te_ids, n_bootstrap=2000, seed=seed)
        null_rows.append({"condition": tag, **m})

    for mode, label in [("time_shuffled", "Time-Shuffled Surrogate"), ("uniform_iid", "Uniform IID Synthetic")]:
        surr_trials = make_surrogate_trials(mode)
        surr_abs, _ = build_causal_features(surr_trials, window=10, alpha=1.0)
        surr_z3, _ = build_z3_equivariant_features(surr_abs, window=10)
        s_mask = (surr_abs["round_index"] >= min_round) & (surr_abs["is_valid_target"])
        sy = surr_abs.loc[s_mask, "human_move"].values.astype(int)
        spid = surr_abs.loc[s_mask, "player_id"].values
        sref = surr_z3.loc[s_mask, "ref_move"].values.astype(int)

        p_freq_s = surr_abs.loc[s_mask, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
        p_lgb_s = z3_probs_to_absolute_probs(
            lgb_z3_model.predict_proba(surr_z3.loc[s_mask, z3_feat_cols].values.astype(np.float32)), sref
        )
        for sub_name, probs in [(f"{label} | Online Freq", p_freq_s), (f"{label} | LightGBM-Z3", p_lgb_s)]:
            m = evaluate_predictions(sy, probs, spid, n_bootstrap=2000, seed=seed)
            null_rows.append({"condition": sub_name, **m})

    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(res_dir / "s4_null_controls.csv", index=False)
    print(null_df[["condition", "accuracy", "log_loss", "brier_score", "info_gain_bits_vs_uniform"]].round(4).to_string(index=False))

    # =========================================================================
    # 2. MEMORY HORIZON / WINDOW LENGTH SWEEP (W = 1, 2, 3, 5, 8, 12, 20)
    #    Evaluated on identical fixed subset round_index >= 21
    # =========================================================================
    print("\n=== [S4-2] Running Memory Window Length Sweep (rounds >= 21) ===")
    abs_w20, _ = build_causal_features(trials, window=20, alpha=1.0)
    z3_w20, _ = build_z3_equivariant_features(abs_w20, window=20)
    z3_w20 = z3_w20.merge(splits[["player_id", "split"]], on="player_id", how="left")

    w_eval_mask = (z3_w20["round_index"] >= 21) & (z3_w20["is_valid_target"])
    w_tr = w_eval_mask & (z3_w20["split"] == "train") & (z3_w20["target_z3"] >= 0)
    w_va = w_eval_mask & (z3_w20["split"] == "val") & (z3_w20["target_z3"] >= 0)
    w_te = w_eval_mask & (z3_w20["split"] == "test")

    y_tr_w = z3_w20.loc[w_tr, "target_z3"].values.astype(int)
    y_va_w = z3_w20.loc[w_va, "target_z3"].values.astype(int)
    y_te_w_abs = z3_w20.loc[w_te, "human_move"].values.astype(int)
    p_te_w_ids = z3_w20.loc[w_te, "player_id"].values
    ref_te_w = z3_w20.loc[w_te, "ref_move"].values.astype(int)

    win_rows = []
    for W in [1, 2, 3, 5, 8, 12, 20]:
        lag_cols = build_lag_only_z3_columns(z3_w20, max_lag=W)
        mdl = lgb.LGBMClassifier(**lgb_z3_params)
        p_te_rel, fit_s, _ = fit_and_predict_tabular(
            mdl,
            z3_w20.loc[w_tr, lag_cols].values.astype(np.float32),
            y_tr_w,
            z3_w20.loc[w_te, lag_cols].values.astype(np.float32),
            z3_w20.loc[w_va, lag_cols].values.astype(np.float32),
            y_va_w,
            early_stopping_rounds=40,
        )
        p_te_abs = z3_probs_to_absolute_probs(p_te_rel, ref_te_w)
        m = evaluate_predictions(y_te_w_abs, p_te_abs, p_te_w_ids, n_bootstrap=2000, seed=seed)
        win_rows.append({"window_W": W, "mode": "Pure_Lag_Only", "n_features": len(lag_cols), **m})
        print(f"  Window W={W:2d} (Lag-Only, {len(lag_cols):3d} feats) | Test Acc={m['accuracy']:.4f} LL={m['log_loss']:.4f}")

    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(res_dir / "s4_window_sweep.csv", index=False)

    # =========================================================================
    # 3. FEATURE-GROUP ABLATION STUDY (INCREMENTAL & LEAVE-ONE-OUT)
    # =========================================================================
    print("\n=== [S4-3] Running Feature-Group Ablation Study (Z3-Equivariant LightGBM) ===")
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

    z3_groups = {k: [] for k in ["G1_own", "G2a_opp_raw", "G2b_tom_causal", "G3_outcome", "G4_temporal", "G5_rt"]}
    for c in z3_feat_cols:
        z3_groups[_z3_group_of(c)].append(c)
    assert sum(len(v) for v in z3_groups.values()) == len(z3_feat_cols)

    ablation_configs = [
        ("1. Own History Only (G1, Opp-Blind)", z3_groups["G1_own"]),
        ("2. Own + Outcome Feedback (G1+G3, Opp-Blind)", z3_groups["G1_own"] + z3_groups["G3_outcome"]),
        ("3. Opponent Raw History Only (G2a)", z3_groups["G2a_opp_raw"]),
        ("4. Own + Opp Raw + Outcome (No ToM, No RT)", z3_groups["G1_own"] + z3_groups["G2a_opp_raw"] + z3_groups["G3_outcome"] + z3_groups["G4_temporal"]),
        ("5. + Causal ToM Inference (No RT)", z3_groups["G1_own"] + z3_groups["G2a_opp_raw"] + z3_groups["G2b_tom_causal"] + z3_groups["G3_outcome"] + z3_groups["G4_temporal"]),
        ("6. Full Causal Feature Set (All Groups)", z3_feat_cols),
        ("LOO: Full minus Causal ToM (-G2b)", [c for c in z3_feat_cols if c not in z3_groups["G2b_tom_causal"]]),
        ("LOO: Full minus Lagged RT (-G5)", [c for c in z3_feat_cols if c not in z3_groups["G5_rt"]]),
        ("LOO: Full minus Own History (-G1)", [c for c in z3_feat_cols if c not in z3_groups["G1_own"]]),
        ("LOO: Full minus All Opponent (-G2a,-G2b)", [c for c in z3_feat_cols if c not in (z3_groups["G2a_opp_raw"] + z3_groups["G2b_tom_causal"])]),
    ]

    abl_rows = []
    for label, cols in ablation_configs:
        mdl = lgb.LGBMClassifier(**lgb_z3_params)
        p_te_rel, fit_s, _ = fit_and_predict_tabular(
            mdl,
            z3_df.loc[tr_z3_mask, cols].values.astype(np.float32),
            z3_df.loc[tr_z3_mask, "target_z3"].values.astype(int),
            z3_df.loc[te_mask, cols].values.astype(np.float32),
            z3_df.loc[va_z3_mask, cols].values.astype(np.float32),
            z3_df.loc[va_z3_mask, "target_z3"].values.astype(int),
            early_stopping_rounds=40,
        )
        p_te_abs = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        m = evaluate_predictions(y_te, p_te_abs, p_te_ids, n_bootstrap=2000, seed=seed)
        abl_rows.append({"ablation": label, "n_features": len(cols), **m})
        print(f"  {label:46s} ({len(cols):3d}f) | Acc={m['accuracy']:.4f} LL={m['log_loss']:.4f} Brier={m['brier_score']:.4f}")

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(res_dir / "s4_feature_ablations.csv", index=False)

    # =========================================================================
    # 4. ALL-183 PLAYER 5-FOLD STRATIFIED GROUP CV (OUT-OF-SAMPLE FOR EVERY PLAYER!)
    # =========================================================================
    print("\n=== [S4-4] Running All-183 Player 5-Fold Stratified Group CV (Per-Bot Breakdown) ===")
    player_tbl = splits[["player_id", "bot_strategy"]].drop_duplicates().sort_values("player_id").reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    player_tbl["all183_fold"] = -1
    for fid, (_, v_idx) in enumerate(skf.split(player_tbl, player_tbl["bot_strategy"])):
        player_tbl.loc[v_idx, "all183_fold"] = fid

    z3_all = z3_df.merge(player_tbl[["player_id", "all183_fold"]], on="player_id", how="left")
    all_eval_mask = (z3_all["round_index"] >= min_round) & (z3_all["is_valid_target"])
    oof_probs_all183 = np.full((len(z3_all), 3), 1.0 / 3.0, dtype=np.float64)

    for fid in range(5):
        va_m = all_eval_mask & (z3_all["all183_fold"] == fid)
        inner_es_fid = (fid + 1) % 5
        es_m = all_eval_mask & (z3_all["all183_fold"] == inner_es_fid) & (z3_all["target_z3"] >= 0)
        tr_m = all_eval_mask & (~z3_all["all183_fold"].isin([fid, inner_es_fid])) & (z3_all["target_z3"] >= 0)
        mdl = lgb.LGBMClassifier(**lgb_z3_params)
        p_va_rel, _, _ = fit_and_predict_tabular(
            mdl,
            z3_all.loc[tr_m, z3_feat_cols].values.astype(np.float32),
            z3_all.loc[tr_m, "target_z3"].values.astype(int),
            z3_all.loc[va_m, z3_feat_cols].values.astype(np.float32),
            z3_all.loc[es_m, z3_feat_cols].values.astype(np.float32),
            z3_all.loc[es_m, "target_z3"].values.astype(int),
            early_stopping_rounds=40,
        )
        oof_probs_all183[va_m.values] = z3_probs_to_absolute_probs(
            p_va_rel, z3_all.loc[va_m, "ref_move"].values.astype(int)
        )

    all_sub = z3_all.loc[all_eval_mask].copy().reset_index(drop=True)
    all_oof_p = oof_probs_all183[all_eval_mask.values]
    all_freq_p = abs_df.loc[all_eval_mask, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values

    # Save per-round OOF probabilities for all 183 players (used heavily in S5 & S6!)
    np.savez_compressed(
        preds_dir / "s4_all183_oof_lgbm_z3.npz",
        probs=all_oof_p.astype(np.float32),
        y_true=all_sub["human_move"].values.astype(np.int8),
        player_id=all_sub["player_id"].values,
        round_index=all_sub["round_index"].values.astype(np.int16),
        bot_strategy=all_sub["bot_strategy"].values,
    )

    m_all183 = evaluate_predictions(all_sub["human_move"].values, all_oof_p, all_sub["player_id"].values, n_bootstrap=2000, seed=seed)
    print(
        f"  [All-183 5-Fold OOF LightGBM-Z3] Acc={m_all183['accuracy']:.4f} "
        f"[{m_all183['player_acc_ci95_lo']:.4f}, {m_all183['player_acc_ci95_hi']:.4f}] | "
        f"LL={m_all183['log_loss']:.4f} [{m_all183['player_ll_ci95_lo']:.4f}, {m_all183['player_ll_ci95_hi']:.4f}] | "
        f"Brier={m_all183['brier_score']:.4f} | ECE={m_all183['ece']:.4f}"
    )

    # Preserve the published fixed-parameter series for historical comparisons.
    # The separate nested series is the primary estimate for unseen players in v1.0.1.
    nested_p, nested_folds = nested_oof(all_sub, z3_feat_cols, seed, n_jobs)
    nested_folds.to_csv(res_dir / "s4_nested_oof_folds.csv", index=False)
    np.savez_compressed(preds_dir / "s4_nested_oof.npz", probs=nested_p,
                        player_id=all_sub["player_id"].to_numpy(dtype=str),
                        round_index=all_sub["round_index"].to_numpy(dtype=int),
                        y_true=all_sub["human_move"].to_numpy(dtype=int))
    nested_metrics = evaluate_predictions(all_sub["human_move"].values, nested_p,
                                          all_sub["player_id"].values, n_bootstrap=2000, seed=seed)
    print(f"  [Nested OOF] Acc={nested_metrics['accuracy']:.4f} LL={nested_metrics['log_loss']:.4f}")

    # Breakdown by all 7 bot strategies (All-183 OOF: N=23..29 players per bot!)
    bot_rows = []
    pm_all_lgb = compute_player_level_metrics(all_sub["human_move"].values, all_oof_p, all_sub["player_id"].values)
    pm_all_freq = compute_player_level_metrics(all_sub["human_move"].values, all_freq_p, all_sub["player_id"].values)
    pm_all_unif = compute_uniform_player_metrics(all_sub["player_id"].values)
    pm_all_lgb = pm_all_lgb.merge(player_tbl[["player_id", "bot_strategy"]], on="player_id", how="left")
    pm_all_lgb.to_csv(res_dir / "s4_all183_player_oof_metrics.csv", index=False)

    for b_strat in BOT_STRATEGY_ORDER:
        bm = all_sub["bot_strategy"].values == b_strat
        mb = evaluate_predictions(all_sub.loc[bm, "human_move"].values, all_oof_p[bm], all_sub.loc[bm, "player_id"].values, n_bootstrap=2000, seed=seed)
        mf = evaluate_predictions(all_sub.loc[bm, "human_move"].values, all_freq_p[bm], all_sub.loc[bm, "player_id"].values, n_bootstrap=1000, seed=seed)
        sub_pids = set(all_sub.loc[bm, "player_id"].unique())
        sig_vs_unif = paired_player_significance_test(
            pm_all_lgb[pm_all_lgb["player_id"].isin(sub_pids)],
            pm_all_unif[pm_all_unif["player_id"].isin(sub_pids)],
            metric="log_loss",
            seed=seed,
        )
        sig_vs_freq = paired_player_significance_test(
            pm_all_lgb[pm_all_lgb["player_id"].isin(sub_pids)],
            pm_all_freq[pm_all_freq["player_id"].isin(sub_pids)],
            metric="log_loss",
            seed=seed,
        )
        bot_rows.append(
            {
                "bot_strategy": b_strat,
                "n_players": mb["n_players"],
                "freq_acc": mf["accuracy"],
                "freq_ll": mf["log_loss"],
                "lgbm_z3_acc": mb["accuracy"],
                "lgbm_z3_acc_ci_lo": mb["player_acc_ci95_lo"],
                "lgbm_z3_acc_ci_hi": mb["player_acc_ci95_hi"],
                "lgbm_z3_ll": mb["log_loss"],
                "lgbm_z3_ll_ci_lo": mb["player_ll_ci95_lo"],
                "lgbm_z3_ll_ci_hi": mb["player_ll_ci95_hi"],
                "lgbm_z3_brier": mb["brier_score"],
                "info_gain_bits": mb["info_gain_bits_vs_uniform"],
                "p_ll_vs_uniform": sig_vs_unif["wilcoxon_p"],
                "p_ll_vs_freq": sig_vs_freq["wilcoxon_p"],
                "frac_better_than_freq": sig_vs_freq["frac_players_a_better"],
            }
        )
    bot_df = pd.DataFrame(bot_rows)
    bot_df["p_ll_vs_freq_holm"] = holm_bonferroni_adjust(bot_df["p_ll_vs_freq"].values)
    bot_df.to_csv(res_dir / "s4_all183_by_bot_strategy.csv", index=False)
    print("\n--- All-183 Out-of-Sample Predictability Across 7 Bot Strategies (Strict Inner-ES) ---")
    print(
        bot_df[["bot_strategy", "n_players", "freq_acc", "lgbm_z3_acc", "lgbm_z3_ll", "info_gain_bits", "p_ll_vs_freq_holm", "frac_better_than_freq"]]
        .round(4)
        .to_string(index=False)
    )

    # =========================================================================
    # 5. EXTERNAL VALIDATION: HUMAN-VS-HUMAN DYADS (rps-dyads, 53 dyads = 106 humans)
    # =========================================================================
    print("\n=== [S4-5] External Validation on Human-vs-Human Dyads (Zero-Shot & In-Domain) ===")
    dyad_abs = dyad_abs.merge(dyad_splits[["player_id", "split"]], on="player_id", how="left")
    dyad_z3 = dyad_z3.merge(dyad_splits[["player_id", "split"]], on="player_id", how="left")

    d_eval_all = (dyad_abs["round_index"] >= min_round) & (dyad_abs["is_valid_target"])
    d_y_all = dyad_abs.loc[d_eval_all, "human_move"].values.astype(int)
    d_gid_all = dyad_abs.loc[d_eval_all, "game_id"].values  # Cluster by DYAD game_id!
    d_ref_all = dyad_z3.loc[d_eval_all, "ref_move"].values.astype(int)

    dyad_rows = []

    def record_dyad(label: str, scope: str, y_true_d, probs_d, cluster_ids):
        if label == "Uniform Random":
            m = evaluate_uniform_theoretical(y_true_d, cluster_ids)
        else:
            m = evaluate_predictions(y_true_d, probs_d, cluster_ids, n_bootstrap=2000, seed=seed)
        dyad_rows.append({"model": label, "scope": scope, **m})
        print(
            f"  [{scope:18s}] {label:34s} | Acc={m['accuracy']:.4f} [{m['player_acc_ci95_lo']:.4f},{m['player_acc_ci95_hi']:.4f}] "
            f"LL={m['log_loss']:.4f} Brier={m['brier_score']:.4f} IG={m['info_gain_bits_vs_uniform']:.4f}b"
        )

    # Baselines on ALL 53 dyads (106 humans, 31,669 valid eval rounds)
    record_dyad("Uniform Random", "ZeroShot-All53Dyad", d_y_all, np.full((len(d_y_all), 3), 1.0 / 3.0), d_gid_all)
    p_d_freq = dyad_abs.loc[d_eval_all, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values
    record_dyad("Player Online Frequency", "ZeroShot-All53Dyad", d_y_all, p_d_freq, d_gid_all)

    ovmm = OnlineIndividualVMM(alpha=1.5)
    p_d_ovmm_full = ovmm.predict_proba(dyad_abs.reset_index(drop=True))
    record_dyad("Online Individual VMM", "Online-All53Dyad", d_y_all, p_d_ovmm_full[d_eval_all.values], d_gid_all)

    # Zero-shot transfer from Human-vs-Bot models -> ALL 53 Human-vs-Human dyads!
    p_zs_lgb = z3_probs_to_absolute_probs(
        lgb_z3_model.predict_proba(dyad_z3.loc[d_eval_all, z3_feat_cols].values.astype(np.float32)), d_ref_all
    )
    record_dyad("LightGBM-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad", d_y_all, p_zs_lgb, d_gid_all)

    xgb_z3_model = joblib.load(models_dir / "xgb_z3_tuned.joblib")
    p_zs_xgb = z3_probs_to_absolute_probs(
        xgb_z3_model.predict_proba(dyad_z3.loc[d_eval_all, z3_feat_cols].values.astype(np.float32)), d_ref_all
    )
    record_dyad("XGBoost-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad", d_y_all, p_zs_xgb, d_gid_all)

    lr_z3_model = joblib.load(models_dir / "lr_z3_tuned.joblib")
    p_zs_lr = z3_probs_to_absolute_probs(
        lr_z3_model.predict_proba(dyad_z3.loc[d_eval_all, z3_feat_cols].values.astype(np.float32)), d_ref_all
    )
    record_dyad("LogReg-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad", d_y_all, p_zs_lr, d_gid_all)

    # Zero-shot Causal-GRU (Z3-Equiv) on all 53 dyads!
    dyad_all_split_dummy = dyad_splits[["player_id"]].drop_duplicates().copy()
    dyad_all_split_dummy["split"] = "all"
    d_seq_z3 = build_trajectory_tensors(dyad_trials, dyad_all_split_dummy, "all", z3_mode=True, min_eval_round=min_round)
    gru_z3 = CausalRNNModel(in_dim=23, hidden_dim=96, num_layers=2, dropout=0.25, rnn_type="gru")
    gru_z3.load_state_dict(torch.load(models_dir / "causal_gru_z3.pt", map_location="cpu", weights_only=True))
    gru_z3.eval()
    with torch.no_grad():
        logits_d = gru_z3(torch.from_numpy(d_seq_z3["X"]))
        p_d_gru_rel = torch.softmax(logits_d, dim=-1).numpy()[d_seq_z3["eval_mask"]]
    p_d_gru_abs = z3_probs_to_absolute_probs(p_d_gru_rel, d_seq_z3["ref_move"][d_seq_z3["eval_mask"]])
    pid_to_gid = dict(zip(dyad_splits["player_id"], dyad_splits["game_id"]))
    d_seq_gids = np.array([pid_to_gid[p] for p in d_seq_z3["player_ids"][d_seq_z3["eval_mask"]]])
    d_seq_y = d_seq_z3["y_abs"][d_seq_z3["eval_mask"]]
    record_dyad("Causal-GRU-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad", d_seq_y, p_d_gru_abs, d_seq_gids)

    # In-Domain Human-vs-Human training (Train 31 dyads -> Val 11 dyads -> Test 11 dyads)
    d_tr = d_eval_all & (dyad_z3["split"] == "train") & (dyad_z3["target_z3"] >= 0)
    d_va = d_eval_all & (dyad_z3["split"] == "val") & (dyad_z3["target_z3"] >= 0)
    d_te = d_eval_all & (dyad_z3["split"] == "test")
    d_y_te = dyad_z3.loc[d_te, "human_move"].values.astype(int)
    d_gid_te = dyad_z3.loc[d_te, "game_id"].values
    d_ref_te = dyad_z3.loc[d_te, "ref_move"].values.astype(int)

    record_dyad("Player Online Frequency", "InDomain-Test11Dyad", d_y_te, dyad_abs.loc[d_te, ["g1_own_freq_0", "g1_own_freq_1", "g1_own_freq_2"]].values, d_gid_te)
    wsls_d = WSLSRuleBaseline(alpha=1.0).fit(dyad_abs.loc[d_tr])
    record_dyad("WSLS Heuristic (In-Domain Dyads)", "InDomain-Test11Dyad", d_y_te, wsls_d.predict_proba(dyad_abs.loc[d_te]), d_gid_te)

    vmm_d = VariableOrderMarkovModel(alpha=2.0).fit(dyad_abs.loc[d_tr])
    record_dyad("VMM-Z3 (In-Domain Dyads)", "InDomain-Test11Dyad", d_y_te, vmm_d.predict_proba(dyad_abs.loc[d_te]), d_gid_te)

    lgb_d = lgb.LGBMClassifier(**lgb_z3_params)
    p_d_te_rel, _, _ = fit_and_predict_tabular(
        lgb_d,
        dyad_z3.loc[d_tr, z3_feat_cols].values.astype(np.float32),
        dyad_z3.loc[d_tr, "target_z3"].values.astype(int),
        dyad_z3.loc[d_te, z3_feat_cols].values.astype(np.float32),
        dyad_z3.loc[d_va, z3_feat_cols].values.astype(np.float32),
        dyad_z3.loc[d_va, "target_z3"].values.astype(int),
        early_stopping_rounds=40,
    )
    p_d_te_lgb = z3_probs_to_absolute_probs(p_d_te_rel, d_ref_te)
    record_dyad("LightGBM-Z3 (In-Domain Dyads)", "InDomain-Test11Dyad", d_y_te, p_d_te_lgb, d_gid_te)

    # 5-fold Dyad-Grouped CV over all 53 dyads with STRICT inner-fold early stopping!
    unique_gids = np.sort(dyad_splits["game_id"].unique())
    gid_folds = {g: i % 5 for i, g in enumerate(unique_gids)}
    d_fold_arr = dyad_z3["game_id"].map(gid_folds).values
    d_oof_lgb = np.full((len(dyad_z3), 3), 1.0 / 3.0)
    for f in range(5):
        va_m = d_eval_all & (d_fold_arr == f)
        inner_es = (f + 1) % 5
        es_m = d_eval_all & (d_fold_arr == inner_es) & (dyad_z3["target_z3"] >= 0)
        tr_m = d_eval_all & (~np.isin(d_fold_arr, [f, inner_es])) & (dyad_z3["target_z3"] >= 0)
        m_f = lgb.LGBMClassifier(**lgb_z3_params)
        pr_f, _, _ = fit_and_predict_tabular(
            m_f,
            dyad_z3.loc[tr_m, z3_feat_cols].values.astype(np.float32),
            dyad_z3.loc[tr_m, "target_z3"].values.astype(int),
            dyad_z3.loc[va_m, z3_feat_cols].values.astype(np.float32),
            dyad_z3.loc[es_m, z3_feat_cols].values.astype(np.float32),
            dyad_z3.loc[es_m, "target_z3"].values.astype(int),
            early_stopping_rounds=40,
        )
        d_oof_lgb[va_m.values] = z3_probs_to_absolute_probs(pr_f, dyad_z3.loc[va_m, "ref_move"].values.astype(int))
    d_oof_sub = d_oof_lgb[d_eval_all.values]
    record_dyad("LightGBM-Z3 (5-Fold Dyad-CV All53)", "InDomain-5FoldDyad", d_y_all, d_oof_sub, d_gid_all)

    # Dyad-level significance test: 5-Fold In-Domain LightGBM-Z3 vs Uniform (exact 1/3) & vs Player Online Freq
    pm_d_lgb = compute_player_level_metrics(d_y_all, d_oof_sub, d_gid_all)
    pm_d_freq = compute_player_level_metrics(d_y_all, p_d_freq, d_gid_all)
    pm_d_unif = compute_uniform_player_metrics(d_gid_all)
    pm_d_zs_lgb = compute_player_level_metrics(d_y_all, p_zs_lgb, d_gid_all)
    pm_d_zs_gru = compute_player_level_metrics(d_seq_y, p_d_gru_abs, d_seq_gids)

    dyad_sig = {
        "InDomain_LGBM_vs_Uniform_LL": paired_player_significance_test(pm_d_lgb, pm_d_unif, "log_loss", seed=seed),
        "InDomain_LGBM_vs_Uniform_Acc": paired_player_significance_test(pm_d_lgb, pm_d_unif, "accuracy", seed=seed),
        "InDomain_LGBM_vs_OnlineFreq_LL": paired_player_significance_test(pm_d_lgb, pm_d_freq, "log_loss", seed=seed),
        "InDomain_LGBM_vs_OnlineFreq_Acc": paired_player_significance_test(pm_d_lgb, pm_d_freq, "accuracy", seed=seed),
        "ZeroShot_LGBM_vs_Uniform_LL": paired_player_significance_test(pm_d_zs_lgb, pm_d_unif, "log_loss", seed=seed),
        "ZeroShot_LGBM_vs_OnlineFreq_Acc": paired_player_significance_test(pm_d_zs_lgb, pm_d_freq, "accuracy", seed=seed),
        "ZeroShot_GRU_vs_Uniform_LL": paired_player_significance_test(pm_d_zs_gru, pm_d_unif, "log_loss", seed=seed),
    }
    print("\n--- Human-vs-Human Dyad-Clustered Significance Tests (N=53 independent dyads) ---")
    for k, v in dyad_sig.items():
        print(f"  {k:34s}: diff={v['mean_diff_a_minus_b']:+.4f} CI=[{v['ci95_lo']:+.4f},{v['ci95_hi']:+.4f}] wilcoxon_p={v['wilcoxon_p']:.2e} perm_p={v['perm_p']:.2e} dz={v['cohens_dz']:+.2f}")

    pd.DataFrame(dyad_rows).to_csv(res_dir / "s4_dyads_external_validation.csv", index=False)

    # =========================================================================
    # 6. FORMAL CLUSTER-AWARE PAIRED SIGNIFICANCE TESTS ON PRIMARY TEST SET
    # =========================================================================
    print("\n=== [S4-6] Primary Test-Set Paired Cluster Significance Tests (N=37 test players) ===")
    s2_te = np.load(preds_dir / "s2_test_probs.npz")
    s3_te = np.load(preds_dir / "s3_test_probs.npz")
    all_te = {**{k: s2_te[k] for k in s2_te.files}, **{k: s3_te[k] for k in s3_te.files}}

    def get_pm(key: str) -> pd.DataFrame:
        if key == "Uniform_Random":
            return compute_uniform_player_metrics(p_te_ids)
        return compute_player_level_metrics(y_te, all_te[key], p_te_ids)

    comparisons = [
        ("Ensemble vs Uniform Random", "Multi-Family_Ensemble_Z3plusTempCal", "Uniform_Random"),
        ("Ensemble vs Player Online Freq", "Multi-Family_Ensemble_Z3plusTempCal", "Player_Online_Frequency"),
        ("Ensemble vs WSLS Heuristic", "Multi-Family_Ensemble_Z3plusTempCal", "WSLS_Heuristic_Rule"),
        ("Ensemble vs Markov-2 Joint", "Multi-Family_Ensemble_Z3plusTempCal", "Markov-2_Joint_Own+Opp"),
        ("Ensemble vs VMM-Z3", "Multi-Family_Ensemble_Z3plusTempCal", "Variable-Order_Markov_VMM-Z3"),
        ("Ensemble vs Online Individual VMM", "Multi-Family_Ensemble_Z3plusTempCal", "Online_Individual_VMM"),
        ("Ensemble vs LightGBM Z3-Tuned", "Multi-Family_Ensemble_Z3plusTempCal", "LightGBM_Z3-Tuned"),
        ("Ensemble vs XGBoost Z3-Tuned", "Multi-Family_Ensemble_Z3plusTempCal", "XGBoost_Z3-Tuned"),
        ("Ensemble vs Causal-GRU Z3-Equiv", "Multi-Family_Ensemble_Z3plusTempCal", "Causal-GRU_Z3-Equiv"),
        ("LightGBM Z3-Tuned vs XGBoost Z3-Tuned", "LightGBM_Z3-Tuned", "XGBoost_Z3-Tuned"),
        ("Z3 vs Abs: LogisticRegression", "LogisticRegression_Z3-Equiv_Default", "LogisticRegression_Default"),
        ("Z3 vs Abs: LightGBM Tuned", "LightGBM_Z3-Tuned", "LightGBM_Abs-Tuned"),
        ("Z3 vs Abs: XGBoost Tuned", "XGBoost_Z3-Tuned", "XGBoost_Abs-Tuned"),
        ("Z3 vs Abs: Causal-GRU", "Causal-GRU_Z3-Equiv", "Causal-GRU_Absolute"),
        ("Z3 vs Abs: Causal-Transformer", "Causal-Transformer_Z3-Equiv", "Causal-Transformer_Absolute"),
        ("Tuned vs Default: LightGBM Z3", "LightGBM_Z3-Tuned", "LightGBM_Z3-Equiv_Default"),
        ("Tuned vs Default: XGBoost Z3", "XGBoost_Z3-Tuned", "XGBoost_Z3-Equiv_Default"),
    ]

    sig_rows = []
    for label, ka, kb in comparisons:
        if ka not in all_te or kb not in all_te:
            print(f"  [WARN] Skipping {label} (missing key {ka} or {kb})")
            continue
        pma = get_pm(ka)
        pmb = get_pm(kb)
        for metric in ("log_loss", "accuracy"):
            res = paired_player_significance_test(pma, pmb, metric=metric, seed=seed)
            sig_rows.append({"comparison": label, "model_a": ka, "model_b": kb, **res})

    sig_df = pd.DataFrame(sig_rows)
    for metric in ("log_loss", "accuracy"):
        m_idx = sig_df["metric"] == metric
        sig_df.loc[m_idx, "wilcoxon_p_holm"] = holm_bonferroni_adjust(sig_df.loc[m_idx, "wilcoxon_p"].values)
        sig_df.loc[m_idx, "perm_p_holm"] = holm_bonferroni_adjust(sig_df.loc[m_idx, "perm_p"].values)

    sig_df.to_csv(res_dir / "s4_paired_significance_tests.csv", index=False)
    save_json({"nested_oof": nested_metrics, "all183_oof_overall": m_all183, "dyad_significance": dyad_sig}, res_dir / "s4_summary_meta.json")

    print("\n--- Key Paired Log-Loss Significance Tests (Holm-Bonferroni adjusted) ---")
    ll_sig = sig_df[sig_df["metric"] == "log_loss"]
    print(
        ll_sig[["comparison", "mean_diff_a_minus_b", "ci95_lo", "ci95_hi", "cohens_dz", "wilcoxon_p_holm", "frac_players_a_better"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n[S4] Completed successfully!")


if __name__ == "__main__":
    main()
