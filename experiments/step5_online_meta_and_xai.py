"""Step 5: Research Innovations — Z3 Sample Efficiency, Fixed-Share (#35), Aha! Changepoints, Info Theory, Player Phenotyping Clustering & TreeSHAP.

Structured into six self-contained analysis functions:
  1. `run_z3_sample_efficiency`         — Sample-efficiency curve (14 -> 109 players): Z3 vs Absolute LightGBM
  2. `run_fixed_share_online_meta`      — Model #35: Herbster-Warmuth Fixed-Share online meta-predictor (Val-tuned via src/tuning.py)
  3. `run_aha_changepoint_analysis`     — Rational Predictability Paradox + MLE binomial Aha! insight changepoints
  4. `run_info_theory_bounds`           — Miller-Madow & permutation bias-corrected conditional entropy vs ML cross-entropy
  5. `run_player_phenotyping_clustering`— Unsupervised K-Means/GMM phenotyping (K=3: Exploiters / Perseverators / Explorers) + Survey Q4 validation
  6. `run_treeshap_interpretability`    — Exact TreeSHAP global feature/group attributions + local round case studies
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import save_json
from src.dataset_io import load_config
from src.features import z3_probs_to_absolute_probs
from src.innovation import (
    FastForgettingOnlineExpert,
    cluster_player_phenotypes,
    compute_bias_corrected_info_theory,
    detect_aha_changepoints,
    run_fixed_share_meta_predictor,
)
from src.metrics import (
    compute_player_level_metrics,
    evaluate_predictions,
    paired_player_significance_test,
)
from src.traditional_ml import fit_and_predict_tabular
from src.tuning import (
    FIXED_SHARE_ALPHA_GRID,
    FIXED_SHARE_ETA_GRID,
    FIXED_SHARE_INIT_WEIGHTS,
    tune_fixed_share,
)


def _shap_group_of(col: str) -> str:
    base = col[3:] if col.startswith("z3_") else col
    if base.startswith("g2tom_"):
        return "G2b_Causal_ToM"
    if base.startswith("g2_"):
        return "G2a_Opp_History"
    if base.startswith("g3_"):
        return "G3_Outcome_WSLS"
    if base.startswith("g1_"):
        return "G1_Own_History"
    if base.startswith("g5_"):
        return "G5_Lagged_RT"
    return "G4_Temporal"


def run_z3_sample_efficiency(
    abs_df: pd.DataFrame,
    z3_df: pd.DataFrame,
    splits: pd.DataFrame,
    tr_mask: pd.Series,
    va_mask: pd.Series,
    te_mask: pd.Series,
    abs_feat_cols: list[str],
    z3_feat_cols: list[str],
    lgb_abs_params: dict,
    lgb_z3_params: dict,
    y_va: np.ndarray,
    y_te: np.ndarray,
    p_te_ids: np.ndarray,
    ref_te: np.ndarray,
    seed: int,
    res_dir: Path,
) -> pd.DataFrame:
    """[S5-1] Z3-Equivariance vs Absolute sample-efficiency curve across 14..109 training players."""
    print("=== [S5-1] Z3-Equivariance vs Absolute Sample-Efficiency Curve ===")
    tr_players = splits.loc[splits["split"] == "train", ["player_id", "bot_strategy"]].drop_duplicates().reset_index(drop=True)
    va_z3_fit = va_mask & (z3_df["target_z3"] >= 0)

    X_va_abs = abs_df.loc[va_mask, abs_feat_cols].values.astype(np.float32)
    X_te_abs = abs_df.loc[te_mask, abs_feat_cols].values.astype(np.float32)
    X_va_z3_f = z3_df.loc[va_z3_fit, z3_feat_cols].values.astype(np.float32)
    y_va_z3_f = z3_df.loc[va_z3_fit, "target_z3"].values.astype(int)
    X_te_z3 = z3_df.loc[te_mask, z3_feat_cols].values.astype(np.float32)

    se_rows = []
    for n_p in [14, 28, 56, 84, 109]:
        n_reps = 1 if n_p == 109 else 3
        for rep in range(n_reps):
            rng = np.random.default_rng(seed + n_p * 10 + rep)
            if n_p == 109:
                chosen = set(tr_players["player_id"].values)
            else:
                per_bot = max(1, n_p // 7)
                picked = []
                for _, grp in tr_players.groupby("bot_strategy"):
                    k = min(len(grp), per_bot)
                    picked.extend(rng.choice(grp["player_id"].values, size=k, replace=False))
                chosen = set(picked)

            sub_tr = tr_mask & abs_df["player_id"].isin(chosen)
            sub_tr_z3 = sub_tr & (z3_df["target_z3"] >= 0)

            m_abs = lgb.LGBMClassifier(**lgb_abs_params)
            p_abs, _, _ = fit_and_predict_tabular(
                m_abs,
                abs_df.loc[sub_tr, abs_feat_cols].values.astype(np.float32),
                abs_df.loc[sub_tr, "human_move"].values.astype(int),
                X_te_abs, X_va_abs, y_va, early_stopping_rounds=40,
            )
            ev_abs = evaluate_predictions(y_te, p_abs, p_te_ids, n_bootstrap=500, seed=seed)

            m_z3 = lgb.LGBMClassifier(**lgb_z3_params)
            p_z3_rel, _, _ = fit_and_predict_tabular(
                m_z3,
                z3_df.loc[sub_tr_z3, z3_feat_cols].values.astype(np.float32),
                z3_df.loc[sub_tr_z3, "target_z3"].values.astype(int),
                X_te_z3, X_va_z3_f, y_va_z3_f, early_stopping_rounds=40,
            )
            p_z3 = z3_probs_to_absolute_probs(p_z3_rel, ref_te)
            ev_z3 = evaluate_predictions(y_te, p_z3, p_te_ids, n_bootstrap=500, seed=seed)

            se_rows.append(
                {
                    "n_train_players": len(chosen),
                    "rep": rep,
                    "abs_acc": ev_abs["accuracy"],
                    "abs_ll": ev_abs["log_loss"],
                    "z3_acc": ev_z3["accuracy"],
                    "z3_ll": ev_z3["log_loss"],
                    "z3_ll_gain": ev_abs["log_loss"] - ev_z3["log_loss"],
                    "z3_acc_gain": ev_z3["accuracy"] - ev_abs["accuracy"],
                }
            )

    se_df = pd.DataFrame(se_rows)
    se_df.to_csv(res_dir / "s5_z3_sample_efficiency.csv", index=False)
    print(se_df.groupby("n_train_players")[["abs_acc", "z3_acc", "abs_ll", "z3_ll", "z3_ll_gain"]].mean().round(4).to_string())
    return se_df


def run_fixed_share_online_meta(
    abs_df: pd.DataFrame,
    va_mask: pd.Series,
    te_mask: pd.Series,
    y_va: np.ndarray,
    p_va_ids: np.ndarray,
    y_te: np.ndarray,
    p_te_ids: np.ndarray,
    fs_cfg: dict[str, Any],
    min_round: int,
    seed: int,
    res_dir: Path,
    preds_dir: Path,
) -> tuple[dict, dict, dict, dict]:
    """[S5-2] Model #35: Fixed-Share Online Adaptive Meta-Predictor (Cold-Start -> Warm-Start)."""
    print("\n=== [S5-2] Fixed-Share Online Adaptive Meta-Predictor (Cold-Start -> Warm-Start) ===")
    s2_va = np.load(preds_dir / "s2_val_probs.npz")
    s2_te = np.load(preds_dir / "s2_test_probs.npz")
    s3_va = np.load(preds_dir / "s3_val_probs.npz")
    s3_te = np.load(preds_dir / "s3_test_probs.npz")

    ff_exp = FastForgettingOnlineExpert(decay=0.88, alpha=0.5)

    def run_ff_on_split(split_name: str) -> np.ndarray:
        sub_full = abs_df.loc[abs_df["split"] == split_name].copy().reset_index(drop=True)
        out = np.full((len(sub_full), 3), 1.0 / 3.0, dtype=np.float64)
        for _, grp in sub_full.groupby("player_id", sort=False):
            out[grp.index.values] = ff_exp.predict_player(grp)
        mask = (sub_full["round_index"] >= min_round) & (sub_full["is_valid_target"])
        return out[mask.values]

    p_va_ff = run_ff_on_split("val")
    p_te_ff = run_ff_on_split("test")

    val_meta_df = abs_df.loc[va_mask, ["player_id", "round_index", "human_move", "is_valid_target", "bot_strategy"]].reset_index(drop=True)
    test_meta_df = abs_df.loc[te_mask, ["player_id", "round_index", "human_move", "is_valid_target", "bot_strategy"]].reset_index(drop=True)

    va_experts = {
        "Pop_LGBM_Z3": s3_va["LightGBM_Z3-Tuned"],
        "Pop_GRU_Z3": s3_va["Causal-GRU_Z3-Equiv"],
        "Pop_Transformer_Z3": s3_va["Causal-Transformer_Z3-Equiv"],
        "Online_Indiv_VMM": s2_va["Online_Individual_VMM"],
        "Online_FastForget": p_va_ff,
    }
    te_experts = {
        "Pop_LGBM_Z3": s3_te["LightGBM_Z3-Tuned"],
        "Pop_GRU_Z3": s3_te["Causal-GRU_Z3-Equiv"],
        "Pop_Transformer_Z3": s3_te["Causal-Transformer_Z3-Equiv"],
        "Online_Indiv_VMM": s2_te["Online_Individual_VMM"],
        "Online_FastForget": p_te_ff,
    }

    init_w = np.array(fs_cfg.get("init_weights", FIXED_SHARE_INIT_WEIGHTS), dtype=np.float64)
    best_cfg = tune_fixed_share(
        val_meta_df, va_experts, y_va, p_va_ids,
        eta_grid=fs_cfg.get("eta_grid", FIXED_SHARE_ETA_GRID),
        alpha_grid=fs_cfg.get("alpha_grid", FIXED_SHARE_ALPHA_GRID),
        init_weights=init_w,
        seed=seed,
    )

    print(f"  Best Val Fixed-Share Hyperparams: {best_cfg}")
    p_te_fs, w_trace_te, exp_names = run_fixed_share_meta_predictor(
        test_meta_df, te_experts, eta=best_cfg["eta"], share_alpha=best_cfg["share_alpha"], init_weights=init_w
    )
    ev_fs = evaluate_predictions(y_te, p_te_fs, p_te_ids, n_bootstrap=2000, seed=seed)
    ev_ff = evaluate_predictions(y_te, p_te_ff, p_te_ids, n_bootstrap=2000, seed=seed)
    print(f"  [FastForgettingOnline] Test Acc={ev_ff['accuracy']:.4f} LL={ev_ff['log_loss']:.4f} Brier={ev_ff['brier_score']:.4f}")
    print(
        f"  [Fixed-Share Adaptive Meta] Test Acc={ev_fs['accuracy']:.4f} [{ev_fs['player_acc_ci95_lo']:.4f},{ev_fs['player_acc_ci95_hi']:.4f}] "
        f"LL={ev_fs['log_loss']:.4f} [{ev_fs['player_ll_ci95_lo']:.4f},{ev_fs['player_ll_ci95_hi']:.4f}] Brier={ev_fs['brier_score']:.4f} ECE={ev_fs['ece']:.4f}"
    )

    block_rows = []
    ridx_te = test_meta_df["round_index"].values
    compare_dict = {
        "Player_Online_Freq": s2_te["Player_Online_Frequency"],
        "Online_Indiv_VMM": s2_te["Online_Individual_VMM"],
        "Pop_LGBM_Z3": s3_te["LightGBM_Z3-Tuned"],
        "Pop_GRU_Z3": s3_te["Causal-GRU_Z3-Equiv"],
        "FixedShare_Meta": p_te_fs,
    }
    for b_start in range(1, 300, 20):
        b_end = min(300, b_start + 19)
        bm = (ridx_te >= max(2, b_start)) & (ridx_te <= b_end)
        row = {"round_start": max(2, b_start), "round_end": b_end, "round_mid": (max(2, b_start) + b_end) / 2.0}
        for nm, pr in compare_dict.items():
            sub_p = np.clip(pr[bm], 1e-6, 1.0 - 1e-6)
            sub_y = y_te[bm]
            row[f"{nm}_acc"] = float((sub_p.argmax(axis=1) == sub_y).mean())
            row[f"{nm}_ll"] = float(-np.mean(np.log(sub_p[np.arange(len(sub_y)), sub_y])))
        for ei, en in enumerate(exp_names):
            row[f"w_{en}"] = float(w_trace_te[bm, ei].mean())
        block_rows.append(row)
    pd.DataFrame(block_rows).to_csv(res_dir / "s5_online_adaptation_trajectory.csv", index=False)

    pm_fs = compute_player_level_metrics(y_te, p_te_fs, p_te_ids)
    fs_sigs = {}
    for ref_name, ref_p in [
        ("Online_Individual_VMM", s2_te["Online_Individual_VMM"]),
        ("LightGBM_Z3_Tuned", s3_te["LightGBM_Z3-Tuned"]),
        ("Causal_GRU_Z3", s3_te["Causal-GRU_Z3-Equiv"]),
        ("Static_Ensemble_Z3", s3_te["Multi-Family_Ensemble_Z3plusTempCal"]),
    ]:
        pm_r = compute_player_level_metrics(y_te, ref_p, p_te_ids)
        fs_sigs[f"FixedShare_vs_{ref_name}_LL"] = paired_player_significance_test(pm_fs, pm_r, "log_loss", seed=seed)
        fs_sigs[f"FixedShare_vs_{ref_name}_Acc"] = paired_player_significance_test(pm_fs, pm_r, "accuracy", seed=seed)
        s_ll = fs_sigs[f"FixedShare_vs_{ref_name}_LL"]
        print(
            f"  [Sig] FixedShare vs {ref_name:22s}: dLL={s_ll['mean_diff_a_minus_b']:+.4f} "
            f"(p={s_ll['wilcoxon_p']:.4f}, better={s_ll['frac_players_a_better']*100:.1f}% players)"
        )
    np.savez_compressed(preds_dir / "s5_fixed_share_test.npz", probs=p_te_fs.astype(np.float32), weights=w_trace_te.astype(np.float32))
    return best_cfg, ev_fs, ev_ff, fs_sigs


def run_aha_changepoint_analysis(
    trials: pd.DataFrame,
    eda_primary: pd.DataFrame,
    oof_player_df: pd.DataFrame,
    analysis_cfg: dict[str, Any],
    preds_dir: Path,
    res_dir: Path,
) -> tuple[dict, dict]:
    """[S5-3] Rational Predictability Paradox correlation & MLE binomial Aha! insight changepoints."""
    print("\n=== [S5-3] Rational Predictability Paradox & Aha! Insight Changepoint Detection ===")
    oof_npz = np.load(preds_dir / "s4_all183_oof_lgbm_z3.npz", allow_pickle=True)
    oof_meta_df = pd.DataFrame(
        {
            "player_id": oof_npz["player_id"],
            "round_index": oof_npz["round_index"],
            "bot_strategy": oof_npz["bot_strategy"],
            "human_move": oof_npz["y_true"],
        }
    )

    paradox_df = eda_primary.merge(
        oof_player_df[["player_id", "accuracy", "log_loss"]].rename(
            columns={"accuracy": "oof_ml_acc", "log_loss": "oof_ml_ll"}
        ),
        on="player_id",
        how="inner",
    )
    r_pears, p_pears = stats.pearsonr(paradox_df["win_rate"], paradox_df["oof_ml_acc"])
    r_spear, p_spear = stats.spearmanr(paradox_df["win_rate"], paradox_df["oof_ml_acc"])
    print(f"  [Rational Predictability Paradox, N=183] WinRate vs ML Acc: Pearson r={r_pears:.4f} (p={p_pears:.2e}), Spearman rho={r_spear:.4f} (p={p_spear:.2e})")

    cp_df, aligned_df = detect_aha_changepoints(
        trials,
        oof_npz["probs"],
        oof_meta_df,
        min_pre=int(analysis_cfg.get("aha_min_pre", 15)),
        min_post=int(analysis_cfg.get("aha_min_post", 30)),
        min_jump=float(analysis_cfg.get("aha_min_win_jump", 0.25)),
    )
    cp_df.to_csv(res_dir / "s5_aha_changepoints.csv", index=False)
    aligned_df.to_csv(res_dir / "s5_aha_aligned_trajectories.csv", index=False)

    n_aha = int(cp_df["is_aha_player"].sum())
    print(f"  Detected {n_aha} / {len(cp_df)} players with sharp Aha! insight changepoints (median tau={cp_df.loc[cp_df['is_aha_player'], 'tau_round'].median():.1f})")

    aha_stats = {}
    if len(aligned_df) > 0:
        pre = aligned_df[(aligned_df["rel_round"] >= -25) & (aligned_df["rel_round"] <= -5)].groupby("player_id").mean()
        post = aligned_df[(aligned_df["rel_round"] >= 5) & (aligned_df["rel_round"] <= 25)].groupby("player_id").mean()
        both = pre.join(post, lsuffix="_pre", rsuffix="_post", how="inner")
        for col in ["win", "ml_correct", "ml_ll", "log_rt_centered", "raw_rt_ms"]:
            diff = both[f"{col}_post"] - both[f"{col}_pre"]
            _, w_p = stats.wilcoxon(diff)
            aha_stats[col] = {
                "n_aha_players": int(len(both)),
                "pre_mean": float(both[f"{col}_pre"].mean()),
                "post_mean": float(both[f"{col}_post"].mean()),
                "diff_post_minus_pre": float(diff.mean()),
                "wilcoxon_p": float(w_p),
            }
            print(
                f"  [Aha! Pre->Post, N={len(both)}] {col:16s}: {both[f'{col}_pre'].mean():.4f} -> "
                f"{both[f'{col}_post'].mean():.4f} (diff={diff.mean():+.4f}, p={w_p:.2e})"
            )

    paradox_corr = {
        "pearson_r": float(r_pears),
        "pearson_p": float(p_pears),
        "spearman_rho": float(r_spear),
        "spearman_p": float(p_spear),
    }
    aha_summary = {
        "n_aha_players": n_aha,
        "total_players": int(len(cp_df)),
        "pre_vs_post_tests": aha_stats,
    }
    return paradox_corr, aha_summary


def run_info_theory_bounds(
    trials: pd.DataFrame,
    dyad_trials: pd.DataFrame,
    oof_player_df: pd.DataFrame,
    seed: int,
    res_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """[S5-4] Finite-sample bias-corrected conditional entropy bounds vs ML cross-entropy."""
    print("\n=== [S5-4] Finite-Sample Bias-Corrected Entropy Bounds vs ML Cross-Entropy ===")
    it_primary = compute_bias_corrected_info_theory(trials, n_perm=30, seed=seed)
    it_primary = it_primary.merge(
        oof_player_df[["player_id", "accuracy", "log_loss"]].rename(
            columns={"accuracy": "oof_ml_acc", "log_loss": "oof_ml_ll_nats"}
        ),
        on="player_id",
        how="inner",
    )
    it_primary["oof_ml_ll_bits"] = it_primary["oof_ml_ll_nats"] / np.log(2.0)
    it_primary["ml_beats_1st_order_h_bits"] = it_primary["h_cond_both_debiased_bits"] - it_primary["oof_ml_ll_bits"]
    it_primary.to_csv(res_dir / "s5_info_theory_vs_ml_primary.csv", index=False)

    it_dyads = compute_bias_corrected_info_theory(dyad_trials, n_perm=30, seed=seed + 1)
    it_dyads.to_csv(res_dir / "s5_info_theory_dyads.csv", index=False)

    r_ent, p_ent = stats.pearsonr(it_primary["h_cond_both_debiased_bits"], it_primary["oof_ml_ll_bits"])
    print(
        f"  Primary (N=183): Mean H_marg={it_primary['h_marginal_mm_bits'].mean():.3f}b, "
        f"Debiased H(X|prev_both)={it_primary['h_cond_both_debiased_bits'].mean():.3f}b, "
        f"OOF ML Cross-Entropy={it_primary['oof_ml_ll_bits'].mean():.3f}b | "
        f"r(H_cond, ML_LL)={r_ent:.4f} (p={p_ent:.2e}) | "
        f"ML beats 1st-order H_cond on {(it_primary['ml_beats_1st_order_h_bits'] > 0).mean()*100:.1f}% players!"
    )
    print(
        f"  Dyads   (N=106): Mean H_marg={it_dyads['h_marginal_mm_bits'].mean():.3f}b, "
        f"Debiased H(X|prev_both)={it_dyads['h_cond_both_debiased_bits'].mean():.3f}b, "
        f"Debiased MI={it_dyads['mi_both_debiased_bits'].mean():.3f}b (finite bias corrected: {it_dyads['finite_sample_bias_bits'].mean():.3f}b)"
    )
    return it_primary, it_dyads


def run_player_phenotyping_clustering(
    eda_primary: pd.DataFrame,
    oof_player_df: pd.DataFrame,
    player_meta: pd.DataFrame,
    n_clusters: int,
    seed: int,
    res_dir: Path,
) -> dict:
    """[S5-5] Unsupervised K-Means/GMM player phenotyping (9 behavioral features) + Survey Q4 validation."""
    print(f"\n=== [S5-5] Unsupervised Player Behavioral Phenotyping (K={n_clusters}) & Survey Validation ===")
    clust_df, clust_summ, clust_meta = cluster_player_phenotypes(
        eda_primary, oof_player_df, player_meta, seed=seed, n_clusters=n_clusters
    )
    clust_df.to_csv(res_dir / "s5_player_clusters.csv", index=False)
    clust_summ.to_csv(res_dir / "s5_cluster_summary.csv", index=False)
    print(
        clust_summ[
            ["cluster_id", "n_players", "win_rate_mean", "oof_ml_acc_mean", "h_marginal_mean", "mi_both_mean", "win_stay_mean", "loss_stay_mean", "survey_q4_mean"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("  Kruskal-Wallis validation across clusters:")
    for col, kv in clust_meta["kruskal_wallis_tests"].items():
        print(f"    {col:16s}: H={kv['kruskal_H']:.2f}, p={kv['p_value']:.2e}")
    return clust_meta


def run_treeshap_interpretability(
    z3_df: pd.DataFrame,
    te_mask: pd.Series,
    z3_feat_cols: list[str],
    models_dir: Path,
    shap_sample_size: int,
    seed: int,
    res_dir: Path,
) -> dict:
    """[S5-6] Exact TreeSHAP global feature/group attributions and local test-round case studies."""
    import shap

    print("\n=== [S5-6] Exact TreeSHAP Interpretability on LightGBM (Z3-Tuned) ===")
    lgb_z3_model = joblib.load(models_dir / "lgbm_z3_tuned.joblib")
    rng_s = np.random.default_rng(seed)
    te_idx = np.where(te_mask.values)[0]
    sample_idx = rng_s.choice(te_idx, size=min(shap_sample_size, len(te_idx)), replace=False)
    X_shap = z3_df.iloc[sample_idx][z3_feat_cols].values.astype(np.float32)

    explainer = shap.TreeExplainer(lgb_z3_model)
    shap_vals = explainer.shap_values(X_shap)
    shap_arr = np.stack(shap_vals, axis=-1) if isinstance(shap_vals, list) else np.asarray(shap_vals)

    mean_abs_per_class = np.mean(np.abs(shap_arr), axis=0)
    mean_abs_total = mean_abs_per_class.sum(axis=1)

    shap_imp = pd.DataFrame(
        {
            "feature": z3_feat_cols,
            "group": [_shap_group_of(c) for c in z3_feat_cols],
            "mean_abs_shap_total": mean_abs_total,
            "shap_stay_0": mean_abs_per_class[:, 0],
            "shap_up_1": mean_abs_per_class[:, 1],
            "shap_down_2": mean_abs_per_class[:, 2],
        }
    ).sort_values("mean_abs_shap_total", ascending=False).reset_index(drop=True)
    shap_imp.to_csv(res_dir / "s5_shap_global_importance.csv", index=False)

    group_shap = shap_imp.groupby("group", as_index=False)["mean_abs_shap_total"].sum().sort_values("mean_abs_shap_total", ascending=False)
    group_shap["share_pct"] = 100.0 * group_shap["mean_abs_shap_total"] / group_shap["mean_abs_shap_total"].sum()
    group_shap.to_csv(res_dir / "s5_shap_group_shares.csv", index=False)

    print("  Top 12 Global SHAP Features (LightGBM Z3-Tuned):")
    print(shap_imp.head(12)[["feature", "group", "mean_abs_shap_total"]].round(4).to_string(index=False))
    print("  SHAP Feature-Group Attribution Shares:")
    print(group_shap.round(2).to_string(index=False))

    probs_shap = lgb_z3_model.predict_proba(X_shap)
    meta_shap = z3_df.iloc[sample_idx][["player_id", "round_index", "bot_strategy", "human_move", "target_z3", "ref_move"]].reset_index(drop=True)
    meta_shap["pred_z3"] = probs_shap.argmax(axis=1)
    meta_shap["max_p"] = probs_shap.max(axis=1)

    case_a_cands = meta_shap[(meta_shap["bot_strategy"] == "prev_move_positive") & (meta_shap["pred_z3"] == meta_shap["target_z3"]) & (meta_shap["round_index"] >= 100)].sort_values("max_p", ascending=False)
    case_b_cands = meta_shap[(meta_shap["bot_strategy"] == "outcome_transition_dual_dependency") & (meta_shap["pred_z3"] == meta_shap["target_z3"]) & (meta_shap["round_index"] >= 50)].sort_values("max_p", ascending=False)

    local_cases = {}
    for cname, cands in [("case_a_exploiter", case_a_cands), ("case_b_complex_bot", case_b_cands)]:
        if len(cands) == 0:
            continue
        pos = int(cands.index[0])
        cls = int(meta_shap.loc[pos, "pred_z3"])
        sv = shap_arr[pos, :, cls]
        fv = X_shap[pos, :]
        top_idx = np.argsort(np.abs(sv))[::-1][:10]
        local_cases[cname] = {
            "player_id": str(meta_shap.loc[pos, "player_id"]),
            "round_index": int(meta_shap.loc[pos, "round_index"]),
            "bot_strategy": str(meta_shap.loc[pos, "bot_strategy"]),
            "predicted_z3_class": cls,
            "predicted_prob": float(probs_shap[pos, cls]),
            "probs_z3": [float(x) for x in probs_shap[pos]],
            "top_contributors": [
                {"feature": z3_feat_cols[j], "value": float(fv[j]), "shap_value": float(sv[j])}
                for j in top_idx
            ],
        }
    return local_cases


def main() -> None:
    cfg = load_config(ROOT)
    seed = int(cfg["project"]["random_seed"])
    min_round = int(cfg["splits"]["primary_eval_min_round"])
    analysis_cfg = cfg.get("analysis", {})
    fs_cfg = cfg.get("tuning", {}).get("fixed_share", {})
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    models_dir = ROOT / "models"

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    dyad_trials = pd.read_parquet(proc_dir / "dyads_trials.parquet")
    player_meta = pd.read_csv(proc_dir / "primary_players.csv")
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")
    eda_primary = pd.read_csv(res_dir / "s1_player_eda_primary.csv")
    oof_player_df = pd.read_csv(res_dir / "s4_all183_player_oof_metrics.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)
    with open(res_dir / "s3_tuning_and_ensemble_meta.json", "r", encoding="utf-8") as f:
        s3_meta = json.load(f)

    abs_feat_cols = [c for cols in s1_meta["feature_groups"].values() for c in cols]
    z3_feat_cols = s1_meta["z3_feature_names"]
    lgb_abs_params = dict(s3_meta["best_hyperparams"]["LightGBM_Abs"])
    lgb_z3_params = dict(s3_meta["best_hyperparams"]["LightGBM_Z3"])

    abs_df = abs_df.merge(splits[["player_id", "split"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split"]], on="player_id", how="left")

    eval_mask = (abs_df["round_index"] >= min_round) & (abs_df["is_valid_target"])
    tr_mask = eval_mask & (abs_df["split"] == "train")
    va_mask = eval_mask & (abs_df["split"] == "val")
    te_mask = eval_mask & (abs_df["split"] == "test")

    y_va = abs_df.loc[va_mask, "human_move"].values.astype(int)
    p_va_ids = abs_df.loc[va_mask, "player_id"].values
    y_te = abs_df.loc[te_mask, "human_move"].values.astype(int)
    p_te_ids = abs_df.loc[te_mask, "player_id"].values
    ref_te = z3_df.loc[te_mask, "ref_move"].values.astype(int)

    run_z3_sample_efficiency(
        abs_df, z3_df, splits, tr_mask, va_mask, te_mask,
        abs_feat_cols, z3_feat_cols, lgb_abs_params, lgb_z3_params,
        y_va, y_te, p_te_ids, ref_te, seed, res_dir,
    )
    best_cfg, ev_fs, ev_ff, fs_sigs = run_fixed_share_online_meta(
        abs_df, va_mask, te_mask, y_va, p_va_ids, y_te, p_te_ids,
        fs_cfg, min_round, seed, res_dir, preds_dir,
    )
    paradox_corr, aha_summary = run_aha_changepoint_analysis(
        trials, eda_primary, oof_player_df, analysis_cfg, preds_dir, res_dir
    )
    run_info_theory_bounds(trials, dyad_trials, oof_player_df, seed, res_dir)
    clust_meta = run_player_phenotyping_clustering(
        eda_primary, oof_player_df, player_meta,
        n_clusters=int(analysis_cfg.get("clustering_k", 3)),
        seed=seed, res_dir=res_dir,
    )
    local_cases = run_treeshap_interpretability(
        z3_df, te_mask, z3_feat_cols, models_dir,
        shap_sample_size=int(analysis_cfg.get("shap_sample_size", 3000)),
        seed=seed, res_dir=res_dir,
    )

    save_json(
        {
            "fixed_share_best_val_cfg": best_cfg,
            "fixed_share_test_metrics": ev_fs,
            "fast_forgetting_test_metrics": ev_ff,
            "fixed_share_significance": fs_sigs,
            "paradox_correlation": paradox_corr,
            "aha_summary": aha_summary,
            "cluster_meta": clust_meta,
            "shap_local_cases": local_cases,
        },
        res_dir / "s5_innovations_summary.json",
    )
    print("\n[Step 5] Completed successfully!")


if __name__ == "__main__":
    main()
