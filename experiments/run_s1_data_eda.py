"""Stage S1: Data Cleaning, Integrity Audit, Canonical Splitting, EDA, and Information Theory Baseline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.data_loader import (
    BOT_STRATEGY_ORDER,
    load_and_clean_dyads,
    load_and_clean_primary,
    save_json,
)
from src.features import build_causal_features, build_z3_equivariant_features, verify_strict_causality
from src.splits import create_dyads_splits, create_primary_splits, verify_split_integrity


def compute_empirical_entropy_stats(trials: pd.DataFrame) -> pd.DataFrame:
    """Compute per-player marginal entropy, conditional entropies, WSLS rates, and Lempel-Ziv complexity."""
    rows = []
    for pid, g in trials.sort_values(["player_id", "round_index"]).groupby("player_id"):
        g = g.reset_index(drop=True)
        valid = g[g["is_valid_target"]]
        moves = valid["human_move"].values
        n = len(moves)
        counts = np.bincount(moves, minlength=3)
        probs = counts / n
        h_marg = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))

        # Chi-square test vs uniform (1/3, 1/3, 1/3)
        chi2_stat, chi2_p = stats.chisquare(counts, f_exp=[n / 3.0] * 3)

        # Conditional entropy H(X_t | X_{t-1})
        g_prev = g.copy()
        g_prev["prev_m"] = g_prev["human_move"].shift(1)
        g_prev["prev_o"] = g_prev["outcome"].shift(1)
        g_prev["prev_om"] = g_prev["opp_move"].shift(1)
        sub = g_prev[(g_prev["human_move"] >= 0) & (g_prev["prev_m"] >= 0) & (g_prev["prev_om"] >= 0)]

        def cond_entropy(group_cols):
            tot = len(sub)
            h_cond = 0.0
            for _, grp in sub.groupby(group_cols):
                p_ctx = len(grp) / tot
                c = np.bincount(grp["human_move"].values.astype(int), minlength=3)
                p = c / c.sum()
                h_cond += p_ctx * (-np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))
            return float(h_cond)

        h_given_self = cond_entropy(["prev_m"])
        h_given_opp = cond_entropy(["prev_om"])
        h_given_self_oc = cond_entropy(["prev_m", "prev_o"])
        h_given_both = cond_entropy(["prev_m", "prev_om"])

        # Self-transition rates overall & conditioned on previous outcome (WSLS!)
        sub_tr = sub.copy()
        sub_tr["tr"] = (sub_tr["human_move"] - sub_tr["prev_m"]) % 3
        stay_rate = float((sub_tr["tr"] == 0).mean())
        up_rate = float((sub_tr["tr"] == 1).mean())
        down_rate = float((sub_tr["tr"] == 2).mean())

        def tr_after(oc_val, tr_val):
            s = sub_tr[sub_tr["prev_o"] == oc_val]
            return float((s["tr"] == tr_val).mean()) if len(s) > 0 else np.nan

        # Lempel-Ziv 76 complexity (normalized by n / log3(n))
        seq_str = "".join(str(x) for x in moves)
        i, c_lz, l_lz = 0, 1, 1
        while i + l_lz <= len(seq_str):
            if seq_str[i : i + l_lz] in seq_str[: i + l_lz - 1]:
                l_lz += 1
            else:
                c_lz += 1
                i += l_lz
                l_lz = 1
        lz_norm = float(c_lz * np.log(n) / (n * np.log(3.0)))

        # Round 1 move
        r1 = int(g.loc[g["round_index"] == 1, "human_move"].iloc[0])

        rows.append(
            {
                "player_id": pid,
                "bot_strategy": g["bot_strategy"].iloc[0],
                "n_valid": int(n),
                "round1_move": r1,
                "p_rock": float(probs[0]),
                "p_paper": float(probs[1]),
                "p_scissors": float(probs[2]),
                "marginal_chi2_p": float(chi2_p),
                "h_marginal": h_marg,
                "h_given_prev_self": h_given_self,
                "h_given_prev_opp": h_given_opp,
                "h_given_self_oc": h_given_self_oc,
                "h_given_both": h_given_both,
                "mi_self": h_marg - h_given_self,
                "mi_opp": h_marg - h_given_opp,
                "mi_both": h_marg - h_given_both,
                "stay_rate": stay_rate,
                "up_rate": up_rate,
                "down_rate": down_rate,
                "win_stay": tr_after(2, 0),
                "win_up": tr_after(2, 1),
                "win_down": tr_after(2, 2),
                "loss_stay": tr_after(0, 0),
                "loss_up": tr_after(0, 1),
                "loss_down": tr_after(0, 2),
                "tie_stay": tr_after(1, 0),
                "tie_up": tr_after(1, 1),
                "tie_down": tr_after(1, 2),
                "lz_complexity_norm": lz_norm,
                "win_rate": float((g["outcome"] == 2).mean()),
                "median_rt": float(g["player_rt"].median()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = ROOT / cfg["data"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== [S1] Loading and cleaning primary dataset (hm_rps_public) ===")
    trials, player_meta, audit_primary = load_and_clean_primary(
        ROOT / cfg["data"]["primary_raw_csv"],
        ROOT / cfg["data"]["primary_summary_csv"],
        ROOT / cfg["data"]["primary_slider_csv"],
        ROOT / cfg["data"]["primary_freeresp_csv"],
        game_rounds=cfg["data"]["game_rounds"],
    )
    print("Primary audit:", audit_primary)

    print("=== [S1] Loading and cleaning external dyads dataset (rps-dyads) ===")
    dyad_trials, dyad_meta, audit_dyads = load_and_clean_dyads(
        ROOT / cfg["data"]["dyads_raw_csv"],
        game_rounds=cfg["data"]["game_rounds"],
    )
    print("Dyads audit:", audit_dyads)

    # Create leakage-proof splits
    primary_splits = create_primary_splits(
        player_meta,
        train_ratio=cfg["splits"]["train_ratio"],
        val_ratio=cfg["splits"]["val_ratio"],
        test_ratio=cfg["splits"]["test_ratio"],
        n_cv_folds=cfg["splits"]["n_cv_folds"],
        random_seed=cfg["project"]["random_seed"],
    )
    dyad_splits = create_dyads_splits(
        dyad_meta,
        train_ratio=cfg["splits"]["train_ratio"],
        val_ratio=cfg["splits"]["val_ratio"],
        test_ratio=cfg["splits"]["test_ratio"],
        random_seed=cfg["project"]["random_seed"],
    )

    split_audit_primary = verify_split_integrity(trials, primary_splits, group_col="player_id")
    split_audit_dyads = verify_split_integrity(dyad_trials, dyad_splits, group_col="game_id")
    print("Primary split integrity:", split_audit_primary)
    print("Dyads split integrity:", split_audit_dyads)

    # Automated causality test
    causality_report = verify_strict_causality(trials, window=cfg["features"]["default_window"])
    print("Causality verification:", causality_report)

    # Save cleaned datasets & splits
    trials.to_parquet(proc_dir / "primary_trials.parquet", index=False)
    player_meta.to_csv(proc_dir / "primary_players.csv", index=False)
    primary_splits.to_csv(proc_dir / "primary_splits.csv", index=False)

    dyad_trials.to_parquet(proc_dir / "dyads_trials.parquet", index=False)
    dyad_meta.to_csv(proc_dir / "dyads_players.csv", index=False)
    dyad_splits.to_csv(proc_dir / "dyads_splits.csv", index=False)

    # Build and cache default W=10 causal feature matrices (both absolute and Z3-equivariant)
    print("=== [S1] Building default W=10 causal features (Primary + Dyads) ===")
    abs_primary, feat_groups = build_causal_features(
        trials, window=cfg["features"]["default_window"], alpha=cfg["features"]["dirichlet_alpha"]
    )
    z3_primary, z3_feat_cols = build_z3_equivariant_features(
        abs_primary, window=cfg["features"]["default_window"]
    )
    abs_primary.to_parquet(proc_dir / "primary_features_w10.parquet", index=False)
    z3_primary.to_parquet(proc_dir / "primary_features_z3_w10.parquet", index=False)

    abs_dyads, _ = build_causal_features(
        dyad_trials, window=cfg["features"]["default_window"], alpha=cfg["features"]["dirichlet_alpha"]
    )
    z3_dyads, _ = build_z3_equivariant_features(
        abs_dyads, window=cfg["features"]["default_window"]
    )
    abs_dyads.to_parquet(proc_dir / "dyads_features_w10.parquet", index=False)
    z3_dyads.to_parquet(proc_dir / "dyads_features_z3_w10.parquet", index=False)

    print(
        f"Features built: Absolute={sum(len(v) for v in feat_groups.values())} cols across {len(feat_groups)} groups; "
        f"Z3-Equivariant={len(z3_feat_cols)} cols"
    )

    # Compute EDA & Information Theory statistics
    print("=== [S1] Computing EDA & Information-Theoretic Behavioral Summary ===")
    eda_primary = compute_empirical_entropy_stats(trials)
    eda_dyads = compute_empirical_entropy_stats(dyad_trials)
    eda_primary.to_csv(res_dir / "s1_player_eda_primary.csv", index=False)
    eda_dyads.to_csv(res_dir / "s1_player_eda_dyads.csv", index=False)

    # Summary statistics across 7 bot conditions + Human Dyads
    bot_summary = (
        eda_primary.groupby("bot_strategy")
        .agg(
            n_players=("player_id", "size"),
            win_rate_mean=("win_rate", "mean"),
            win_rate_std=("win_rate", "std"),
            h_marginal=("h_marginal", "mean"),
            h_given_both=("h_given_both", "mean"),
            mi_both=("mi_both", "mean"),
            win_stay=("win_stay", "mean"),
            loss_stay=("loss_stay", "mean"),
            loss_up=("loss_up", "mean"),
            loss_down=("loss_down", "mean"),
            lz_norm=("lz_complexity_norm", "mean"),
            median_rt=("median_rt", "median"),
        )
        .reindex(BOT_STRATEGY_ORDER)
    )
    print("\n--- Primary Dataset Summary by Bot Strategy ---")
    print(bot_summary.round(4).to_string())

    # Round 1 primary salience check
    r1_primary = eda_primary["round1_move"].value_counts().sort_index()
    r1_dyads = eda_dyads["round1_move"].value_counts().sort_index()
    print("\n--- Round 1 Move Counts (0=Rock, 1=Paper, 2=Scissors) ---")
    print("Primary (N=183):", r1_primary.to_dict())
    print("Dyads   (N=106):", r1_dyads.to_dict())

    # Global marginal & WSLS summary
    print("\n--- Overall Marginal & WSLS (Player-level Means) ---")
    for name, df_e in [("Primary (H-vs-Bot, N=183)", eda_primary), ("Dyads (H-vs-H, N=106)", eda_dyads)]:
        print(
            f"{name}: R={df_e['p_rock'].mean():.4f}, P={df_e['p_paper'].mean():.4f}, S={df_e['p_scissors'].mean():.4f} | "
            f"Win-Stay={df_e['win_stay'].mean():.4f}, Loss-Stay={df_e['loss_stay'].mean():.4f}, "
            f"Loss-Up={df_e['loss_up'].mean():.4f}, Loss-Down={df_e['loss_down'].mean():.4f} | "
            f"H(X)={df_e['h_marginal'].mean():.4f} bits, H(X|prev_both)={df_e['h_given_both'].mean():.4f} bits"
        )

    save_json(
        {
            "audit_primary": audit_primary,
            "audit_dyads": audit_dyads,
            "split_audit_primary": split_audit_primary,
            "split_audit_dyads": split_audit_dyads,
            "causality_report": causality_report,
            "feature_groups": feat_groups,
            "n_z3_features": len(z3_feat_cols),
            "z3_feature_names": z3_feat_cols,
        },
        res_dir / "s1_data_audit_and_features.json",
    )
    bot_summary.to_csv(res_dir / "s1_bot_strategy_summary.csv")
    print("\n[S1] Completed successfully!")


if __name__ == "__main__":
    main()
