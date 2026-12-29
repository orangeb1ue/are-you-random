"""Original Research Innovations (Stage S5):

1. Fixed-Share Online Bayesian / Hedge Adaptive Meta-Predictor (Cold-Start -> Warm-Start)
   Dynamically blends Population Zero-Shot Models (LightGBM-Z3, Causal-GRU-Z3) with
   Per-Player Online Models (Online Individual VMM + Fast-Forgetting Exponential Transition Expert)
   strictly causally per round, with Herbster-Warmuth Fixed-Share mixing for non-stationary strategy shifts.

2. Cognitive "Aha! Moment" (Insight Changepoint) Detector
   Detects when human players discover an exploitable bot pattern, aligning Win Rate,
   ML Predictability, and Reaction Time (RT) around the changepoint t - tau*.

3. Finite-Sample Bias-Corrected Information-Theoretic Bounds (Miller-Madow & Permutation-Calibrated)
   Compares empirical conditional entropy bounds against ML Cross-Entropy (bits).

4. Unsupervised Player Behavioral Phenotyping & Post-Hoc Survey Validation
   GMM/K-Means clustering of players validated against held-out post-experiment slider ratings.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.metrics import normalize_probs


class FastForgettingOnlineExpert:
    """Per-player fast-forgetting exponential-decay transition & counter-move online expert.

    Designed specifically to adapt quickly when a human switches strategies mid-game.
    Strictly causal: predicts round t using exponentially weighted counts from rounds 1..t-1.
    """

    def __init__(self, decay: float = 0.88, alpha: float = 0.5):
        self.decay = decay
        self.alpha = alpha

    def predict_player(self, grp: pd.DataFrame) -> np.ndarray:
        g = grp.sort_values("round_index").reset_index(drop=True)
        n = len(g)
        hm = g["human_move"].values.astype(int)
        om = g["opp_move"].values.astype(int)
        oc = g["outcome"].values.astype(int)

        probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float64)

        w_self_tr = np.zeros(3, dtype=float)
        w_oc_tr = np.zeros((3, 3), dtype=float)
        w_opp_ref = np.zeros((3, 3), dtype=float)  # [prev_opp_self_tr, (a_t - b_{t-1})%3]

        last_hm = -1
        last_om = -1
        last_oc = -1
        last_otr = -1
        g_dec = self.decay
        a = self.alpha

        for i in range(n):
            if last_hm >= 0:
                p_self = (w_self_tr + a) / (w_self_tr.sum() + 3.0 * a)
                if last_oc >= 0:
                    p_self = (w_oc_tr[last_oc] + a * p_self) / (w_oc_tr[last_oc].sum() + a)
                p_abs_self = np.empty(3)
                for d in range(3):
                    p_abs_self[(last_hm + d) % 3] = p_self[d]

                if last_om >= 0 and last_otr >= 0:
                    p_or = (w_opp_ref[last_otr] + a) / (w_opp_ref[last_otr].sum() + 3.0 * a)
                    p_abs_opp = np.empty(3)
                    for d in range(3):
                        p_abs_opp[(last_om + d) % 3] = p_or[d]
                    p = 0.5 * p_abs_self + 0.5 * p_abs_opp
                else:
                    p = p_abs_self
                probs[i] = p / p.sum()

            # Causal exponential decay & update
            w_self_tr *= g_dec
            w_oc_tr *= g_dec
            w_opp_ref *= g_dec

            cur_hm, cur_om, cur_oc = hm[i], om[i], oc[i]
            cur_tr = (cur_hm - last_hm) % 3 if (cur_hm >= 0 and last_hm >= 0) else -1
            cur_otr = (cur_om - last_om) % 3 if (cur_om >= 0 and last_om >= 0) else -1
            cur_oref = (cur_hm - last_om) % 3 if (cur_hm >= 0 and last_om >= 0) else -1

            if cur_tr >= 0:
                w_self_tr[cur_tr] += 1.0
                if last_oc >= 0:
                    w_oc_tr[last_oc, cur_tr] += 1.0
            if cur_oref >= 0 and last_otr >= 0:
                w_opp_ref[last_otr, cur_oref] += 1.0

            if cur_hm >= 0:
                last_hm = cur_hm
            if cur_om >= 0:
                last_om = cur_om
            last_oc = cur_oc
            last_otr = cur_otr

        return probs


def run_fixed_share_meta_predictor(
    df_meta: pd.DataFrame,
    expert_probs: Dict[str, np.ndarray],
    eta: float = 0.25,
    share_alpha: float = 0.03,
    init_weights: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Herbster-Warmuth Fixed-Share Online Meta-Predictor (strictly causal per player).

    At each round t for a given player:
      1. Predicts mixture p_t = sum_e w_{e,t} * p_{e,t}.
      2. Observes true move y_t and computes per-expert log loss l_{e,t} = -log p_{e,t}(y_t).
      3. Loss update: v_{e,t} proportional to w_{e,t} * exp(-eta * l_{e,t}).
      4. Fixed-share mixing: w_{e,t+1} = (1 - share_alpha) * v_{e,t} + (share_alpha / E).
    """
    expert_names = list(expert_probs.keys())
    E = len(expert_names)
    N = len(df_meta)
    stack = np.stack([normalize_probs(expert_probs[k]) for k in expert_names], axis=1)  # (N, E, 3)

    if init_weights is None:
        w0 = np.full(E, 1.0 / E, dtype=np.float64)
    else:
        w0 = np.asarray(init_weights, dtype=np.float64)
        w0 = w0 / w0.sum()

    out_probs = np.full((N, 3), 1.0 / 3.0, dtype=np.float64)
    weight_trace = np.zeros((N, E), dtype=np.float64)

    # Iterate strictly chronologically per player
    work = df_meta[["player_id", "round_index", "human_move", "is_valid_target"]].copy()
    work["_orig_idx"] = np.arange(N)

    for _, grp in work.groupby("player_id", sort=False):
        grp_s = grp.sort_values("round_index")
        w = w0.copy()
        for row_pos, y_val, is_val in zip(
            grp_s["_orig_idx"].values, grp_s["human_move"].values, grp_s["is_valid_target"].values
        ):
            weight_trace[row_pos] = w
            p_e = stack[row_pos]  # (E, 3)
            out_probs[row_pos] = np.tensordot(w, p_e, axes=(0, 0))

            # Causal weight update AFTER observing round
            if is_val and 0 <= y_val <= 2:
                losses = -np.log(np.clip(p_e[:, int(y_val)], 1e-6, 1.0))
                log_v = np.log(np.clip(w, 1e-12, 1.0)) - eta * losses
                log_v -= log_v.max()
                v = np.exp(log_v)
                v /= v.sum()
                w = (1.0 - share_alpha) * v + (share_alpha / E)

    return out_probs, weight_trace, expert_names


def detect_aha_changepoints(
    trials: pd.DataFrame,
    oof_probs: np.ndarray,
    oof_meta: pd.DataFrame,
    min_pre: int = 15,
    min_post: int = 30,
    min_jump: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Detect cognitive 'Aha! Moment' insight changepoints where players lock onto bot patterns.

    Uses exact two-segment binomial log-likelihood ratio (MLE changepoint tau*) on each
    player's binary win sequence over rounds 1..300. Players with a statistically sharp
    upward jump (post_win - pre_win >= min_jump, post_win >= 0.65, and LLR >= 15) are
    aligned around relative round (t - tau*) in [-30, +30] to inspect Win Rate, ML
    Predictability, and Reaction Time dynamics across the moment of insight!
    """
    df = oof_meta[["player_id", "round_index", "bot_strategy", "human_move"]].copy()
    p_norm = normalize_probs(oof_probs)
    df["ml_correct"] = (p_norm.argmax(axis=1) == df["human_move"].values).astype(float)
    df["ml_ll"] = -np.log(p_norm[np.arange(len(df)), df["human_move"].values])

    merged = trials[["player_id", "round_index", "outcome", "player_rt", "outcome_viewtime", "is_valid_target"]].merge(
        df, on=["player_id", "round_index"], how="inner"
    )

    cp_rows = []
    aligned_rows = []

    for pid, grp in merged.groupby("player_id"):
        g = grp.sort_values("round_index").reset_index(drop=True)
        w = (g["outcome"].values == 2).astype(float)
        n = len(w)
        if n < min_pre + min_post + 10:
            continue

        # Null single-rate binomial log-likelihood
        p0 = np.clip(w.mean(), 1e-6, 1 - 1e-6)
        ll0 = float(np.sum(w * np.log(p0) + (1 - w) * np.log(1 - p0)))

        best_llr = -1.0
        best_tau = -1
        best_pre = 0.0
        best_post = 0.0

        csum = np.concatenate([[0.0], np.cumsum(w)])
        for tau in range(min_pre, n - min_post):
            n1 = tau
            n2 = n - tau
            p1 = np.clip(csum[tau] / n1, 1e-6, 1 - 1e-6)
            p2 = np.clip((csum[n] - csum[tau]) / n2, 1e-6, 1 - 1e-6)
            if p2 <= p1:
                continue
            ll1 = csum[tau] * np.log(p1) + (n1 - csum[tau]) * np.log(1 - p1)
            ll2 = (csum[n] - csum[tau]) * np.log(p2) + (n2 - (csum[n] - csum[tau])) * np.log(1 - p2)
            llr = float(2.0 * ((ll1 + ll2) - ll0))
            if llr > best_llr:
                best_llr = llr
                best_tau = int(g["round_index"].iloc[tau])
                best_pre = float(p1)
                best_post = float(p2)

        is_aha = bool(best_tau > 0 and (best_post - best_pre) >= min_jump and best_post >= 0.65 and best_llr >= 15.0)
        cp_rows.append(
            {
                "player_id": pid,
                "bot_strategy": g["bot_strategy"].iloc[0],
                "tau_round": best_tau,
                "pre_win_rate": best_pre,
                "post_win_rate": best_post,
                "win_jump": best_post - best_pre,
                "llr_stat": best_llr,
                "is_aha_player": is_aha,
                "overall_win_rate": float(w.mean()),
                "overall_ml_acc": float(g["ml_correct"].mean()),
            }
        )

        if is_aha:
            # Normalize player's log-RT by their own median log-RT so we compare relative cognitive speedup/slowdown
            log_rt = np.log1p(np.clip(g["player_rt"].values.astype(float), 50.0, 15000.0))
            rt_rel = log_rt - np.nanmedian(log_rt)
            for idx_row in range(n):
                rel_t = int(g["round_index"].iloc[idx_row]) - best_tau
                if -30 <= rel_t <= 30:
                    aligned_rows.append(
                        {
                            "player_id": pid,
                            "rel_round": rel_t,
                            "win": float(w[idx_row]),
                            "ml_correct": float(g["ml_correct"].iloc[idx_row]),
                            "ml_ll": float(g["ml_ll"].iloc[idx_row]),
                            "log_rt_centered": float(rt_rel[idx_row]),
                            "raw_rt_ms": float(g["player_rt"].iloc[idx_row]),
                        }
                    )

    return pd.DataFrame(cp_rows), pd.DataFrame(aligned_rows)


def compute_bias_corrected_info_theory(
    trials: pd.DataFrame,
    n_perm: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute Miller-Madow & permutation-calibrated conditional entropies per player."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid, grp in trials.groupby("player_id"):
        g = grp.sort_values("round_index").reset_index(drop=True)
        g["prev_m"] = g["human_move"].shift(1)
        g["prev_om"] = g["opp_move"].shift(1)
        sub = g[(g["human_move"] >= 0) & (g["prev_m"] >= 0) & (g["prev_om"] >= 0)]
        y = sub["human_move"].values.astype(int)
        ctx_both = (sub["prev_m"].values.astype(int) * 3 + sub["prev_om"].values.astype(int))
        n = len(y)

        def plugin_h_cond(y_arr, ctx_arr):
            h = 0.0
            for c in range(9):
                m = ctx_arr == c
                nc = m.sum()
                if nc == 0:
                    continue
                cnt = np.bincount(y_arr[m], minlength=3)
                p = cnt / nc
                h += (nc / len(y_arr)) * (-np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))
            return float(h)

        c_marg = np.bincount(y, minlength=3)
        p_marg = c_marg / n
        h_marg = float(-np.sum(p_marg * np.log2(np.clip(p_marg, 1e-12, 1.0))))
        # Miller-Madow correction for 3-class marginal: +(K-1)/(2*n*ln2)
        h_marg_mm = min(np.log2(3.0), h_marg + (np.sum(c_marg > 0) - 1) / (2.0 * n * np.log(2.0)))

        h_cond_raw = plugin_h_cond(y, ctx_both)
        # Permutation null for finite-sample conditional entropy bias under temporal independence
        perm_hs = [plugin_h_cond(rng.permutation(y), ctx_both) for _ in range(n_perm)]
        h_perm_mean = float(np.mean(perm_hs))
        finite_bias = h_marg - h_perm_mean
        h_cond_debias = min(h_marg_mm, h_cond_raw + finite_bias)
        mi_debias = max(0.0, h_marg_mm - h_cond_debias)

        rows.append(
            {
                "player_id": pid,
                "bot_strategy": g["bot_strategy"].iloc[0],
                "h_marginal_mm_bits": float(h_marg_mm),
                "h_cond_both_raw_bits": float(h_cond_raw),
                "h_cond_both_debiased_bits": float(h_cond_debias),
                "mi_both_debiased_bits": float(mi_debias),
                "finite_sample_bias_bits": float(finite_bias),
            }
        )
    return pd.DataFrame(rows)


def cluster_player_phenotypes(
    eda_df: pd.DataFrame,
    oof_player_df: pd.DataFrame,
    player_meta: pd.DataFrame,
    seed: int = 42,
    n_clusters: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Unsupervised GMM & K-Means clustering on behavioral signatures + post-hoc survey validation."""
    df = eda_df.merge(
        oof_player_df[["player_id", "accuracy", "log_loss"]].rename(
            columns={"accuracy": "oof_ml_acc", "log_loss": "oof_ml_ll"}
        ),
        on="player_id",
        how="inner",
    )
    survey_cols = [c for c in player_meta.columns if c.startswith("survey_q")]
    df = df.merge(player_meta[["player_id"] + survey_cols], on="player_id", how="left")

    # Behavioral clustering features (strictly behavioral, NO survey cols, NO bot_strategy!)
    cluster_feats = [
        "h_marginal",
        "mi_both",
        "lz_complexity_norm",
        "win_stay",
        "loss_stay",
        "loss_up",
        "stay_rate",
        "win_rate",
        "median_rt",
    ]
    X = df[cluster_feats].fillna(df[cluster_feats].median()).values
    X_s = StandardScaler().fit_transform(X)

    model_sel = []
    best_k = n_clusters
    best_sil = -1.0
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, n_init=30, random_state=seed)
        lbl = km.fit_predict(X_s)
        sil = float(silhouette_score(X_s, lbl))
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=10, random_state=seed).fit(X_s)
        bic = float(gmm.bic(X_s))
        model_sel.append({"k": k, "kmeans_silhouette": sil, "gmm_bic": bic})
        if k in (3, 4) and sil > best_sil:
            best_sil = sil
            best_k = k

    # Fit final K-Means with configured n_clusters (default k=3; also record k=2..5 scores)
    final_k = int(n_clusters)
    km_final = KMeans(n_clusters=final_k, n_init=50, random_state=seed)
    raw_lbl = km_final.fit_predict(X_s)

    # Order clusters deterministically by mean win_rate descending (0=Pattern Exploiters, 1=Intermediate/Heuristic, 2=Near-Random/Strugglers)
    df["cluster_raw"] = raw_lbl
    order_map = (
        df.groupby("cluster_raw")["oof_ml_acc"].mean().sort_values(ascending=False).index.tolist()
    )
    remap = {old: new for new, old in enumerate(order_map)}
    df["cluster_id"] = df["cluster_raw"].map(remap)

    # 2D PCA coordinates for clean plotting
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(X_s)
    df["pca_1"] = pcs[:, 0]
    df["pca_2"] = pcs[:, 1]

    summary_cols = cluster_feats + ["oof_ml_acc", "oof_ml_ll"] + survey_cols
    cluster_summary = df.groupby("cluster_id")[summary_cols].agg(["count", "mean", "std"])
    # Flatten summary
    flat_rows = []
    for cid, g in df.groupby("cluster_id"):
        row = {"cluster_id": int(cid), "n_players": int(len(g))}
        for c in summary_cols:
            row[f"{c}_mean"] = float(g[c].mean())
        flat_rows.append(row)
    summary_df = pd.DataFrame(flat_rows)

    # Kruskal-Wallis test across clusters on held-out survey Q4 (perceived opponent pattern!) & ML predictability
    kw_tests = {}
    for col in ["oof_ml_acc", "oof_ml_ll"] + survey_cols:
        groups = [g[col].dropna().values for _, g in df.groupby("cluster_id")]
        if all(len(a) >= 3 for a in groups):
            stat_v, p_v = stats.kruskal(*groups)
            kw_tests[col] = {"kruskal_H": float(stat_v), "p_value": float(p_v)}

    meta = {
        "cluster_features": cluster_feats,
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "k_selection": model_sel,
        "selected_k": final_k,
        "kruskal_wallis_tests": kw_tests,
    }
    return df, summary_df, meta
