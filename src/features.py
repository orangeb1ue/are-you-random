"""Strict causal feature engineering for RPS next-move prediction.

Guarantees:
1. Every feature at round t uses STRICTLY rounds 1 .. t-1 (never round t or later).
2. NEVER uses forbidden columns: `bot_strategy`, `player_id`, `game_id`, `player_rt[t]`,
   `outcome_viewtime[t]`, `outcome[t]`, `player_points[t]`, or post-experiment surveys.
3. Supports both:
   - Standard Absolute-Frame features predicting y_t in {0:R, 1:P, 2:S}
   - Z3-Equivariant Relative-Frame features predicting delta_t = (a_t - ref_move) mod 3
     in {0:stay, 1:up(+), 2:down(-)}, invariant to cyclic permutation R->P->S->R.
4. Includes automated causal invariance verification (`verify_strict_causality`).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FORBIDDEN_SUBSTRINGS = (
    "bot_strategy",
    "player_id",
    "game_id",
    "survey_",
    "free_resp",
    "human_move_str",
    "opp_move_str",
    "outcome_str",
)


def _entropy3(p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def _compute_player_causal_features(
    g: pd.DataFrame,
    window: int = 10,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Compute strictly causal features for a single player's chronological game sequence."""
    g = g.sort_values("round_index").reset_index(drop=True)
    n = len(g)

    hm = g["human_move"].values.astype(int)          # -1 if timeout, else 0,1,2
    om = g["opp_move"].values.astype(int)            # -1 if timeout, else 0,1,2
    oc = g["outcome"].values.astype(int)             # 0=loss, 1=tie, 2=win
    rt = g["player_rt"].values.astype(float)
    vt = g["outcome_viewtime"].values.astype(float)
    pts = g["player_points"].values.astype(float)
    ridx = g["round_index"].values.astype(int)

    # Pre-allocate arrays for speed & clarity
    rows: List[Dict[str, float]] = []

    # Causal online state accumulators (updated ONLY AFTER generating features for round i!)
    own_counts = np.zeros(3, dtype=float)
    opp_counts = np.zeros(3, dtype=float)
    own_trans_counts = np.zeros(3, dtype=float)
    opp_self_trans_counts = np.zeros(3, dtype=float)     # (b_k - b_{k-1}) mod 3
    opp_vs_hum_trans_counts = np.zeros(3, dtype=float)   # (b_k - a_{k-1}) mod 3
    opp_oc_trans_counts = np.zeros((3, 3), dtype=float)  # [prev_outcome, opp_self_trans]
    hum_oc_trans_counts = np.zeros((3, 3), dtype=float)  # [prev_outcome, hum_self_trans]
    hum_oc_opp_trans_counts = np.zeros((3, 3), dtype=float)  # [prev_outcome, (a_k - b_{k-1}) mod 3]

    # Rolling windows stored as lists
    own_hist: List[int] = []
    opp_hist: List[int] = []
    oc_hist: List[int] = []
    own_tr_hist: List[int] = []
    opp_tr_hist: List[int] = []
    cross_tr_hist: List[int] = []     # (a_k - b_{k-1}) mod 3
    opp_cross_tr_hist: List[int] = [] # (b_k - a_{k-1}) mod 3
    rt_hist: List[float] = []
    vt_hist: List[float] = []

    # Causal tracking of human's alignment with 3 inferred opponent-counter best responses
    br_self_align_hist: List[float] = []
    br_opp_align_hist: List[float] = []
    br_oc_align_hist: List[float] = []

    win_count = 0.0
    loss_count = 0.0
    tie_count = 0.0
    cum_points = 0.0
    own_streak = 0
    opp_streak = 0
    oc_streak = 0
    last_valid_own = -1
    last_valid_opp = -1
    rounds_since_timeout = 999

    # Running RT stats (Welford-like via sums)
    rt_log_sum = 0.0
    rt_log_sq_sum = 0.0
    rt_valid_n = 0

    for i in range(n):
        f: Dict[str, float] = {}

        # Reference move for Z3 equivariance (strictly past: last valid own move before round i)
        ref_move = last_valid_own
        f["ref_move"] = float(ref_move)

        # ---- G4: Temporal context ----
        t = ridx[i]
        f["g4_round_norm"] = t / 300.0
        f["g4_log_round"] = float(np.log1p(t))
        f["g4_is_early"] = 1.0 if t <= 30 else 0.0
        f["g4_is_late"] = 1.0 if t > 200 else 0.0
        f["g4_rounds_since_timeout"] = float(min(rounds_since_timeout, 50)) / 50.0

        # ---- G1: Own history (lags, frequencies, transitions, streak, entropy) ----
        own_p = (own_counts + alpha) / (own_counts.sum() + 3.0 * alpha)
        for m in range(3):
            f[f"g1_own_freq_{m}"] = float(own_p[m])
        f["g1_own_entropy"] = _entropy3(own_p)

        # Short-window (last 10 valid) own frequency
        recent_own = [x for x in own_hist[-10:] if x >= 0]
        rec_own_c = np.bincount(recent_own, minlength=3).astype(float) if recent_own else np.zeros(3)
        rec_own_p = (rec_own_c + 0.5) / (rec_own_c.sum() + 1.5)
        for m in range(3):
            f[f"g1_own_rec10_freq_{m}"] = float(rec_own_p[m])
        f["g1_own_rec10_entropy"] = _entropy3(rec_own_p)

        own_tr_p = (own_trans_counts + alpha) / (own_trans_counts.sum() + 3.0 * alpha)
        for d in range(3):
            f[f"g1_own_trans_freq_{d}"] = float(own_tr_p[d])
        f["g1_own_trans_entropy"] = _entropy3(own_tr_p)

        # Recent 15 own transitions
        rec_tr = [x for x in own_tr_hist[-15:] if x >= 0]
        rec_tr_c = np.bincount(rec_tr, minlength=3).astype(float) if rec_tr else np.zeros(3)
        rec_tr_p = (rec_tr_c + 0.5) / (rec_tr_c.sum() + 1.5)
        for d in range(3):
            f[f"g1_own_rec15_trans_{d}"] = float(rec_tr_p[d])

        f["g1_own_streak"] = float(min(own_streak, 10))

        # Lags 1..window for own moves & own transitions
        for lag in range(1, window + 1):
            mv = own_hist[-lag] if len(own_hist) >= lag else -1
            tr = own_tr_hist[-lag] if len(own_tr_hist) >= lag else -1
            for m in range(3):
                f[f"g1_own_lag{lag}_m{m}"] = 1.0 if mv == m else 0.0
            for d in range(3):
                f[f"g1_own_tr_lag{lag}_d{d}"] = 1.0 if tr == d else 0.0

        # ---- G2a: Opponent raw history ----
        opp_p = (opp_counts + alpha) / (opp_counts.sum() + 3.0 * alpha)
        for m in range(3):
            f[f"g2_opp_freq_{m}"] = float(opp_p[m])
        f["g2_opp_entropy"] = _entropy3(opp_p)

        recent_opp = [x for x in opp_hist[-10:] if x >= 0]
        rec_opp_c = np.bincount(recent_opp, minlength=3).astype(float) if recent_opp else np.zeros(3)
        rec_opp_p = (rec_opp_c + 0.5) / (rec_opp_c.sum() + 1.5)
        for m in range(3):
            f[f"g2_opp_rec10_freq_{m}"] = float(rec_opp_p[m])

        f["g2_opp_streak"] = float(min(opp_streak, 10))

        for lag in range(1, window + 1):
            omv = opp_hist[-lag] if len(opp_hist) >= lag else -1
            otr = opp_tr_hist[-lag] if len(opp_tr_hist) >= lag else -1
            ctr = cross_tr_hist[-lag] if len(cross_tr_hist) >= lag else -1
            for m in range(3):
                f[f"g2_opp_lag{lag}_m{m}"] = 1.0 if omv == m else 0.0
            for d in range(3):
                f[f"g2_opp_tr_lag{lag}_d{d}"] = 1.0 if otr == d else 0.0
            if lag <= 5:
                for d in range(3):
                    f[f"g2_cross_tr_lag{lag}_d{d}"] = 1.0 if ctr == d else 0.0

        # ---- G2b: Causal Theory-of-Mind / Online Opponent-Pattern Inference ----
        # Strictly computed from rounds 1..i-1 (NO bot_strategy label!)
        p_opp_self_tr = (opp_self_trans_counts + alpha) / (opp_self_trans_counts.sum() + 3.0 * alpha)
        p_opp_vs_hum = (opp_vs_hum_trans_counts + alpha) / (opp_vs_hum_trans_counts.sum() + 3.0 * alpha)
        prev_oc = oc_hist[-1] if len(oc_hist) >= 1 else -1
        if prev_oc >= 0:
            p_opp_oc_tr = (opp_oc_trans_counts[prev_oc] + alpha) / (opp_oc_trans_counts[prev_oc].sum() + 3.0 * alpha)
        else:
            p_opp_oc_tr = np.full(3, 1.0 / 3.0)

        for d in range(3):
            f[f"g2tom_opp_self_tr_p{d}"] = float(p_opp_self_tr[d])
            f[f"g2tom_opp_vshum_tr_p{d}"] = float(p_opp_vs_hum[d])
            f[f"g2tom_opp_oc_tr_p{d}"] = float(p_opp_oc_tr[d])

        # Predicted best-response move distributions against each inferred opponent rule
        # If opp next move is predicted to have dist q(m), then playing (m+1)%3 beats m!
        br_self_probs = np.full(3, 1.0 / 3.0)
        if last_valid_opp >= 0:
            for d in range(3):
                pred_opp_m = (last_valid_opp + d) % 3
                br_m = (pred_opp_m + 1) % 3
                br_self_probs[br_m] = p_opp_self_tr[d]

        br_opp_probs = np.full(3, 1.0 / 3.0)
        if last_valid_own >= 0:
            for d in range(3):
                pred_opp_m = (last_valid_own + d) % 3
                br_m = (pred_opp_m + 1) % 3
                br_opp_probs[br_m] = p_opp_vs_hum[d]

        br_oc_probs = np.full(3, 1.0 / 3.0)
        if last_valid_opp >= 0 and prev_oc >= 0:
            for d in range(3):
                pred_opp_m = (last_valid_opp + d) % 3
                br_m = (pred_opp_m + 1) % 3
                br_oc_probs[br_m] = p_opp_oc_tr[d]

        for m in range(3):
            f[f"g2tom_br_self_p{m}"] = float(br_self_probs[m])
            f[f"g2tom_br_opp_p{m}"] = float(br_opp_probs[m])
            f[f"g2tom_br_oc_p{m}"] = float(br_oc_probs[m])

        # Strength (predictability) of opponent's inferred patterns
        f["g2tom_opp_self_strength"] = float(p_opp_self_tr.max() - 1.0 / 3.0)
        f["g2tom_opp_vshum_strength"] = float(p_opp_vs_hum.max() - 1.0 / 3.0)
        f["g2tom_opp_oc_strength"] = float(p_opp_oc_tr.max() - 1.0 / 3.0)

        # Human's causal recent alignment with each best-response rule (last 15 rounds)
        align_self = float(np.mean(br_self_align_hist[-15:])) if br_self_align_hist else (1.0 / 3.0)
        align_opp = float(np.mean(br_opp_align_hist[-15:])) if br_opp_align_hist else (1.0 / 3.0)
        align_oc = float(np.mean(br_oc_align_hist[-15:])) if br_oc_align_hist else (1.0 / 3.0)
        f["g2tom_hum_align_self15"] = align_self
        f["g2tom_hum_align_opp15"] = align_opp
        f["g2tom_hum_align_oc15"] = align_oc

        # Alignment-weighted composite causal ToM prediction distribution!
        w_s = max(0.0, align_self - 1.0 / 3.0) * f["g2tom_opp_self_strength"]
        w_o = max(0.0, align_opp - 1.0 / 3.0) * f["g2tom_opp_vshum_strength"]
        w_c = max(0.0, align_oc - 1.0 / 3.0) * f["g2tom_opp_oc_strength"]
        w_tot = w_s + w_o + w_c
        if w_tot > 1e-6:
            br_mix = (w_s * br_self_probs + w_o * br_opp_probs + w_c * br_oc_probs) / w_tot
        else:
            br_mix = np.full(3, 1.0 / 3.0)
        for m in range(3):
            f[f"g2tom_br_mix_p{m}"] = float(br_mix[m])
        f["g2tom_br_mix_weight"] = float(w_tot)

        # ---- G3: Outcome feedback & WSLS ----
        total_oc = win_count + loss_count + tie_count
        f["g3_cum_win_rate"] = (win_count + 1.0) / (total_oc + 3.0)
        f["g3_cum_loss_rate"] = (loss_count + 1.0) / (total_oc + 3.0)
        f["g3_cum_points_norm"] = cum_points / max(1.0, float(t))

        rec_oc = oc_hist[-10:]
        f["g3_rec10_win_rate"] = (sum(1 for x in rec_oc if x == 2) + 0.5) / (len(rec_oc) + 1.5)
        f["g3_rec10_loss_rate"] = (sum(1 for x in rec_oc if x == 0) + 0.5) / (len(rec_oc) + 1.5)
        f["g3_oc_streak"] = float(min(oc_streak, 10))

        for lag in range(1, window + 1):
            o_val = oc_hist[-lag] if len(oc_hist) >= lag else -1
            for k in range(3):
                f[f"g3_oc_lag{lag}_o{k}"] = 1.0 if o_val == k else 0.0

        # Player's causal empirical WSLS conditional transition probs given prev_oc
        if prev_oc >= 0:
            p_wsls = (hum_oc_trans_counts[prev_oc] + alpha) / (hum_oc_trans_counts[prev_oc].sum() + 3.0 * alpha)
            p_wsls_opp = (hum_oc_opp_trans_counts[prev_oc] + alpha) / (hum_oc_opp_trans_counts[prev_oc].sum() + 3.0 * alpha)
        else:
            p_wsls = np.full(3, 1.0 / 3.0)
            p_wsls_opp = np.full(3, 1.0 / 3.0)
        for d in range(3):
            f[f"g3_hum_wsls_self_p{d}"] = float(p_wsls[d])
            f[f"g3_hum_wsls_opp_p{d}"] = float(p_wsls_opp[d])

        # Project causal WSLS transition probabilities onto absolute moves {0, 1, 2}
        wsls_abs_p = np.full(3, 1.0 / 3.0)
        if last_valid_own >= 0:
            for d in range(3):
                wsls_abs_p[(last_valid_own + d) % 3] = p_wsls[d]
        for m in range(3):
            f[f"g3_wsls_abs_p{m}"] = float(wsls_abs_p[m])

        # Direct interaction indicator: (prev_own_move, prev_outcome) -> 9 binary features
        prev_own = own_hist[-1] if len(own_hist) >= 1 else -1
        for m in range(3):
            for k in range(3):
                f[f"g3_inter_own{m}_oc{k}"] = 1.0 if (prev_own == m and prev_oc == k) else 0.0

        # ---- G5: Strictly lagged cognitive tempo (RT & outcome viewtime from t-1, t-2) ----
        if len(rt_hist) >= 1 and np.isfinite(rt_hist[-1]):
            lrt1 = float(np.log1p(max(0.0, rt_hist[-1])))
            f["g5_log_rt_lag1"] = lrt1
            if rt_valid_n >= 3:
                rt_mean = rt_log_sum / rt_valid_n
                rt_var = max(1e-6, (rt_log_sq_sum / rt_valid_n) - rt_mean ** 2)
                f["g5_rt_zscore_lag1"] = float(np.clip((lrt1 - rt_mean) / np.sqrt(rt_var), -4.0, 4.0))
            else:
                f["g5_rt_zscore_lag1"] = 0.0
        else:
            f["g5_log_rt_lag1"] = 6.5
            f["g5_rt_zscore_lag1"] = 0.0

        if len(rt_hist) >= 2 and np.isfinite(rt_hist[-2]):
            f["g5_log_rt_lag2"] = float(np.log1p(max(0.0, rt_hist[-2])))
            f["g5_log_rt_diff"] = f["g5_log_rt_lag1"] - f["g5_log_rt_lag2"]
        else:
            f["g5_log_rt_lag2"] = f["g5_log_rt_lag1"]
            f["g5_log_rt_diff"] = 0.0

        rec_rts = [np.log1p(max(0.0, x)) for x in rt_hist[-5:] if np.isfinite(x)]
        f["g5_log_rt_mean5"] = float(np.mean(rec_rts)) if rec_rts else 6.5

        if len(vt_hist) >= 1 and np.isfinite(vt_hist[-1]):
            f["g5_log_vt_lag1"] = float(np.log1p(max(0.0, vt_hist[-1])))
        else:
            f["g5_log_vt_lag1"] = 6.5

        rows.append(f)

        # =====================================================================
        # CAUSAL UPDATE: Now observe round i's actual human move, opp move, outcome, RT!
        # =====================================================================
        cur_hm = hm[i]
        cur_om = om[i]
        cur_oc = oc[i]

        # Record alignment of cur_hm with the causal predictions made BEFORE round i
        if cur_hm >= 0 and last_valid_opp >= 0 and len(own_hist) >= 2:
            br_self_align_hist.append(1.0 if cur_hm == int(np.argmax(br_self_probs)) else 0.0)
            br_opp_align_hist.append(1.0 if cur_hm == int(np.argmax(br_opp_probs)) else 0.0)
            br_oc_align_hist.append(1.0 if cur_hm == int(np.argmax(br_oc_probs)) else 0.0)

        # Compute transitions observed at round i
        cur_own_tr = (cur_hm - last_valid_own) % 3 if (cur_hm >= 0 and last_valid_own >= 0) else -1
        cur_opp_tr = (cur_om - last_valid_opp) % 3 if (cur_om >= 0 and last_valid_opp >= 0) else -1
        cur_cross_tr = (cur_hm - last_valid_opp) % 3 if (cur_hm >= 0 and last_valid_opp >= 0) else -1
        cur_opp_cross_tr = (cur_om - last_valid_own) % 3 if (cur_om >= 0 and last_valid_own >= 0) else -1

        if cur_hm >= 0:
            own_counts[cur_hm] += 1.0
            own_streak = own_streak + 1 if (len(own_hist) >= 1 and own_hist[-1] == cur_hm) else 1
            rounds_since_timeout += 1
        else:
            own_streak = 0
            rounds_since_timeout = 0

        if cur_om >= 0:
            opp_counts[cur_om] += 1.0
            opp_streak = opp_streak + 1 if (len(opp_hist) >= 1 and opp_hist[-1] == cur_om) else 1
        else:
            opp_streak = 0

        if cur_oc >= 0:
            oc_streak = oc_streak + 1 if (len(oc_hist) >= 1 and oc_hist[-1] == cur_oc) else 1
            if cur_oc == 2:
                win_count += 1.0
            elif cur_oc == 0:
                loss_count += 1.0
            else:
                tie_count += 1.0

        if np.isfinite(pts[i]):
            cum_points += pts[i]

        if cur_own_tr >= 0:
            own_trans_counts[cur_own_tr] += 1.0
            if prev_oc >= 0:
                hum_oc_trans_counts[prev_oc, cur_own_tr] += 1.0

        if cur_cross_tr >= 0 and prev_oc >= 0:
            hum_oc_opp_trans_counts[prev_oc, cur_cross_tr] += 1.0

        if cur_opp_tr >= 0:
            opp_self_trans_counts[cur_opp_tr] += 1.0
            if prev_oc >= 0:
                opp_oc_trans_counts[prev_oc, cur_opp_tr] += 1.0

        if cur_opp_cross_tr >= 0:
            opp_vs_hum_trans_counts[cur_opp_cross_tr] += 1.0

        if cur_hm >= 0:
            last_valid_own = cur_hm
        if cur_om >= 0:
            last_valid_opp = cur_om

        own_hist.append(cur_hm)
        opp_hist.append(cur_om)
        oc_hist.append(cur_oc)
        own_tr_hist.append(cur_own_tr)
        opp_tr_hist.append(cur_opp_tr)
        cross_tr_hist.append(cur_cross_tr)
        opp_cross_tr_hist.append(cur_opp_cross_tr)
        rt_hist.append(rt[i])
        vt_hist.append(vt[i])

        if np.isfinite(rt[i]) and rt[i] > 0:
            lrt = float(np.log1p(rt[i]))
            rt_log_sum += lrt
            rt_log_sq_sum += lrt * lrt
            rt_valid_n += 1

    feat_df = pd.DataFrame(rows)
    return feat_df


def build_causal_features(
    trials: pd.DataFrame,
    window: int = 10,
    alpha: float = 1.0,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build full causal tabular feature matrix aligned 1-to-1 with `trials` (sorted by player_id, round_index)."""
    trials_sorted = trials.sort_values(["player_id", "round_index"]).reset_index(drop=True)
    parts = []
    for _, grp in trials_sorted.groupby("player_id", sort=False):
        parts.append(_compute_player_causal_features(grp, window=window, alpha=alpha))
    feat_df = pd.concat(parts, ignore_index=True)

    # Check forbidden columns
    for col in feat_df.columns:
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in col:
                raise AssertionError(f"Forbidden column detected in features: {col}")

    feature_cols = [c for c in feat_df.columns if c != "ref_move"]
    groups = {
        "G1_own_history": [c for c in feature_cols if c.startswith("g1_")],
        "G2a_opp_raw": [c for c in feature_cols if c.startswith("g2_")],
        "G2b_tom_causal": [c for c in feature_cols if c.startswith("g2tom_")],
        "G3_outcome_feedback": [c for c in feature_cols if c.startswith("g3_")],
        "G4_temporal_context": [c for c in feature_cols if c.startswith("g4_")],
        "G5_cognitive_rt": [c for c in feature_cols if c.startswith("g5_")],
    }
    assigned = sum(len(v) for v in groups.values())
    assert assigned == len(feature_cols), f"Unassigned feature columns: {len(feature_cols) - assigned}"

    out = pd.concat(
        [
            trials_sorted[
                [
                    "game_id",
                    "player_id",
                    "round_index",
                    "bot_strategy",
                    "human_move",
                    "opp_move",
                    "outcome",
                    "is_valid_target",
                ]
            ].reset_index(drop=True),
            feat_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return out, groups


def build_z3_equivariant_features(
    abs_df: pd.DataFrame,
    window: int = 10,
) -> Tuple[pd.DataFrame, List[str]]:
    """Construct strictly Z3-equivariant features and relative target delta_t = (a_t - ref_move) mod 3.

    Every feature in the returned matrix is invariant under cyclic relabeling (R->P->S->R).
    Absolute move one-hots and absolute probability vectors are rotated into the reference
    frame of `ref_move` (the player's last valid move before round t).
    """
    df = abs_df.copy()
    ref = df["ref_move"].values.astype(int)
    y_abs = df["human_move"].values.astype(int)

    # Relative target: delta_t = (y_abs - ref) mod 3
    y_rel = np.full(len(df), -1, dtype=int)
    valid = (y_abs >= 0) & (ref >= 0)
    y_rel[valid] = (y_abs[valid] - ref[valid]) % 3
    df["target_z3"] = y_rel

    z3_cols: Dict[str, np.ndarray] = {}

    def rotate_triplet(prefix: str, suffix_fmt: str = "{}") -> None:
        arr = np.column_stack(
            [df[f"{prefix}{suffix_fmt.format(m)}"].values for m in range(3)]
        )
        rot = np.full_like(arr, 1.0 / 3.0)
        for m in range(3):
            mask = ref == m
            if mask.any():
                # In relative frame d in {0,1,2}, absolute move is (m + d) % 3
                rot[mask, 0] = arr[mask, m]
                rot[mask, 1] = arr[mask, (m + 1) % 3]
                rot[mask, 2] = arr[mask, (m + 2) % 3]
        for d in range(3):
            z3_cols[f"z3_{prefix}d{d}"] = rot[:, d]

    # Rotate absolute probability vectors into relative frame
    rotate_triplet("g1_own_freq_")
    rotate_triplet("g1_own_rec10_freq_")
    rotate_triplet("g2_opp_freq_")
    rotate_triplet("g2_opp_rec10_freq_")
    rotate_triplet("g2tom_br_self_p")
    rotate_triplet("g2tom_br_opp_p")
    rotate_triplet("g2tom_br_oc_p")
    rotate_triplet("g2tom_br_mix_p")
    rotate_triplet("g3_wsls_abs_p")

    # Rotate lagged own and opponent move one-hots into relative differences (move_{t-k} - ref) mod 3
    for lag in range(1, window + 1):
        rotate_triplet(f"g1_own_lag{lag}_m")
        rotate_triplet(f"g2_opp_lag{lag}_m")

    # Directly keep all ALREADY Z3-invariant features (transitions, outcomes, entropies, streaks, temporal, RT, ToM strengths/alignments)
    invariant_prefixes = (
        "g1_own_entropy",
        "g1_own_rec10_entropy",
        "g1_own_trans_",
        "g1_own_rec15_trans_",
        "g1_own_streak",
        "g1_own_tr_lag",
        "g2_opp_entropy",
        "g2_opp_streak",
        "g2_opp_tr_lag",
        "g2_cross_tr_lag",
        "g2tom_opp_",
        "g2tom_hum_align_",
        "g2tom_br_mix_weight",
        "g3_cum_",
        "g3_rec10_",
        "g3_oc_",
        "g3_hum_wsls_",
        "g4_",
        "g5_",
    )
    for col in df.columns:
        if col.startswith(invariant_prefixes):
            z3_cols[col] = df[col].values

    z3_feat_df = pd.DataFrame(z3_cols, index=df.index)
    z3_feature_names = list(z3_feat_df.columns)
    meta_cols = [
        "game_id",
        "player_id",
        "round_index",
        "bot_strategy",
        "human_move",
        "opp_move",
        "outcome",
        "is_valid_target",
        "ref_move",
        "target_z3",
    ]
    out = pd.concat([df[meta_cols].reset_index(drop=True), z3_feat_df.reset_index(drop=True)], axis=1)
    return out, z3_feature_names


def z3_probs_to_absolute_probs(trans_probs: np.ndarray, ref_moves: np.ndarray) -> np.ndarray:
    """Map predicted relative transition probs P(delta_t in {0,1,2}) back to absolute P(a_t in {0,1,2})."""
    trans_probs = np.asarray(trans_probs, dtype=np.float64)
    ref_moves = np.asarray(ref_moves, dtype=int)
    abs_probs = np.full_like(trans_probs, 1.0 / 3.0)
    for m in range(3):
        mask = ref_moves == m
        if mask.any():
            abs_probs[mask, m] = trans_probs[mask, 0]
            abs_probs[mask, (m + 1) % 3] = trans_probs[mask, 1]
            abs_probs[mask, (m + 2) % 3] = trans_probs[mask, 2]
    return abs_probs


def verify_strict_causality(trials: pd.DataFrame, window: int = 10) -> Dict:
    """Automated unit test verifying that perturbing round t (or > t) NEVER alters features at round t."""
    sample_pid = trials["player_id"].iloc[0]
    g1 = trials.loc[trials["player_id"] == sample_pid].sort_values("round_index").reset_index(drop=True).copy()
    g2 = g1.copy()

    # Perturb moves, outcomes, and RTs from round index 50 onward (0-indexed row 49)
    cutoff = 49
    g2.loc[cutoff:, "human_move"] = (g2.loc[cutoff:, "human_move"] + 1) % 3
    g2.loc[cutoff:, "opp_move"] = (g2.loc[cutoff:, "opp_move"] + 2) % 3
    g2.loc[cutoff:, "outcome"] = (g2.loc[cutoff:, "outcome"] + 1) % 3
    g2.loc[cutoff:, "player_rt"] = g2.loc[cutoff:, "player_rt"] * 3.0 + 999.0
    g2.loc[cutoff:, "outcome_viewtime"] = g2.loc[cutoff:, "outcome_viewtime"] * 2.0 + 500.0

    f1 = _compute_player_causal_features(g1, window=window)
    f2 = _compute_player_causal_features(g2, window=window)

    # Features up to AND INCLUDING row `cutoff` MUST be bit-for-bit identical!
    diff_up_to_cutoff = np.max(np.abs(f1.iloc[: cutoff + 1].values - f2.iloc[: cutoff + 1].values))
    # Features AFTER `cutoff` (row cutoff + 1) SHOULD differ!
    diff_after_cutoff = np.max(np.abs(f1.iloc[cutoff + 1 :].values - f2.iloc[cutoff + 1 :].values))

    passed = bool(diff_up_to_cutoff == 0.0 and diff_after_cutoff > 0.0)
    if not passed:
        raise AssertionError(
            f"Causality check FAILED! diff_up_to_cutoff={diff_up_to_cutoff}, diff_after_cutoff={diff_after_cutoff}"
        )
    return {
        "causality_test_passed": passed,
        "max_abs_diff_up_to_perturbed_round": float(diff_up_to_cutoff),
        "max_abs_diff_after_perturbed_round": float(diff_after_cutoff),
    }
