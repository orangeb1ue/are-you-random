"""Baseline and Markov / Variable-Order Markov models for causal RPS prediction.

Every baseline produces valid 3-class probability distributions strictly using
information available before round t, evaluated on identical player-grouped splits.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class UniformBaseline:
    name = "Uniform Random"

    def fit(self, df: pd.DataFrame) -> "UniformBaseline":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full((len(df), 3), 1.0 / 3.0, dtype=np.float64)


class GlobalPriorBaseline:
    name = "Global Empirical Prior"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.prior_ = np.full(3, 1.0 / 3.0)

    def fit(self, df: pd.DataFrame) -> "GlobalPriorBaseline":
        valid = df.loc[df["is_valid_target"], "human_move"].values.astype(int)
        counts = np.bincount(valid, minlength=3).astype(float)
        self.prior_ = (counts + self.alpha) / (counts.sum() + 3.0 * self.alpha)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.prior_, (len(df), 1))


class PlayerOnlineFreqBaseline:
    """Strictly causal per-player running marginal frequency (Dirichlet-smoothed)."""

    name = "Player Online Frequency"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, df: pd.DataFrame) -> "PlayerOnlineFreqBaseline":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        # Uses precomputed strictly causal g1_own_freq_{0,1,2} from features.py
        if all(f"g1_own_freq_{m}" in df.columns for m in range(3)):
            return df[[f"g1_own_freq_{m}" for m in range(3)]].values.astype(np.float64)
        raise KeyError("Expected causal g1_own_freq_{0,1,2} columns.")


class WSLSRuleBaseline:
    """Population Win-Stay / Lose-Shift / Tie-Transition baseline learned on train players."""

    name = "WSLS Heuristic Rule"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.trans_table_ = np.full((3, 3), 1.0 / 3.0)  # [prev_outcome, self_transition]

    def fit(self, df: pd.DataFrame) -> "WSLSRuleBaseline":
        counts = np.zeros((3, 3), dtype=float)
        ref = df["ref_move"].values.astype(int)
        y = df["human_move"].values.astype(int)
        valid = df["is_valid_target"].values & (ref >= 0)
        # Reconstruct prev_outcome from causal one-hot columns
        prev_oc = np.full(len(df), -1, dtype=int)
        for k in range(3):
            prev_oc[df[f"g3_oc_lag1_o{k}"].values > 0.5] = k
        mask = valid & (prev_oc >= 0)
        delta = (y[mask] - ref[mask]) % 3
        for o_val, d_val in zip(prev_oc[mask], delta):
            counts[o_val, d_val] += 1.0
        self.trans_table_ = (counts + self.alpha) / (counts.sum(axis=1, keepdims=True) + 3.0 * self.alpha)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = np.full((len(df), 3), 1.0 / 3.0, dtype=np.float64)
        ref = df["ref_move"].values.astype(int)
        prev_oc = np.full(len(df), -1, dtype=int)
        for k in range(3):
            prev_oc[df[f"g3_oc_lag1_o{k}"].values > 0.5] = k
        for i in range(len(df)):
            if ref[i] >= 0 and prev_oc[i] >= 0:
                p_tr = self.trans_table_[prev_oc[i]]
                for d in range(3):
                    probs[i, (ref[i] + d) % 3] = p_tr[d]
        return probs


class PopulationMarkovChain:
    """Population Markov chain of order k over joint (own_move, opp_move) or own_move states."""

    def __init__(self, order: int = 1, include_opp: bool = False, alpha: float = 1.0, name: str | None = None):
        self.order = order
        self.include_opp = include_opp
        self.alpha = alpha
        self.name = name or f"Markov-{order} ({'Joint' if include_opp else 'Own'})"
        self.counts_: Dict[Tuple, np.ndarray] = {}
        self.backoff_prior_ = np.full(3, 1.0 / 3.0)

    def _extract_contexts(self, df: pd.DataFrame) -> List[Tuple]:
        n = len(df)
        own_lags = []
        opp_lags = []
        for lag in range(1, self.order + 1):
            m_arr = np.full(n, -1, dtype=int)
            for m in range(3):
                m_arr[df[f"g1_own_lag{lag}_m{m}"].values > 0.5] = m
            own_lags.append(m_arr)
            if self.include_opp:
                o_arr = np.full(n, -1, dtype=int)
                for m in range(3):
                    o_arr[df[f"g2_opp_lag{lag}_m{m}"].values > 0.5] = m
                opp_lags.append(o_arr)

        if self.include_opp:
            cols = [val for pair in zip(own_lags, opp_lags) for val in pair]
        else:
            cols = own_lags
        return list(zip(*cols))

    def fit(self, df: pd.DataFrame) -> "PopulationMarkovChain":
        valid = df["is_valid_target"].values
        y = df["human_move"].values.astype(int)
        ctxs = self._extract_contexts(df)
        c_dict: Dict[Tuple, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
        tot = np.zeros(3, dtype=float)
        for i in range(len(df)):
            if valid[i]:
                c_dict[ctxs[i]][y[i]] += 1.0
                tot[y[i]] += 1.0
        self.counts_ = dict(c_dict)
        self.backoff_prior_ = (tot + self.alpha) / (tot.sum() + 3.0 * self.alpha)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        ctxs = self._extract_contexts(df)
        probs = np.empty((len(df), 3), dtype=np.float64)
        for i, ctx in enumerate(ctxs):
            c = self.counts_.get(ctx)
            if c is None:
                probs[i] = self.backoff_prior_
            else:
                probs[i] = (c + self.alpha * 3.0 * self.backoff_prior_) / (c.sum() + 3.0 * self.alpha)
        return probs


class VariableOrderMarkovModel:
    """Interpolated Variable-Order Markov Model (VMM) with Z3-relative contexts.

    Combines population-learned conditional distributions across orders k = 0, 1, 2, 3
    using Dirichlet-hierarchical backoff:
      order 0: global transition prior
      order 1: (prev_outcome)
      order 2: (prev_outcome, prev_own_trans, prev_opp_trans)
      order 3: (prev_outcome, prev_own_trans, prev_opp_trans, lag2_outcome, lag2_own_trans)
    """

    name = "Variable-Order Markov (VMM-Z3)"

    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha
        self.tables_: List[Dict[Tuple, np.ndarray]] = []
        self.prior_ = np.full(3, 1.0 / 3.0)

    def _get_hier_contexts(self, df: pd.DataFrame) -> List[List[Tuple]]:
        n = len(df)

        def decode(prefix: str) -> np.ndarray:
            arr = np.full(n, -1, dtype=int)
            for k in range(3):
                arr[df[f"{prefix}{k}"].values > 0.5] = k
            return arr

        oc1 = decode("g3_oc_lag1_o")
        oc2 = decode("g3_oc_lag2_o")
        tr1 = decode("g1_own_tr_lag1_d")
        tr2 = decode("g1_own_tr_lag2_d")
        otr1 = decode("g2_opp_tr_lag1_d")
        ctr1 = decode("g2_cross_tr_lag1_d")

        c1 = [(int(a),) for a in oc1]
        c2 = [(int(a), int(b), int(c)) for a, b, c in zip(oc1, tr1, otr1)]
        c3 = [(int(a), int(b), int(c), int(d), int(e)) for a, b, c, d, e in zip(oc1, tr1, otr1, ctr1, oc2)]
        c4 = [
            (int(a), int(b), int(c), int(d), int(e), int(f))
            for a, b, c, d, e, f in zip(oc1, tr1, otr1, ctr1, oc2, tr2)
        ]
        return [c1, c2, c3, c4]

    def fit(self, df: pd.DataFrame) -> "VariableOrderMarkovModel":
        ref = df["ref_move"].values.astype(int)
        y = df["human_move"].values.astype(int)
        valid = df["is_valid_target"].values & (ref >= 0)
        delta = (y - ref) % 3
        ctxs_all = self._get_hier_contexts(df)

        tot = np.zeros(3, dtype=float)
        tables = [defaultdict(lambda: np.zeros(3, dtype=float)) for _ in range(4)]
        for i in range(len(df)):
            if valid[i]:
                d = int(delta[i])
                tot[d] += 1.0
                for lvl in range(4):
                    tables[lvl][ctxs_all[lvl][i]][d] += 1.0

        self.prior_ = (tot + 1.0) / (tot.sum() + 3.0)
        self.tables_ = [dict(t) for t in tables]
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        ref = df["ref_move"].values.astype(int)
        ctxs_all = self._get_hier_contexts(df)
        probs = np.full((len(df), 3), 1.0 / 3.0, dtype=np.float64)
        a = self.alpha
        for i in range(len(df)):
            if ref[i] < 0:
                continue
            p = self.prior_.copy()
            for lvl in range(4):
                c = self.tables_[lvl].get(ctxs_all[lvl][i])
                if c is not None:
                    p = (c + a * p) / (c.sum() + a)
            for d in range(3):
                probs[i, (ref[i] + d) % 3] = p[d]
        return probs


class OnlineIndividualVMM:
    """Strictly causal per-player Online Variable-Order Markov Model (no cross-player training).

    Adapts to each individual player strictly from their own prior rounds 1..t-1 using
    hierarchical Dirichlet smoothing across:
      level 0: uniform
      level 1: player's own transition frequency P(delta)
      level 2: player's outcome-conditioned transition P(delta | prev_outcome)
      level 3: player's joint context P(delta | prev_outcome, prev_own_tr)
      level 4: player's opp-move-conditioned transition P(delta_opp | prev_opp_tr)
    """

    name = "Online Individual VMM (Per-Player)"

    def __init__(self, alpha: float = 1.5):
        self.alpha = alpha

    def fit(self, df: pd.DataFrame) -> "OnlineIndividualVMM":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = np.full((len(df), 3), 1.0 / 3.0, dtype=np.float64)
        # Preserve original row order via index mapping
        for _, grp in df.groupby("player_id", sort=False):
            grp_s = grp.sort_values("round_index")
            idxs = grp_s.index.values
            hm = grp_s["human_move"].values.astype(int)
            om = grp_s["opp_move"].values.astype(int)
            oc = grp_s["outcome"].values.astype(int)

            c_marg = np.zeros(3, dtype=float)
            c_tr = np.zeros(3, dtype=float)
            c_oc_tr = np.zeros((3, 3), dtype=float)
            c_pair_tr = defaultdict(lambda: np.zeros(3, dtype=float))
            c_opp_ref = defaultdict(lambda: np.zeros(3, dtype=float))

            last_hm = -1
            last_om = -1
            last_oc = -1
            last_tr = -1
            last_otr = -1
            a = self.alpha

            for pos in range(len(grp_s)):
                row_idx = idxs[pos]
                # Predict BEFORE observing pos
                p_m = (c_marg + a) / (c_marg.sum() + 3.0 * a)
                if last_hm >= 0:
                    p_tr = (c_tr + a) / (c_tr.sum() + 3.0 * a)
                    if last_oc >= 0:
                        p_tr = (c_oc_tr[last_oc] + a * p_tr) / (c_oc_tr[last_oc].sum() + a)
                    if last_oc >= 0 and last_tr >= 0:
                        c3 = c_pair_tr[(last_oc, last_tr)]
                        p_tr = (c3 + a * p_tr) / (c3.sum() + a)

                    p_abs_self = np.empty(3, dtype=np.float64)
                    for d in range(3):
                        p_abs_self[(last_hm + d) % 3] = p_tr[d]

                    # Also combine opponent-referenced transition if available
                    if last_om >= 0 and last_otr >= 0:
                        co = c_opp_ref[(last_otr,)]
                        p_opp_d = (co + a * (1.0 / 3.0)) / (co.sum() + a)
                        p_abs_opp = np.empty(3, dtype=np.float64)
                        for d in range(3):
                            p_abs_opp[(last_om + d) % 3] = p_opp_d[d]
                        p_pred = 0.45 * p_abs_self + 0.40 * p_abs_opp + 0.15 * p_m
                    else:
                        p_pred = 0.80 * p_abs_self + 0.20 * p_m
                else:
                    p_pred = p_m

                probs[row_idx] = p_pred / p_pred.sum()

                # Now update state with round pos
                cur_hm, cur_om, cur_oc = hm[pos], om[pos], oc[pos]
                cur_tr = (cur_hm - last_hm) % 3 if (cur_hm >= 0 and last_hm >= 0) else -1
                cur_otr = (cur_om - last_om) % 3 if (cur_om >= 0 and last_om >= 0) else -1
                cur_opp_ref = (cur_hm - last_om) % 3 if (cur_hm >= 0 and last_om >= 0) else -1

                if cur_hm >= 0:
                    c_marg[cur_hm] += 1.0
                if cur_tr >= 0:
                    c_tr[cur_tr] += 1.0
                    if last_oc >= 0:
                        c_oc_tr[last_oc, cur_tr] += 1.0
                        if last_tr >= 0:
                            c_pair_tr[(last_oc, last_tr)][cur_tr] += 1.0
                if cur_opp_ref >= 0 and last_otr >= 0:
                    c_opp_ref[(last_otr,)][cur_opp_ref] += 1.0

                if cur_hm >= 0:
                    last_hm = cur_hm
                if cur_om >= 0:
                    last_om = cur_om
                last_oc = cur_oc
                last_tr = cur_tr
                last_otr = cur_otr

        return probs
