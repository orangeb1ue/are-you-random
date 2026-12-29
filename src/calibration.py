"""Probability calibration and simplex ensembling shared by research and Arena.

Provides a single canonical implementation of:
  - Post-hoc temperature scaling (fit on Validation, applied to Val/Test or live Arena)
  - Simplex convex combination ensembling optimized for multi-class log loss on Validation
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss

from src.metrics import normalize_probs


def fit_temperature_scaling(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit a single scalar temperature T > 0 minimizing log loss on validation probabilities."""
    p = normalize_probs(probs_val)
    logits = np.log(p)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        q = exp_s / exp_s.sum(axis=1, keepdims=True)
        return float(log_loss(y_val, np.clip(q, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(nll, x0=[0.0], method="BFGS")
    return float(np.exp(res.x[0]))


def apply_temperature_scaling(
    probs: np.ndarray,
    temp: float,
    min_temp: float = 1e-6,
) -> np.ndarray:
    """Apply temperature scaling to a 1D probability vector (3,) or 2D batch (N, 3)."""
    arr = np.asarray(probs, dtype=np.float64)
    is_1d = arr.ndim == 1
    t = max(float(min_temp), float(temp))
    if is_1d:
        p = np.clip(arr, 1e-6, 1.0)
        p = p / p.sum()
        logits = np.log(p) / t
        logits -= logits.max()
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum()

    p = normalize_probs(arr)
    logits = np.log(p) / t
    logits -= logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def fit_simplex_ensemble(
    probs_list_val: Sequence[np.ndarray],
    y_val: np.ndarray,
) -> np.ndarray:
    """Optimize non-negative weights summing to 1 minimizing multi-class log loss on Val."""
    k = len(probs_list_val)
    if k == 0:
        raise ValueError("probs_list_val must be non-empty")

    def obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        blend = sum(w[i] * probs_list_val[i] for i in range(k))
        return float(log_loss(y_val, np.clip(blend, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(obj, x0=np.zeros(k), method="BFGS")
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


def blend_probabilities(
    probs_list: Sequence[np.ndarray],
    weights: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute a convex combination of probability arrays with given weights."""
    w = np.asarray(weights, dtype=np.float64)
    return sum(float(wi) * np.asarray(p, dtype=np.float64) for wi, p in zip(w, probs_list))
