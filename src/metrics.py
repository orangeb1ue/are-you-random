"""Multi-metric evaluation, probability calibration, and cluster-aware statistical testing.

All confidence intervals and hypothesis tests respect the hierarchical clustered structure
of repeated RPS play (300 correlated trials per player) by treating each player (or dyad)
as the independent statistical unit.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)


def normalize_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip and renormalize predicted 3-class probability distributions."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    p = p / p.sum(axis=1, keepdims=True)
    return p


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2.
    For 3-class uniform (1/3, 1/3, 1/3), Brier = (2/3)^2 + 2*(1/3)^2 = 6/9 = 0.6667.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probs(probs)
    y_onehot = np.eye(3, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE) using equal-width confidence bins."""
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probs(probs)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def calibration_curve_data(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Return bin-level calibration statistics for reliability diagrams."""
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probs(probs)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        if mask.any():
            rows.append(
                {
                    "bin_idx": i,
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": int(mask.sum()),
                    "mean_conf": float(confidences[mask].mean()),
                    "mean_acc": float(accuracies[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def compute_player_level_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    player_ids: np.ndarray,
) -> pd.DataFrame:
    """Compute per-player Accuracy, Log Loss, Brier Score, and trial counts."""
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probs(probs)
    preds = probs.argmax(axis=1)
    per_sample_ll = -np.log(probs[np.arange(len(y_true)), y_true])
    y_onehot = np.eye(3, dtype=np.float64)[y_true]
    per_sample_brier = np.sum((probs - y_onehot) ** 2, axis=1)
    per_sample_acc = (preds == y_true).astype(np.float64)

    df = pd.DataFrame(
        {
            "player_id": player_ids,
            "acc": per_sample_acc,
            "log_loss": per_sample_ll,
            "brier": per_sample_brier,
            "max_conf": probs.max(axis=1),
        }
    )
    return (
        df.groupby("player_id", as_index=False)
        .agg(
            n_trials=("acc", "size"),
            accuracy=("acc", "mean"),
            log_loss=("log_loss", "mean"),
            brier=("brier", "mean"),
            mean_conf=("max_conf", "mean"),
        )
    )


def cluster_bootstrap_ci(
    player_values: np.ndarray,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and cluster-bootstrap percentile CI over player-level scores."""
    vals = np.asarray(player_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(vals)
    boot_idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = vals[boot_idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(vals.mean()), float(lo), float(hi)


def compute_uniform_player_metrics(player_ids: np.ndarray) -> pd.DataFrame:
    """Exact theoretical per-player metrics for uniform random guessing p = (1/3, 1/3, 1/3)."""
    s = pd.Series(player_ids)
    counts = s.value_counts().sort_index()
    return pd.DataFrame(
        {
            "player_id": counts.index.values,
            "n_trials": counts.values.astype(int),
            "accuracy": np.full(len(counts), 1.0 / 3.0, dtype=np.float64),
            "log_loss": np.full(len(counts), float(np.log(3.0)), dtype=np.float64),
            "brier": np.full(len(counts), 2.0 / 3.0, dtype=np.float64),
            "mean_conf": np.full(len(counts), 1.0 / 3.0, dtype=np.float64),
        }
    )


def evaluate_uniform_theoretical(y_true: np.ndarray, player_ids: np.ndarray) -> Dict:
    """Exact theoretical expected metrics for uniform random baseline p = (1/3, 1/3, 1/3).

    Avoids the deterministic argmax([1/3, 1/3, 1/3]) -> class 0 ('always-Rock') artifact.
    """
    n_samples = int(len(y_true))
    n_players = int(pd.Series(player_ids).nunique())
    unif_ll = float(np.log(3.0))
    return {
        "n_samples": n_samples,
        "n_players": n_players,
        "accuracy": 1.0 / 3.0,
        "macro_precision": 1.0 / 3.0,
        "macro_recall": 1.0 / 3.0,
        "macro_f1": 1.0 / 3.0,
        "log_loss": unif_ll,
        "log_loss_bits": float(np.log2(3.0)),
        "info_gain_bits_vs_uniform": 0.0,
        "brier_score": 2.0 / 3.0,
        "ece": 0.0,
        "player_acc_mean": 1.0 / 3.0,
        "player_acc_std": 0.0,
        "player_acc_median": 1.0 / 3.0,
        "player_acc_ci95_lo": 1.0 / 3.0,
        "player_acc_ci95_hi": 1.0 / 3.0,
        "player_ll_mean": unif_ll,
        "player_ll_std": 0.0,
        "player_ll_ci95_lo": unif_ll,
        "player_ll_ci95_hi": unif_ll,
        "player_brier_mean": 2.0 / 3.0,
        "player_brier_ci95_lo": 2.0 / 3.0,
        "player_brier_ci95_hi": 2.0 / 3.0,
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    }


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    player_ids: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict:
    """Compute comprehensive pooled + player-clustered evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probs(probs)
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, preds))
    macro_p = float(precision_score(y_true, preds, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ll = float(log_loss(y_true, probs, labels=[0, 1, 2]))
    ll_bits = float(ll / np.log(2.0))
    brier = multiclass_brier_score(y_true, probs)
    ece = expected_calibration_error(y_true, probs, n_bins=10)
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2]).tolist()

    # Skill score / normalized information gain vs uniform random (ln 3)
    uniform_ll = float(np.log(3.0))
    info_gain_bits = float((uniform_ll - ll) / np.log(2.0))

    # Player-level metrics + cluster bootstrap CIs
    pm = compute_player_level_metrics(y_true, probs, player_ids)
    acc_mean, acc_lo, acc_hi = cluster_bootstrap_ci(pm["accuracy"].values, n_bootstrap, 0.95, seed)
    ll_mean, ll_lo, ll_hi = cluster_bootstrap_ci(pm["log_loss"].values, n_bootstrap, 0.95, seed + 1)
    br_mean, br_lo, br_hi = cluster_bootstrap_ci(pm["brier"].values, n_bootstrap, 0.95, seed + 2)

    return {
        "n_samples": int(len(y_true)),
        "n_players": int(len(pm)),
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "log_loss": ll,
        "log_loss_bits": ll_bits,
        "info_gain_bits_vs_uniform": info_gain_bits,
        "brier_score": brier,
        "ece": ece,
        "player_acc_mean": acc_mean,
        "player_acc_std": float(pm["accuracy"].std(ddof=1)),
        "player_acc_median": float(pm["accuracy"].median()),
        "player_acc_ci95_lo": acc_lo,
        "player_acc_ci95_hi": acc_hi,
        "player_ll_mean": ll_mean,
        "player_ll_std": float(pm["log_loss"].std(ddof=1)),
        "player_ll_ci95_lo": ll_lo,
        "player_ll_ci95_hi": ll_hi,
        "player_brier_mean": br_mean,
        "player_brier_ci95_lo": br_lo,
        "player_brier_ci95_hi": br_hi,
        "confusion_matrix": cm,
    }


def paired_player_significance_test(
    pm_a: pd.DataFrame,
    pm_b: pd.DataFrame,
    metric: str = "log_loss",
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict:
    """Cluster-aware paired significance test comparing model A vs model B at the player level.

    Computes:
      - Mean difference (A - B) & 95% bootstrap CI
      - Paired Wilcoxon signed-rank test (two-sided)
      - Exact/Monte-Carlo paired sign-flip permutation test (two-sided)
      - Paired Cohen's d_z
      - Fraction of players where A improves over B
    """
    m = pm_a[["player_id", metric]].merge(
        pm_b[["player_id", metric]], on="player_id", suffixes=("_a", "_b")
    )
    a = m[f"{metric}_a"].values
    b = m[f"{metric}_b"].values
    diff = a - b
    mean_diff, ci_lo, ci_hi = cluster_bootstrap_ci(diff, n_resamples=2000, ci=0.95, seed=seed)

    # Wilcoxon signed-rank test
    if np.allclose(diff, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        w_stat, w_p = float(res.statistic), float(res.pvalue)

    # Paired sign-flip permutation test
    rng = np.random.default_rng(seed + 7)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    obs = abs(mean_diff)
    perm_p = float((np.sum(np.abs(perm_means) >= obs - 1e-15) + 1) / (n_perm + 1))

    # Paired t-test & Cohen's d_z
    sd = float(np.std(diff, ddof=1))
    d_z = float(mean_diff / sd) if sd > 1e-12 else 0.0
    t_stat, t_p = stats.ttest_1samp(diff, 0.0) if sd > 1e-12 else (0.0, 1.0)

    # Improvement direction: lower is better for log_loss / brier, higher for accuracy
    if metric in ("log_loss", "brier"):
        frac_better = float((diff < 0).mean())
    else:
        frac_better = float((diff > 0).mean())

    return {
        "metric": metric,
        "n_players": int(len(diff)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_a_minus_b": mean_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "cohens_dz": d_z,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "perm_p": perm_p,
        "ttest_p": float(t_p),
        "frac_players_a_better": frac_better,
    }


def holm_bonferroni_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj
