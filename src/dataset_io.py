"""Shared experiment dataset loading, split masking, and leaderboard row formatting.

Eliminates duplicated config/parquet loading, split merging, mask construction,
prediction-key sanitization, and evaluation formatting across experiment scripts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.metrics import evaluate_predictions, evaluate_uniform_theoretical


def load_config(root: Path) -> dict[str, Any]:
    """Load configs/experiment_config.yaml relative to repository root."""
    with open(root / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_pred_key(name: str, plus_to_word: bool = True) -> str:
    """Convert a display model name into a valid NumPy .npz archive key.

    Note: Stage 2 historically kept '+' unchanged (none of its 19 model names contain
    a '+' that collides), whereas Stage 3 encodes '(Z3+TempCal)' as 'Z3plusTempCal'.
    """
    key = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    return key.replace("+", "plus") if plus_to_word else key


@dataclass
class PrimaryBenchmarkData:
    """Pre-aligned primary dataset tables, masks, and feature matrices (strictly player-grouped)."""

    trials: pd.DataFrame | None
    abs_df: pd.DataFrame
    z3_df: pd.DataFrame
    splits: pd.DataFrame
    s1_meta: dict[str, Any]
    abs_feat_cols: list[str]
    z3_feat_cols: list[str]
    eval_mask: pd.Series
    tr_mask: pd.Series
    va_mask: pd.Series
    te_mask: pd.Series
    tr_z3_mask: pd.Series
    va_z3_mask: pd.Series
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_va: np.ndarray
    y_va: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    X_tr_z3: np.ndarray
    y_tr_z3: np.ndarray
    X_va_z3_fit: np.ndarray
    y_va_z3_fit: np.ndarray
    X_va_z3: np.ndarray
    X_te_z3: np.ndarray
    ref_va: np.ndarray
    ref_te: np.ndarray
    p_va_ids: np.ndarray
    p_te_ids: np.ndarray


def load_primary_benchmark_data(
    root: Path,
    cfg: dict[str, Any],
    load_trials: bool = False,
) -> PrimaryBenchmarkData:
    """Load processed primary parquet features, splits, and strictly aligned train/val/test arrays."""
    proc_dir = root / cfg["data"]["processed_dir"]
    res_dir = root / "results"
    min_round = int(cfg["splits"]["primary_eval_min_round"])

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet") if load_trials else None
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)

    abs_feat_cols = [c for cols in s1_meta["feature_groups"].values() for c in cols]
    z3_feat_cols = list(s1_meta["z3_feature_names"])

    abs_df = abs_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")

    assert (abs_df["player_id"].values == z3_df["player_id"].values).all()
    assert (abs_df["round_index"].values == z3_df["round_index"].values).all()

    eval_mask = (abs_df["round_index"] >= min_round) & (abs_df["is_valid_target"])
    tr_mask = eval_mask & (abs_df["split"] == "train")
    va_mask = eval_mask & (abs_df["split"] == "val")
    te_mask = eval_mask & (abs_df["split"] == "test")

    tr_z3_mask = tr_mask & (z3_df["target_z3"] >= 0)
    va_z3_mask = va_mask & (z3_df["target_z3"] >= 0)

    return PrimaryBenchmarkData(
        trials=trials,
        abs_df=abs_df,
        z3_df=z3_df,
        splits=splits,
        s1_meta=s1_meta,
        abs_feat_cols=abs_feat_cols,
        z3_feat_cols=z3_feat_cols,
        eval_mask=eval_mask,
        tr_mask=tr_mask,
        va_mask=va_mask,
        te_mask=te_mask,
        tr_z3_mask=tr_z3_mask,
        va_z3_mask=va_z3_mask,
        X_tr=abs_df.loc[tr_mask, abs_feat_cols].values.astype(np.float32),
        y_tr=abs_df.loc[tr_mask, "human_move"].values.astype(int),
        X_va=abs_df.loc[va_mask, abs_feat_cols].values.astype(np.float32),
        y_va=abs_df.loc[va_mask, "human_move"].values.astype(int),
        X_te=abs_df.loc[te_mask, abs_feat_cols].values.astype(np.float32),
        y_te=abs_df.loc[te_mask, "human_move"].values.astype(int),
        X_tr_z3=z3_df.loc[tr_z3_mask, z3_feat_cols].values.astype(np.float32),
        y_tr_z3=z3_df.loc[tr_z3_mask, "target_z3"].values.astype(int),
        X_va_z3_fit=z3_df.loc[va_z3_mask, z3_feat_cols].values.astype(np.float32),
        y_va_z3_fit=z3_df.loc[va_z3_mask, "target_z3"].values.astype(int),
        X_va_z3=z3_df.loc[va_mask, z3_feat_cols].values.astype(np.float32),
        X_te_z3=z3_df.loc[te_mask, z3_feat_cols].values.astype(np.float32),
        ref_va=z3_df.loc[va_mask, "ref_move"].values.astype(int),
        ref_te=z3_df.loc[te_mask, "ref_move"].values.astype(int),
        p_va_ids=abs_df.loc[va_mask, "player_id"].values,
        p_te_ids=abs_df.loc[te_mask, "player_id"].values,
    )


def evaluate_and_format_row(
    name: str,
    family: str,
    frame: str,
    y_va: np.ndarray,
    p_va: np.ndarray,
    p_va_ids: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
    p_te_ids: np.ndarray,
    fit_s: float,
    inf_s: float,
    seed: int = 42,
    n_bootstrap_val: int = 1000,
    n_bootstrap_test: int = 2000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compute Val & Test player-clustered metrics and return a standardized leaderboard row."""
    if name == "Uniform Random":
        m_va = evaluate_uniform_theoretical(y_va, p_va_ids)
        m_te = evaluate_uniform_theoretical(y_te, p_te_ids)
    else:
        m_va = evaluate_predictions(y_va, p_va, p_va_ids, n_bootstrap=n_bootstrap_val, seed=seed)
        m_te = evaluate_predictions(y_te, p_te, p_te_ids, n_bootstrap=n_bootstrap_test, seed=seed)

    if verbose:
        print(
            f"  [{family:13s}] {name:36s} | Val Acc={m_va['accuracy']:.4f} LL={m_va['log_loss']:.4f} | "
            f"Test Acc={m_te['accuracy']:.4f} [{m_te['player_acc_ci95_lo']:.4f},{m_te['player_acc_ci95_hi']:.4f}] "
            f"LL={m_te['log_loss']:.4f} Brier={m_te['brier_score']:.4f} ECE={m_te['ece']:.4f} ({fit_s:.2f}s)"
        )

    return {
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
