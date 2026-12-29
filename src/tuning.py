"""Unified Hyperparameter Optimization module for Are-You-Really-Random.

Consolidates ALL model tuning code in one transparent, auditable location:
  1. Logistic Regression (Z3) — 9-point log-spaced C grid via 3-fold player-grouped Dev CV
  2. Random Forest (Z3)       — 12-point structured grid via 3-fold player-grouped Dev CV
  3. LightGBM (Abs & Z3)      — Optuna TPE search (direct-Val or 3-fold Dev Group CV)
  4. XGBoost (Abs & Z3)       — Optuna TPE search (direct-Val or 3-fold Dev Group CV)
  5. Fixed-Share Online Meta  — Validation grid search over (eta, share_alpha)

Strict anti-leakage invariant:
  The 37 held-out Test players are NEVER accessed by any function in this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import z3_probs_to_absolute_probs
from src.innovation import run_fixed_share_meta_predictor
from src.metrics import evaluate_predictions, normalize_probs
from src.traditional_ml import fit_and_predict_tabular, run_group_cv_eval

# ---------------------------------------------------------------------------
# Explicit search spaces (single source of truth for code & documentation)
# ---------------------------------------------------------------------------
LR_C_GRID: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

RF_GRID_SPEC: dict[str, tuple[Any, ...]] = {
    "max_depth": (8, 12, 16),
    "min_samples_leaf": (15, 40),
    "max_features": ("sqrt", 0.3),
}

LGBM_SEARCH_SPACE: dict[str, tuple[Any, ...]] = {
    "learning_rate": (0.015, 0.12, "log"),
    "num_leaves": (7, 63, "int"),
    "max_depth": (3, 9, "int"),
    "min_child_samples": (20, 200, "int"),
    "subsample": (0.6, 1.0, "float"),
    "colsample_bytree": (0.4, 1.0, "float"),
    "reg_alpha": (1e-3, 20.0, "log"),
    "reg_lambda": (1e-3, 20.0, "log"),
}

XGB_SEARCH_SPACE: dict[str, tuple[Any, ...]] = {
    "learning_rate": (0.015, 0.12, "log"),
    "max_depth": (3, 8, "int"),
    "min_child_weight": (5.0, 100.0, "log"),
    "subsample": (0.6, 1.0, "float"),
    "colsample_bytree": (0.4, 1.0, "float"),
    "reg_alpha": (1e-3, 20.0, "log"),
    "reg_lambda": (1e-2, 30.0, "log"),
    "gamma": (0.0, 3.0, "float"),
}

FIXED_SHARE_ETA_GRID: tuple[float, ...] = (0.10, 0.20, 0.35, 0.50, 0.75)
FIXED_SHARE_ALPHA_GRID: tuple[float, ...] = (0.005, 0.02, 0.05)
FIXED_SHARE_INIT_WEIGHTS: tuple[float, ...] = (0.35, 0.35, 0.15, 0.10, 0.05)


def _collapse_to_3_folds(cv_folds: np.ndarray) -> np.ndarray:
    """Collapse 5-fold group indices into 3 balanced group folds for fast search."""
    return (cv_folds % 3).astype(int)


def load_fixed_hyperparams(path: Path) -> dict[str, dict[str, Any]]:
    """Load audited hyperparameter configurations from configs/fixed_hyperparams.json."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["best_hyperparams"]


def extract_best_params_from_history(
    model_key: str,
    history_csv: Path,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Reconstruct the best hyperparameter dict from a saved search history CSV."""
    hist = pd.read_csv(history_csv)
    best_row = hist.sort_values("cv_log_loss").iloc[0]

    if model_key == "LogisticRegression_Z3":
        return {"C": float(best_row["C"]), "cv_log_loss": float(best_row["cv_log_loss"])}

    if model_key == "RandomForest_Z3":
        mf_val = best_row["max_features"]
        try:
            mf_val = float(mf_val)
        except (ValueError, TypeError):
            mf_val = str(mf_val)
        return {
            "n_estimators": 300,
            "max_depth": int(best_row["max_depth"]),
            "min_samples_leaf": int(best_row["min_samples_leaf"]),
            "max_features": mf_val,
            "cv_log_loss": float(best_row["cv_log_loss"]),
        }

    if model_key in ("LightGBM_Abs", "LightGBM_Z3"):
        return {
            "objective": "multiclass",
            "num_class": 3,
            "n_estimators": 800,
            "subsample_freq": 1,
            "learning_rate": float(best_row["learning_rate"]),
            "num_leaves": int(best_row["num_leaves"]),
            "max_depth": int(best_row["max_depth"]),
            "min_child_samples": int(best_row["min_child_samples"]),
            "subsample": float(best_row["subsample"]),
            "colsample_bytree": float(best_row["colsample_bytree"]),
            "reg_alpha": float(best_row["reg_alpha"]),
            "reg_lambda": float(best_row["reg_lambda"]),
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }

    if model_key in ("XGBoost_Abs", "XGBoost_Z3"):
        return {
            "objective": "multi:softprob",
            "num_class": 3,
            "n_estimators": 800,
            "learning_rate": float(best_row["learning_rate"]),
            "max_depth": int(best_row["max_depth"]),
            "min_child_weight": float(best_row["min_child_weight"]),
            "subsample": float(best_row["subsample"]),
            "colsample_bytree": float(best_row["colsample_bytree"]),
            "reg_alpha": float(best_row["reg_alpha"]),
            "reg_lambda": float(best_row["reg_lambda"]),
            "gamma": float(best_row["gamma"]),
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": n_jobs,
        }

    raise KeyError(f"Unsupported history model_key: {model_key}")


def tune_logistic_regression(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    seed: int = 42,
    c_grid: Iterable[float] = LR_C_GRID,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Grid search over L2 regularization C for Multinomial Logistic Regression on Group CV."""
    records = []
    folds3 = _collapse_to_3_folds(cv_folds)
    best_c = 1.0
    best_ll = 1e9
    for c_val in c_grid:
        ll, _ = run_group_cv_eval(
            lambda c=c_val: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=500, C=c, random_state=seed)),
                ]
            ),
            X_dev,
            y_dev,
            folds3,
            is_z3=is_z3,
            ref_dev=ref_dev,
            y_abs_dev=y_abs_dev,
        )
        records.append({"C": c_val, "cv_log_loss": ll})
        if ll < best_ll:
            best_ll = ll
            best_c = c_val
    return {"C": best_c, "cv_log_loss": best_ll}, pd.DataFrame(records)


def tune_random_forest(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 4,
    rf_grid: Mapping[str, Any] | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Structured grid search over depth, leaf size, and max_features for Random Forest."""
    spec = dict(RF_GRID_SPEC)
    n_est_search = 150
    n_est_final = 300
    if rf_grid:
        for k in ("max_depth", "min_samples_leaf", "max_features"):
            if k in rf_grid:
                spec[k] = tuple(rf_grid[k])
        n_est_search = int(rf_grid.get("n_estimators_search", n_est_search))
        n_est_final = int(rf_grid.get("n_estimators_final", n_est_final))

    records = []
    folds3 = _collapse_to_3_folds(cv_folds)
    grid = [
        {"n_estimators": n_est_search, "max_depth": d, "min_samples_leaf": msl, "max_features": mf}
        for d in spec["max_depth"]
        for msl in spec["min_samples_leaf"]
        for mf in spec["max_features"]
    ]
    best_params = grid[0]
    best_ll = 1e9
    for idx, params in enumerate(grid):
        ll, _ = run_group_cv_eval(
            lambda p=params: RandomForestClassifier(**p, n_jobs=n_jobs, random_state=seed),
            X_dev,
            y_dev,
            folds3,
            is_z3=is_z3,
            ref_dev=ref_dev,
            y_abs_dev=y_abs_dev,
        )
        records.append({"trial": idx, "cv_log_loss": ll, **params})
        if ll < best_ll:
            best_ll = ll
            best_params = params
    final_best = {**best_params, "n_estimators": n_est_final, "cv_log_loss": best_ll}
    return final_best, pd.DataFrame(records)


def _bound(space: Mapping[str, Any], key: str, default: tuple[Any, ...]) -> tuple[Any, Any]:
    val = space.get(key, default[:2])
    return val[0], val[1]


def _suggest_lgbm_params(
    trial,
    n_estimators: int,
    seed: int,
    n_jobs: int,
    search_space: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sp = search_space or LGBM_SEARCH_SPACE
    lr_lo, lr_hi = _bound(sp, "learning_rate", LGBM_SEARCH_SPACE["learning_rate"])
    nl_lo, nl_hi = _bound(sp, "num_leaves", LGBM_SEARCH_SPACE["num_leaves"])
    md_lo, md_hi = _bound(sp, "max_depth", LGBM_SEARCH_SPACE["max_depth"])
    mc_lo, mc_hi = _bound(sp, "min_child_samples", LGBM_SEARCH_SPACE["min_child_samples"])
    ss_lo, ss_hi = _bound(sp, "subsample", LGBM_SEARCH_SPACE["subsample"])
    cs_lo, cs_hi = _bound(sp, "colsample_bytree", LGBM_SEARCH_SPACE["colsample_bytree"])
    ra_lo, ra_hi = _bound(sp, "reg_alpha", LGBM_SEARCH_SPACE["reg_alpha"])
    rl_lo, rl_hi = _bound(sp, "reg_lambda", LGBM_SEARCH_SPACE["reg_lambda"])
    return {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": n_estimators,
        "learning_rate": trial.suggest_float("learning_rate", float(lr_lo), float(lr_hi), log=True),
        "num_leaves": trial.suggest_int("num_leaves", int(nl_lo), int(nl_hi)),
        "max_depth": trial.suggest_int("max_depth", int(md_lo), int(md_hi)),
        "min_child_samples": trial.suggest_int("min_child_samples", int(mc_lo), int(mc_hi)),
        "subsample": trial.suggest_float("subsample", float(ss_lo), float(ss_hi)),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", float(cs_lo), float(cs_hi)),
        "reg_alpha": trial.suggest_float("reg_alpha", float(ra_lo), float(ra_hi), log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", float(rl_lo), float(rl_hi), log=True),
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }


def _suggest_xgb_params(
    trial,
    n_estimators: int,
    seed: int,
    n_jobs: int,
    search_space: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sp = search_space or XGB_SEARCH_SPACE
    lr_lo, lr_hi = _bound(sp, "learning_rate", XGB_SEARCH_SPACE["learning_rate"])
    md_lo, md_hi = _bound(sp, "max_depth", XGB_SEARCH_SPACE["max_depth"])
    mw_lo, mw_hi = _bound(sp, "min_child_weight", XGB_SEARCH_SPACE["min_child_weight"])
    ss_lo, ss_hi = _bound(sp, "subsample", XGB_SEARCH_SPACE["subsample"])
    cs_lo, cs_hi = _bound(sp, "colsample_bytree", XGB_SEARCH_SPACE["colsample_bytree"])
    ra_lo, ra_hi = _bound(sp, "reg_alpha", XGB_SEARCH_SPACE["reg_alpha"])
    rl_lo, rl_hi = _bound(sp, "reg_lambda", XGB_SEARCH_SPACE["reg_lambda"])
    gm_lo, gm_hi = _bound(sp, "gamma", XGB_SEARCH_SPACE["gamma"])
    return {
        "objective": "multi:softprob",
        "num_class": 3,
        "n_estimators": n_estimators,
        "learning_rate": trial.suggest_float("learning_rate", float(lr_lo), float(lr_hi), log=True),
        "max_depth": trial.suggest_int("max_depth", int(md_lo), int(md_hi)),
        "min_child_weight": trial.suggest_float("min_child_weight", float(mw_lo), float(mw_hi), log=True),
        "subsample": trial.suggest_float("subsample", float(ss_lo), float(ss_hi)),
        "colsample_bytree": trial.suggest_float("colsample_bytree", float(cs_lo), float(cs_hi)),
        "reg_alpha": trial.suggest_float("reg_alpha", float(ra_lo), float(ra_hi), log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", float(rl_lo), float(rl_hi), log=True),
        "gamma": trial.suggest_float("gamma", float(gm_lo), float(gm_hi)),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": n_jobs,
    }


def tune_lightgbm_optuna(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    eval_protocol: str = "val",
    X_va_fit: np.ndarray | None = None,
    y_va_fit: np.ndarray | None = None,
    X_va_eval: np.ndarray | None = None,
    y_va_abs: np.ndarray | None = None,
    ref_va: np.ndarray | None = None,
    cv_folds: np.ndarray | None = None,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    is_z3: bool = False,
    n_trials: int = 20,
    seed: int = 42,
    n_jobs: int = 4,
    search_space: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = 35,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Tune LightGBM via Optuna TPE minimizing held-out player log loss.

    Supports two transparent, zero-test-leakage protocols:
      - ``eval_protocol="val"`` (default, used in main pipeline): trains on Train players
        with early stopping on Val players and optimizes Val log loss.
      - ``eval_protocol="dev_cv"``: 3-fold player-grouped CV over Dev (Train+Val) players.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []
    folds3 = _collapse_to_3_folds(cv_folds) if eval_protocol == "dev_cv" and cv_folds is not None else None

    def objective(trial) -> float:
        n_est = 600 if eval_protocol == "val" else 500
        params = _suggest_lgbm_params(trial, n_estimators=n_est, seed=seed, n_jobs=n_jobs, search_space=search_space)
        if eval_protocol == "val":
            mdl = lgb.LGBMClassifier(**params)
            p_va, _, _ = fit_and_predict_tabular(
                mdl, X_tr, y_tr, X_va_eval, X_va_fit, y_va_fit, early_stopping_rounds=early_stopping_rounds
            )
            if is_z3:
                p_va = z3_probs_to_absolute_probs(p_va, ref_va)
            ll = float(log_loss(y_va_abs, normalize_probs(p_va), labels=[0, 1, 2]))
        elif eval_protocol == "dev_cv":
            if folds3 is None:
                raise ValueError("cv_folds is required when eval_protocol='dev_cv'")
            ll, _ = run_group_cv_eval(
                lambda: lgb.LGBMClassifier(**params),
                X_tr,
                y_tr,
                folds3,
                is_z3=is_z3,
                ref_dev=ref_dev,
                y_abs_dev=y_abs_dev,
                early_stopping_rounds=min(30, early_stopping_rounds),
            )
        else:
            raise ValueError(f"Unknown eval_protocol: {eval_protocol}")
        records.append({"trial": trial.number, "cv_log_loss": ll, **params})
        return ll

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 800,
        "subsample_freq": 1,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
        **study.best_params,
    }
    return best_params, pd.DataFrame(records)


def tune_xgboost_optuna(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    eval_protocol: str = "val",
    X_va_fit: np.ndarray | None = None,
    y_va_fit: np.ndarray | None = None,
    X_va_eval: np.ndarray | None = None,
    y_va_abs: np.ndarray | None = None,
    ref_va: np.ndarray | None = None,
    cv_folds: np.ndarray | None = None,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    is_z3: bool = False,
    n_trials: int = 18,
    seed: int = 42,
    n_jobs: int = 4,
    search_space: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = 35,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Tune XGBoost via Optuna TPE minimizing held-out player log loss.

    Supports ``eval_protocol="val"`` (default) and ``eval_protocol="dev_cv"``.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []
    folds3 = _collapse_to_3_folds(cv_folds) if eval_protocol == "dev_cv" and cv_folds is not None else None

    def objective(trial) -> float:
        n_est = 600 if eval_protocol == "val" else 500
        params = _suggest_xgb_params(trial, n_estimators=n_est, seed=seed, n_jobs=n_jobs, search_space=search_space)
        if eval_protocol == "val":
            mdl = xgb.XGBClassifier(**params)
            p_va, _, _ = fit_and_predict_tabular(
                mdl, X_tr, y_tr, X_va_eval, X_va_fit, y_va_fit, early_stopping_rounds=early_stopping_rounds
            )
            if is_z3:
                p_va = z3_probs_to_absolute_probs(p_va, ref_va)
            ll = float(log_loss(y_va_abs, normalize_probs(p_va), labels=[0, 1, 2]))
        elif eval_protocol == "dev_cv":
            if folds3 is None:
                raise ValueError("cv_folds is required when eval_protocol='dev_cv'")
            ll, _ = run_group_cv_eval(
                lambda: xgb.XGBClassifier(**params),
                X_tr,
                y_tr,
                folds3,
                is_z3=is_z3,
                ref_dev=ref_dev,
                y_abs_dev=y_abs_dev,
                early_stopping_rounds=min(30, early_stopping_rounds),
            )
        else:
            raise ValueError(f"Unknown eval_protocol: {eval_protocol}")
        records.append({"trial": trial.number, "cv_log_loss": ll, **params})
        return ll

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed + 10))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "n_estimators": 800,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": n_jobs,
        **study.best_params,
    }
    return best_params, pd.DataFrame(records)


def tune_fixed_share(
    val_meta_df: pd.DataFrame,
    va_experts: Mapping[str, np.ndarray],
    y_va: np.ndarray,
    p_va_ids: np.ndarray,
    eta_grid: Iterable[float] = FIXED_SHARE_ETA_GRID,
    alpha_grid: Iterable[float] = FIXED_SHARE_ALPHA_GRID,
    init_weights: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Grid search (eta, share_alpha) for Herbster-Warmuth Fixed-Share strictly on Val players."""
    if init_weights is None:
        init_weights = np.array(FIXED_SHARE_INIT_WEIGHTS, dtype=np.float64)

    best_cfg: dict[str, Any] = {"eta": 0.2, "share_alpha": 0.02, "val_ll": 999.0}
    for eta in eta_grid:
        for share_alpha in alpha_grid:
            p_val, _, _ = run_fixed_share_meta_predictor(
                val_meta_df,
                dict(va_experts),
                eta=float(eta),
                share_alpha=float(share_alpha),
                init_weights=init_weights,
            )
            ev = evaluate_predictions(y_va, p_val, p_va_ids, n_bootstrap=200, seed=seed)
            if ev["log_loss"] < best_cfg["val_ll"]:
                best_cfg = {
                    "eta": float(eta),
                    "share_alpha": float(share_alpha),
                    "val_ll": float(ev["log_loss"]),
                    "val_acc": float(ev["accuracy"]),
                }
    return best_cfg
