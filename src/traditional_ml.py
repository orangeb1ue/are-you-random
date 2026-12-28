"""Traditional Machine Learning models & Optuna hyperparameter optimization.

Models:
  1. Multinomial Logistic Regression (StandardScaler + L2)
  2. Support Vector Machine (LinearSVC + CalibratedClassifierCV, and Nystroem RBF Kernel SVM)
  3. Random Forest Classifier
  4. LightGBM Classifier
  5. XGBoost Classifier

All tuning strictly uses 5-fold Stratified Group CV over Dev (Train+Val) players —
the independent Test players are NEVER touched during feature selection or tuning.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features import z3_probs_to_absolute_probs


def make_default_traditional_models(seed: int = 42, n_jobs: int = 4) -> Dict[str, Callable]:
    """Return factory callables for untuned baseline traditional ML models."""
    return {
        "LogisticRegression (Default)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=seed)),
            ]
        ),
        "LinearSVM-Calibrated (Default)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, dual="auto", max_iter=2000, random_state=seed),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "RBF-Kernel-SVM (Nystroem)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("nystroem", Nystroem(kernel="rbf", gamma=0.01, n_components=300, random_state=seed)),
                ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=seed)),
            ]
        ),
        "RandomForest (Default)": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            n_jobs=n_jobs,
            random_state=seed,
        ),
        "LightGBM (Default)": lambda: lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        ),
        "XGBoost (Default)": lambda: xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    }


def fit_and_predict_tabular(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    early_stopping_rounds: int | None = None,
) -> Tuple[np.ndarray, float, float]:
    """Fit a tabular classifier and return (eval_probs, fit_seconds, infer_seconds)."""
    t0 = time.perf_counter()
    if early_stopping_rounds is not None and X_val is not None and y_val is not None:
        if isinstance(model, lgb.LGBMClassifier):
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
        elif isinstance(model, xgb.XGBClassifier):
            model.set_params(early_stopping_rounds=early_stopping_rounds)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = model.predict_proba(X_eval)
    infer_time = time.perf_counter() - t1
    return probs, fit_time, infer_time


def run_group_cv_eval(
    model_builder: Callable,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    early_stopping_rounds: int | None = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate a model builder with 5-fold player-grouped CV; return (OOF log_loss, OOF abs probs)."""
    unique_folds = np.sort(np.unique(cv_folds))
    oof_probs = np.zeros((len(y_dev), 3), dtype=np.float64)
    for idx_f, f in enumerate(unique_folds):
        va_mask = cv_folds == f
        tr_full_mask = ~va_mask
        model = model_builder()
        if early_stopping_rounds and len(unique_folds) >= 3:
            # Strictly inner fold for early stopping (zero outer-fold ES leakage)
            inner_es_fold = unique_folds[(idx_f + 1) % len(unique_folds)]
            es_mask = cv_folds == inner_es_fold
            fit_mask = tr_full_mask & (~es_mask)
            p_va, _, _ = fit_and_predict_tabular(
                model,
                X_dev[fit_mask],
                y_dev[fit_mask],
                X_dev[va_mask],
                X_val=X_dev[es_mask],
                y_val=y_dev[es_mask],
                early_stopping_rounds=early_stopping_rounds,
            )
        else:
            p_va, _, _ = fit_and_predict_tabular(
                model,
                X_dev[tr_full_mask],
                y_dev[tr_full_mask],
                X_dev[va_mask],
                X_val=None,
                y_val=None,
                early_stopping_rounds=None,
            )
        if is_z3:
            assert ref_dev is not None
            p_va = z3_probs_to_absolute_probs(p_va, ref_dev[va_mask])
        oof_probs[va_mask] = p_va

    target_y = y_abs_dev if is_z3 else y_dev
    ll = float(log_loss(target_y, np.clip(oof_probs, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))
    return ll, oof_probs


def _collapse_to_3_folds(cv_folds: np.ndarray) -> np.ndarray:
    """Collapse 5-fold group indices into 3 balanced group folds for fast Optuna search."""
    return (cv_folds % 3).astype(int)


def tune_lightgbm_optuna(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    n_trials: int = 20,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 4,
) -> Tuple[Dict, pd.DataFrame]:
    """Tune LightGBM with Optuna TPE optimizing 3-fold player-grouped CV log loss on Dev."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []
    folds3 = _collapse_to_3_folds(cv_folds)

    def objective(trial) -> float:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "n_estimators": 500,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        ll, _ = run_group_cv_eval(
            lambda: lgb.LGBMClassifier(**params),
            X_dev,
            y_dev,
            folds3,
            is_z3=is_z3,
            ref_dev=ref_dev,
            y_abs_dev=y_abs_dev,
            early_stopping_rounds=30,
        )
        records.append({"trial": trial.number, "cv_log_loss": ll, **params})
        return ll

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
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
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    n_trials: int = 16,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 4,
) -> Tuple[Dict, pd.DataFrame]:
    """Tune XGBoost with Optuna TPE optimizing 3-fold player-grouped CV log loss on Dev."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []
    folds3 = _collapse_to_3_folds(cv_folds)

    def objective(trial) -> float:
        params = {
            "objective": "multi:softprob",
            "num_class": 3,
            "n_estimators": 500,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 100.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": n_jobs,
        }
        ll, _ = run_group_cv_eval(
            lambda: xgb.XGBClassifier(**params),
            X_dev,
            y_dev,
            folds3,
            is_z3=is_z3,
            ref_dev=ref_dev,
            y_abs_dev=y_abs_dev,
            early_stopping_rounds=30,
        )
        records.append({"trial": trial.number, "cv_log_loss": ll, **params})
        return ll

    sampler = optuna.samplers.TPESampler(seed=seed + 10)
    study = optuna.create_study(direction="minimize", sampler=sampler)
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


def tune_logistic_regression(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv_folds: np.ndarray,
    is_z3: bool = False,
    ref_dev: np.ndarray | None = None,
    y_abs_dev: np.ndarray | None = None,
    seed: int = 42,
) -> Tuple[Dict, pd.DataFrame]:
    """Grid search over regularization C for Multinomial Logistic Regression on Group CV."""
    records = []
    folds3 = _collapse_to_3_folds(cv_folds)
    c_grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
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
) -> Tuple[Dict, pd.DataFrame]:
    """Structured search over max_depth, min_samples_leaf, max_features for Random Forest."""
    records = []
    folds3 = _collapse_to_3_folds(cv_folds)
    grid = [
        {"n_estimators": 150, "max_depth": d, "min_samples_leaf": msl, "max_features": mf}
        for d in [8, 12, 16]
        for msl in [15, 40]
        for mf in ["sqrt", 0.3]
    ]
    best_params = grid[0]
    best_ll = 1e9
    for idx, p in enumerate(grid):
        ll, _ = run_group_cv_eval(
            lambda params=p: RandomForestClassifier(**params, n_jobs=n_jobs, random_state=seed),
            X_dev,
            y_dev,
            folds3,
            is_z3=is_z3,
            ref_dev=ref_dev,
            y_abs_dev=y_abs_dev,
        )
        records.append({"trial": idx, "cv_log_loss": ll, **p})
        if ll < best_ll:
            best_ll = ll
            best_params = p
    final_best = {**best_params, "n_estimators": 300, "cv_log_loss": best_ll}
    return final_best, pd.DataFrame(records)
