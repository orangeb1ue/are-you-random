"""Traditional Machine Learning model factories, tabular fitting, and grouped CV evaluation.

Models:
  1. Multinomial Logistic Regression (StandardScaler + L2)
  2. Support Vector Machine (LinearSVC + CalibratedClassifierCV, and Nystroem RBF Kernel SVM)
  3. Random Forest Classifier
  4. LightGBM Classifier
  5. XGBoost Classifier

All hyperparameter optimization (grid search & Optuna TPE) lives in `src/tuning.py`.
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
