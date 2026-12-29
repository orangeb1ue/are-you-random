"""Unit & integration tests for the 35-model registry, unified tuning, calibration, and single-model CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_model
from src.calibration import (
    apply_temperature_scaling,
    blend_probabilities,
    fit_simplex_ensemble,
    fit_temperature_scaling,
)
from src.model_registry import (
    ENSEMBLE_MEMBER_NAMES,
    MODEL_REGISTRY,
    NEURAL_MODEL_SPECS,
    TUNED_TABULAR_SPECS,
    get_model_spec,
    list_models,
)
from src.tuning import (
    load_fixed_hyperparams,
    tune_lightgbm_optuna,
    tune_logistic_regression,
)


def test_registry_matches_all_35_reference_models():
    assert len(MODEL_REGISTRY) == 35
    ref_dir = ROOT / "results" / "reference"
    s2_names = set(pd.read_csv(ref_dir / "s2_baseline_and_default_ml.csv")["model"])
    s3_names = set(pd.read_csv(ref_dir / "s3_tuned_ml_and_dl.csv")["model"])
    expected_35 = s2_names | s3_names | {"Fixed-Share Adaptive Meta (Ours)"}
    registered_35 = {m.display_name for m in MODEL_REGISTRY}
    assert registered_35 == expected_35

    # Verify lookup works by both CLI slug and display name
    spec = get_model_spec("lgbm_z3_tuned")
    assert spec.display_name == "LightGBM (Z3-Tuned)"
    assert get_model_spec("LightGBM (Z3-Tuned)") == spec
    assert len(list_models(family="Tuned-ML")) == 6
    assert len(list_models(family="Deep-Sequence")) == 5
    assert len(ENSEMBLE_MEMBER_NAMES) == 6
    assert len(NEURAL_MODEL_SPECS) == 7


def test_tuned_specs_match_fixed_hyperparams_and_reference_histories():
    fixed_hp = load_fixed_hyperparams(ROOT / "configs" / "fixed_hyperparams.json")
    ref_dir = ROOT / "results" / "reference"
    for spec in TUNED_TABULAR_SPECS:
        assert spec.hyperparam_key in fixed_hp
        assert (ref_dir / spec.history_csv).exists()


def test_calibration_1d_2d_and_simplex_ensemble():
    rng = np.random.default_rng(123)
    n = 120
    y = rng.integers(0, 3, size=n)
    # Overconfident logits whose NLL improves when T > 1
    p_sharp = np.full((n, 3), 0.05)
    p_sharp[np.arange(n), y] = 0.90
    p_sharp[np.arange(0, n, 4)] = [0.85, 0.10, 0.05]

    temp = fit_temperature_scaling(p_sharp, y)
    assert temp > 0.0
    p_cal_2d = apply_temperature_scaling(p_sharp, temp)
    assert p_cal_2d.shape == (n, 3)
    assert np.allclose(p_cal_2d.sum(axis=1), 1.0)

    p_cal_1d = apply_temperature_scaling(p_sharp[0], temp, min_temp=0.05)
    assert p_cal_1d.shape == (3,)
    assert np.isclose(p_cal_1d.sum(), 1.0)
    assert np.allclose(p_cal_1d, p_cal_2d[0])

    # Simplex weights should favor the accurate predictor over uniform noise
    p_unif = np.full((n, 3), 1.0 / 3.0)
    w = fit_simplex_ensemble([p_cal_2d, p_unif], y)
    assert np.isclose(w.sum(), 1.0)
    assert w[0] > w[1]
    blended = blend_probabilities([p_cal_2d, p_unif], w)
    assert np.allclose(blended.sum(axis=1), 1.0)


def test_unified_tuning_routines_on_synthetic_data():
    data = train_model._build_synthetic_benchmark_data(n_players=18, n_rounds=40, seed=7)

    # 1. Logistic Regression grid search (3-fold Dev CV)
    dev_m = data.eval_mask & data.abs_df["split"].isin(["train", "val"]) & (data.z3_df["target_z3"] >= 0)
    lr_best, lr_hist = tune_logistic_regression(
        data.z3_df.loc[dev_m, data.z3_feat_cols].values.astype(np.float32),
        data.z3_df.loc[dev_m, "target_z3"].values.astype(int),
        data.z3_df.loc[dev_m, "cv_fold"].values.astype(int),
        is_z3=True,
        ref_dev=data.z3_df.loc[dev_m, "ref_move"].values.astype(int),
        y_abs_dev=data.z3_df.loc[dev_m, "human_move"].values.astype(int),
        c_grid=(0.01, 0.1, 1.0),
        seed=7,
    )
    assert lr_best["C"] in (0.01, 0.1, 1.0)
    assert len(lr_hist) == 3

    # 2. LightGBM Optuna TPE on both eval_protocol="val" and "dev_cv"
    lgb_val_best, lgb_val_hist = tune_lightgbm_optuna(
        data.X_tr_z3, data.y_tr_z3,
        eval_protocol="val",
        X_va_fit=data.X_va_z3_fit, y_va_fit=data.y_va_z3_fit,
        X_va_eval=data.X_va_z3, y_va_abs=data.y_va,
        ref_va=data.ref_va, is_z3=True, n_trials=2, seed=7, n_jobs=2,
    )
    assert len(lgb_val_hist) == 2 and "learning_rate" in lgb_val_best

    lgb_cv_best, lgb_cv_hist = tune_lightgbm_optuna(
        data.z3_df.loc[dev_m, data.z3_feat_cols].values.astype(np.float32),
        data.z3_df.loc[dev_m, "target_z3"].values.astype(int),
        eval_protocol="dev_cv",
        cv_folds=data.z3_df.loc[dev_m, "cv_fold"].values.astype(int),
        ref_dev=data.z3_df.loc[dev_m, "ref_move"].values.astype(int),
        y_abs_dev=data.z3_df.loc[dev_m, "human_move"].values.astype(int),
        is_z3=True, n_trials=2, seed=7, n_jobs=2,
    )
    assert len(lgb_cv_hist) == 2 and "num_leaves" in lgb_cv_best


def test_single_model_cli_synthetic_runs(capsys):
    assert train_model.print_model_info("lgbm_z3_tuned") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_id"] == "lgbm_z3_tuned"
    assert payload["tuning_source"].startswith("src/tuning.py:")

    row_mk = train_model.run_single_model("markov2_joint", synthetic=True)
    assert row_mk["test_acc"] > 0.55

    row_lgb = train_model.run_single_model("lgbm_z3_tuned", mode="search", trials_override=2, synthetic=True)
    assert row_lgb["test_acc"] > 0.55

    row_gru = train_model.run_single_model("causal_gru_z3", epochs_override=2, synthetic=True)
    assert 0.0 <= row_gru["test_acc"] <= 1.0
