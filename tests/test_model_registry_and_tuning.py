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


def test_live_yaml_parameter_console_wiring():
    from src.dataset_io import load_config
    from src.model_registry import resolve_neural_model_specs
    from src.tuning import tune_random_forest

    cfg = load_config(ROOT)
    for section in ("tuning", "neural_models", "analysis"):
        assert section in cfg

    # 1. Neural architecture YAML overrides propagate cleanly to specs
    custom_cfg = {
        "neural_models": {
            "resmlp": {"hidden_dim": 64, "n_blocks": 3, "dropout": 0.15, "lr": 0.005},
            "causal_rnn": {"hidden_dim": 48, "num_layers": 1, "lr": 0.003},
            "causal_transformer": {"d_model": 32, "nhead": 2, "dim_feedforward": 64},
        }
    }
    resolved = {s.model_id: s for s in resolve_neural_model_specs(custom_cfg)}
    assert resolved["resmlp_z3"].arch_kwargs["hidden_dim"] == 64
    assert resolved["resmlp_z3"].arch_kwargs["n_blocks"] == 3
    assert resolved["resmlp_z3"].lr == 0.005
    assert resolved["causal_gru_z3"].arch_kwargs["hidden_dim"] == 48
    assert resolved["causal_transformer_z3"].arch_kwargs["d_model"] == 32

    # 2. Custom Optuna search_space bounds are strictly respected
    data = train_model._build_synthetic_benchmark_data(n_players=18, n_rounds=40, seed=11)
    tight_space = {"num_leaves": [9, 11], "max_depth": [3, 4], "min_child_samples": [20, 30]}
    _, hist = tune_lightgbm_optuna(
        data.X_tr_z3, data.y_tr_z3,
        eval_protocol="val",
        X_va_fit=data.X_va_z3_fit, y_va_fit=data.y_va_z3_fit,
        X_va_eval=data.X_va_z3, y_va_abs=data.y_va,
        ref_va=data.ref_va, is_z3=True, n_trials=2, seed=11, n_jobs=2,
        search_space=tight_space,
    )
    assert hist["num_leaves"].between(9, 11).all()
    assert hist["max_depth"].between(3, 4).all()

    # 3. Custom RF grid size takes effect directly
    dev_m = data.eval_mask & data.abs_df["split"].isin(["train", "val"]) & (data.z3_df["target_z3"] >= 0)
    rf_best, rf_hist = tune_random_forest(
        data.z3_df.loc[dev_m, data.z3_feat_cols].values.astype(np.float32),
        data.z3_df.loc[dev_m, "target_z3"].values.astype(int),
        data.z3_df.loc[dev_m, "cv_fold"].values.astype(int),
        is_z3=True,
        ref_dev=data.z3_df.loc[dev_m, "ref_move"].values.astype(int),
        y_abs_dev=data.z3_df.loc[dev_m, "human_move"].values.astype(int),
        seed=11, n_jobs=2,
        rf_grid={"n_estimators_search": 20, "n_estimators_final": 40, "max_depth": [6], "min_samples_leaf": [10, 20], "max_features": ["sqrt"]},
    )
    assert len(rf_hist) == 2
    assert rf_best["n_estimators"] == 40


def test_step4_to_step7_modular_functions_and_figure_ast():
    import ast
    from experiments import (
        step4_ablations_and_stats as s4,
        step5_online_meta_and_xai as s5,
        step6_generalization_deepening as s6,
        step7_plot_figures as s7,
    )
    from src.innovation import cluster_player_phenotypes

    for fn_name in (
        "run_null_controls", "run_window_sensitivity", "run_feature_group_ablations",
        "run_all183_oof_and_nested_cv", "run_dyads_external_validation", "run_paired_significance_tests",
    ):
        assert callable(getattr(s4, fn_name))

    for fn_name in (
        "run_z3_sample_efficiency", "run_fixed_share_online_meta", "run_aha_changepoint_analysis",
        "run_info_theory_bounds", "run_player_phenotyping_clustering", "run_treeshap_interpretability",
    ):
        assert callable(getattr(s5, fn_name))

    for fn_name in (
        "run_loso_and_hierarchy", "run_complexity_moderation",
        "run_strengthened_controls_and_decomp", "run_matched_did_and_survey", "matched_did",
    ):
        assert callable(getattr(s6, fn_name))

    # Verify clustering_k parameter dynamically controls K-Means clusters without leakage
    rng = np.random.default_rng(7)
    n_p = 24
    pids = [f"p{i:02d}" for i in range(n_p)]
    eda_syn = pd.DataFrame({
        "player_id": pids,
        "h_marginal": rng.uniform(1.0, 1.58, n_p),
        "mi_both": rng.uniform(0.05, 0.9, n_p),
        "lz_complexity_norm": rng.uniform(0.4, 1.0, n_p),
        "win_stay": rng.uniform(0.1, 0.9, n_p),
        "loss_stay": rng.uniform(0.1, 0.9, n_p),
        "loss_up": rng.uniform(0.1, 0.9, n_p),
        "stay_rate": rng.uniform(0.1, 0.8, n_p),
        "win_rate": rng.uniform(0.25, 0.85, n_p),
        "median_rt": rng.uniform(400, 1200, n_p),
    })
    oof_syn = pd.DataFrame({"player_id": pids, "accuracy": rng.uniform(0.4, 0.9, n_p), "log_loss": rng.uniform(0.3, 1.0, n_p)})
    meta_syn = pd.DataFrame({"player_id": pids, "survey_q4": rng.uniform(0, 100, n_p)})
    _, summ3, meta3 = cluster_player_phenotypes(eda_syn, oof_syn, meta_syn, seed=7, n_clusters=3)
    _, summ4, meta4 = cluster_player_phenotypes(eda_syn, oof_syn, meta_syn, seed=7, n_clusters=4)
    assert len(summ3) == 3 and meta3["selected_k"] == 3
    assert len(summ4) == 4 and meta4["selected_k"] == 4

    assert len(s7.FIGURE_SPECS) == 13
    assert [sp.fig_id for sp in s7.FIGURE_SPECS] == [f"fig{i:02d}" for i in range(1, 14)]

    # Verify zero undefined variables across all 13 individual plot_fig* functions
    import builtins
    tree = ast.parse((ROOT / "experiments" / "step7_plot_figures.py").read_text(encoding="utf-8"))
    allowed = set(dir(builtins)) | {
        "ROOT", "plt", "sns", "np", "pd", "json", "sys", "argparse", "Path", "dataclass", "Callable",
        "confusion_matrix", "BOT_STRATEGY_ORDER", "calibration_curve_data", "BOT_SHORT_ZH",
        "PALETTE", "save_figure", "setup_publication_style", "FigureContext", "FigureSpec",
        "_ensure_plotting_deps", "_load_combined_leaderboard", "FIGURE_SPECS", "FIGURE_BY_ID",
        "generate_figures", "main",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("plot_"):
            assigned, used = {"ctx"}, set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    (assigned if isinstance(sub.ctx, (ast.Store, ast.Param)) else used).add(sub.id)
                elif isinstance(sub, ast.arg):
                    assigned.add(sub.arg)
                elif isinstance(sub, ast.ExceptHandler) and sub.name:
                    assigned.add(sub.name)
                elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for alias in sub.names:
                        assigned.add(alias.asname or alias.name.split(".")[0])
            assert sorted(used - assigned - allowed) == [], f"Undefined vars in {node.name}"


def test_min_round_override_and_mlp_batch_size_wiring():
    import copy
    from scripts.train_model import run_single_model
    from src.dataset_io import load_config

    cfg_r3 = copy.deepcopy(load_config(ROOT))
    cfg_r3["splits"]["primary_eval_min_round"] = 3
    cfg_r3["training"]["mlp_batch_size"] = 64

    row_vmm = run_single_model("online_vmm", synthetic=True, cfg_override=cfg_r3)
    row_gru = run_single_model("causal_gru_z3", synthetic=True, epochs_override=2, cfg_override=cfg_r3)
    row_mlp = run_single_model("resmlp_z3", synthetic=True, epochs_override=2, cfg_override=cfg_r3)

    for row in (row_vmm, row_gru, row_mlp):
        assert 0.0 <= row["test_acc"] <= 1.0
        assert row["test_log_loss"] > 0.0


def test_causal_gru_seed_determinism_across_repeated_runs():
    from scripts.train_model import run_single_model

    r1 = run_single_model("causal_gru_z3", synthetic=True, epochs_override=3)
    r2 = run_single_model("causal_gru_z3", synthetic=True, epochs_override=3)
    assert r1["test_acc"] == r2["test_acc"]
    assert abs(r1["test_log_loss"] - r2["test_log_loss"]) < 1e-12


