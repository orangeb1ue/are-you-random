"""Step 3: Hyperparameter Optimization (--part ml), PyTorch Deep Models (--part dl), Calibration & Ensemble.

Covers 15 models declared in `src/model_registry.py`:
  - Part A (`--part ml`): 6 tuned tabular models (LR-Z3, RF-Z3, LGBM-Abs/Z3, XGB-Abs/Z3)
    using `src/tuning.py` (or audited `configs/fixed_hyperparams.json` in `--tuning-mode fixed`).
  - Part B (`--part dl`): 2 Residual-MLPs + 5 Full-Trajectory Causal Sequence models
    (GRU-Abs/Z3, LSTM-Z3, Transformer-Abs/Z3) + Val-optimized 6-model Simplex Ensemble
    & Post-hoc Temperature Calibration (`src/calibration.py`).

Strict anti-leakage protocol:
  - Hyperparameter search, early stopping, ensemble weights, and temperature scaling
    NEVER touch the 37 held-out Test players.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration import (
    apply_temperature_scaling,
    blend_probabilities,
    fit_simplex_ensemble,
    fit_temperature_scaling,
)
from src.data_loader import save_json
from src.dataset_io import (
    PrimaryBenchmarkData,
    evaluate_and_format_row,
    load_config,
    load_primary_benchmark_data,
    make_pred_key,
)
from src.deep_models import (
    CausalRNNModel,
    CausalTransformerModel,
    build_trajectory_tensors,
    set_torch_seed,
    train_sequence_model,
    train_tabular_mlp,
    verify_sequence_model_causality,
)
from src.features import z3_probs_to_absolute_probs
from src.model_registry import (
    ENSEMBLE_MEMBER_NAMES,
    TUNED_TABULAR_SPECS,
    NeuralModelSpec,
    TunedTabularSpec,
    resolve_neural_model_specs,
)
from src.traditional_ml import fit_and_predict_tabular
from src.tuning import (
    LR_C_GRID,
    extract_best_params_from_history,
    load_fixed_hyperparams,
    tune_lightgbm_optuna,
    tune_logistic_regression,
    tune_random_forest,
    tune_xgboost_optuna,
)


def _resolve_tabular_hyperparams(
    spec: TunedTabularSpec,
    data: PrimaryBenchmarkData,
    tuning_mode: str,
    allow_cache: bool,
    fixed_hp_all: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    res_dir: Path,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Resolve best hyperparameters for one tuned tabular model (fixed / cached / fresh search)."""
    hist_csv = res_dir / spec.history_csv
    model_seed = seed + spec.seed_offset
    tr_cfg = cfg["training"]
    tune_cfg = cfg.get("tuning", {})

    if tuning_mode == "fixed":
        params = dict(fixed_hp_all[spec.hyperparam_key])
        if spec.estimator_type in ("lgbm", "xgb"):
            params["n_jobs"] = n_jobs
        print(f"-> Retraining {spec.display_name} with fixed audited hyperparams...")
        return params

    if allow_cache and hist_csv.exists():
        print(f"-> [CACHE] Reusing existing results/{spec.history_csv}...")
        return extract_best_params_from_history(spec.hyperparam_key, hist_csv, seed=model_seed, n_jobs=n_jobs)

    # Fresh hyperparameter search reading live grids & search spaces from configs/experiment_config.yaml
    n_trials = int(tr_cfg.get(spec.trial_config_key or "", spec.default_trials))
    es_search = int(tr_cfg.get("early_stopping_rounds_search", 35))
    if spec.estimator_type in ("lr", "rf"):
        dev_z3_m = data.eval_mask & data.abs_df["split"].isin(["train", "val"]) & (data.z3_df["target_z3"] >= 0)
        X_dev = data.z3_df.loc[dev_z3_m, data.z3_feat_cols].values.astype(np.float32)
        y_dev = data.z3_df.loc[dev_z3_m, "target_z3"].values.astype(int)
        folds_dev = data.z3_df.loc[dev_z3_m, "cv_fold"].values.astype(int)
        ref_dev = data.z3_df.loc[dev_z3_m, "ref_move"].values.astype(int)
        y_abs_dev = data.z3_df.loc[dev_z3_m, "human_move"].values.astype(int)
        if spec.estimator_type == "lr":
            c_grid = tune_cfg.get("lr_c_grid", LR_C_GRID)
            print(f"-> Tuning {spec.display_name} ({len(c_grid)}-pt C grid, 3-fold Dev CV)...")
            best, hist = tune_logistic_regression(
                X_dev, y_dev, folds_dev, is_z3=True, ref_dev=ref_dev, y_abs_dev=y_abs_dev, seed=seed, c_grid=c_grid
            )
        else:
            rf_grid = tune_cfg.get("rf_grid")
            print(f"-> Tuning {spec.display_name} (structured RF grid, 3-fold Dev CV)...")
            best, hist = tune_random_forest(
                X_dev, y_dev, folds_dev, is_z3=True, ref_dev=ref_dev, y_abs_dev=y_abs_dev,
                seed=seed, n_jobs=n_jobs, rf_grid=rf_grid,
            )
        hist.to_csv(hist_csv, index=False)
        return best

    X_tr, y_tr = (data.X_tr_z3, data.y_tr_z3) if spec.is_z3 else (data.X_tr, data.y_tr)
    X_va_fit, y_va_fit = (data.X_va_z3_fit, data.y_va_z3_fit) if spec.is_z3 else (data.X_va, data.y_va)
    X_va = data.X_va_z3 if spec.is_z3 else data.X_va
    ref_va = data.ref_va if spec.is_z3 else None
    tuner = tune_lightgbm_optuna if spec.estimator_type == "lgbm" else tune_xgboost_optuna
    search_space = tune_cfg.get("lgbm_search_space" if spec.estimator_type == "lgbm" else "xgb_search_space")
    print(f"-> Tuning {spec.display_name} via Optuna ({n_trials} trials)...")
    best, hist = tuner(
        X_tr, y_tr,
        eval_protocol="val",
        X_va_fit=X_va_fit, y_va_fit=y_va_fit, X_va_eval=X_va, y_va_abs=data.y_va,
        ref_va=ref_va, is_z3=spec.is_z3, n_trials=n_trials, seed=model_seed, n_jobs=n_jobs,
        search_space=search_space, early_stopping_rounds=es_search,
    )
    hist.to_csv(hist_csv, index=False)
    return best


def _build_tabular_estimator(spec: TunedTabularSpec, params: dict[str, Any], seed: int, n_jobs: int):
    if spec.estimator_type == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, C=float(params["C"]), random_state=seed)),
        ])
    if spec.estimator_type == "rf":
        rf_params = {k: v for k, v in params.items() if k != "cv_log_loss"}
        return RandomForestClassifier(**rf_params, n_jobs=n_jobs, random_state=seed)
    if spec.estimator_type == "lgbm":
        return lgb.LGBMClassifier(**params)
    if spec.estimator_type == "xgb":
        return xgb.XGBClassifier(**params)
    raise ValueError(f"Unknown estimator_type: {spec.estimator_type}")


def run_tuned_ml_part(
    data: PrimaryBenchmarkData,
    cfg: dict[str, Any],
    tuning_mode: str,
    allow_cache: bool,
    fixed_hp_all: dict[str, dict[str, Any]],
    res_dir: Path,
    preds_dir: Path,
    models_dir: Path,
) -> None:
    """Part A: Tune (or retrain from fixed params) all 6 traditional ML models declared in TUNED_TABULAR_SPECS."""
    print("\n=== [Step 3-A] Traditional ML Hyperparameter Optimization (6 models, Zero Test Leakage) ===")
    seed = int(cfg["project"]["random_seed"])
    tr_cfg = cfg["training"]
    n_jobs = int(tr_cfg["n_jobs"])

    ml_rows: list[dict[str, Any]] = []
    ml_va_probs: dict[str, np.ndarray] = {}
    ml_te_probs: dict[str, np.ndarray] = {}
    best_hp: dict[str, Any] = {}

    es_final = int(tr_cfg.get("early_stopping_rounds_final", 40))

    for spec in TUNED_TABULAR_SPECS:
        params = _resolve_tabular_hyperparams(
            spec, data, tuning_mode, allow_cache, fixed_hp_all, cfg, res_dir, seed, n_jobs
        )
        best_hp[spec.hyperparam_key] = params
        mdl = _build_tabular_estimator(spec, params, seed=seed, n_jobs=n_jobs)

        X_tr, y_tr = (data.X_tr_z3, data.y_tr_z3) if spec.is_z3 else (data.X_tr, data.y_tr)
        X_va_fit, y_va_fit = (data.X_va_z3_fit, data.y_va_z3_fit) if spec.is_z3 else (data.X_va, data.y_va)
        X_va, X_te = (data.X_va_z3, data.X_te_z3) if spec.is_z3 else (data.X_va, data.X_te)

        es_rounds = es_final if spec.early_stopping_rounds else None
        p_va, fit_s, _ = fit_and_predict_tabular(
            mdl, X_tr, y_tr, X_va,
            X_val=X_va_fit if es_rounds else None,
            y_val=y_va_fit if es_rounds else None,
            early_stopping_rounds=es_rounds,
        )
        t1 = time.perf_counter()
        p_te = mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1

        if spec.is_z3:
            p_va = z3_probs_to_absolute_probs(p_va, data.ref_va)
            p_te = z3_probs_to_absolute_probs(p_te, data.ref_te)

        ml_rows.append(
            evaluate_and_format_row(
                spec.display_name, "Tuned-ML", spec.frame,
                data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
                fit_s, inf_s, seed=seed,
            )
        )
        key = make_pred_key(spec.display_name, plus_to_word=True)
        ml_va_probs[key] = p_va.astype(np.float32)
        ml_te_probs[key] = p_te.astype(np.float32)
        if spec.checkpoint_file:
            joblib.dump(mdl, models_dir / spec.checkpoint_file)

    pd.DataFrame(ml_rows).to_csv(res_dir / "s3a_tuned_ml.csv", index=False)
    np.savez_compressed(preds_dir / "s3a_val_probs.npz", **ml_va_probs)
    np.savez_compressed(preds_dir / "s3a_test_probs.npz", **ml_te_probs)
    save_json(best_hp, res_dir / "s3a_best_hyperparams.json")
    print("[Step 3-A] Traditional ML tuning finished & checkpointed!")


def _train_one_neural_model(
    spec: NeuralModelSpec,
    data: PrimaryBenchmarkData,
    seq_bundles: dict[str, tuple[dict, dict, dict]],
    tr_cfg: dict[str, Any],
    seed: int,
    models_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict, float, float]:
    """Train a single declarative neural model (ResMLP or full-trajectory causal sequence model)."""
    model_seed = seed + spec.seed_offset
    if spec.arch_type == "resmlp":
        mlp_epochs = int(tr_cfg.get("mlp_epochs", 35))
        mlp_patience = int(tr_cfg.get("mlp_patience", 6))
        mlp_batch_size = int(tr_cfg.get("mlp_batch_size", 256))
        if spec.is_z3:
            p_va, p_te, hist, fit_s, inf_s = train_tabular_mlp(
                data.X_tr_z3, data.y_tr_z3, data.X_va_z3_fit, data.y_va_z3_fit, data.X_te_z3,
                **spec.arch_kwargs, lr=spec.lr, weight_decay=spec.weight_decay,
                batch_size=mlp_batch_size, epochs=mlp_epochs, patience=mlp_patience, seed=model_seed,
                is_z3=True, ref_va=data.z3_df.loc[data.va_z3_mask, "ref_move"].values.astype(int), ref_te=data.ref_te,
            )
            if len(p_va) != len(data.y_va):
                p_va_full = np.full((len(data.y_va), 3), 1.0 / 3.0)
                p_va_full[data.z3_df.loc[data.va_mask, "target_z3"].values >= 0] = p_va
                p_va = p_va_full
            return p_va, p_te, hist, fit_s, inf_s
        return train_tabular_mlp(
            data.X_tr, data.y_tr, data.X_va, data.y_va, data.X_te,
            **spec.arch_kwargs, lr=spec.lr, weight_decay=spec.weight_decay,
            batch_size=mlp_batch_size, epochs=mlp_epochs, patience=mlp_patience, seed=model_seed,
        )

    seq_epochs = int(tr_cfg.get("seq_epochs", 70))
    seq_patience = int(tr_cfg.get("seq_patience", 12))
    seq_batch_size = int(tr_cfg.get("seq_batch_size", 16))
    tr_seq, va_seq, te_seq = seq_bundles["z3" if spec.is_z3 else "abs"]
    set_torch_seed(model_seed)
    net = CausalTransformerModel(**spec.arch_kwargs) if spec.arch_type == "transformer" else CausalRNNModel(**spec.arch_kwargs)
    p_va, p_te, hist, fit_s, inf_s, net = train_sequence_model(
        net, tr_seq, va_seq, te_seq,
        z3_mode=spec.is_z3, lr=spec.lr, weight_decay=spec.weight_decay,
        batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=model_seed,
    )
    if spec.checkpoint_file:
        torch.save(net.state_dict(), models_dir / spec.checkpoint_file)
    return p_va, p_te, hist, fit_s, inf_s


def run_dl_and_ensemble_part(
    data: PrimaryBenchmarkData,
    cfg: dict[str, Any],
    res_dir: Path,
    preds_dir: Path,
    models_dir: Path,
) -> None:
    """Part B: Train all 7 PyTorch deep models + fit Val simplex ensemble & temperature scaling."""
    print("\n=== [Step 3-B] PyTorch Deep Tabular & Full-Trajectory Causal Sequence Models (7 models) ===")
    seed = int(cfg["project"]["random_seed"])
    tr_cfg = cfg["training"]
    min_round = int(cfg["splits"]["primary_eval_min_round"])

    assert data.trials is not None
    tr_seq_abs = build_trajectory_tensors(data.trials, data.splits, "train", z3_mode=False, min_eval_round=min_round)
    va_seq_abs = build_trajectory_tensors(data.trials, data.splits, "val", z3_mode=False, min_eval_round=min_round)
    te_seq_abs = build_trajectory_tensors(data.trials, data.splits, "test", z3_mode=False, min_eval_round=min_round)

    tr_seq_z3 = build_trajectory_tensors(data.trials, data.splits, "train", z3_mode=True, min_eval_round=min_round)
    va_seq_z3 = build_trajectory_tensors(data.trials, data.splits, "val", z3_mode=True, min_eval_round=min_round)
    te_seq_z3 = build_trajectory_tensors(data.trials, data.splits, "test", z3_mode=True, min_eval_round=min_round)

    assert (va_seq_abs["y_abs"][va_seq_abs["eval_mask"]] == data.y_va).all()
    assert (te_seq_abs["y_abs"][te_seq_abs["eval_mask"]] == data.y_te).all()
    assert (va_seq_z3["y_abs"][va_seq_z3["eval_mask"]] == data.y_va).all()
    assert (te_seq_z3["y_abs"][te_seq_z3["eval_mask"]] == data.y_te).all()

    verify_sequence_model_causality(CausalRNNModel(27, 64, 2, 0.2, "gru"), 27)
    verify_sequence_model_causality(CausalRNNModel(23, 64, 2, 0.2, "lstm"), 23)
    verify_sequence_model_causality(CausalTransformerModel(23, 64, 4, 2, 128, 0.2), 23)
    print("  [Verified] Strict mathematical causality holds for GRU, LSTM, and Causal Transformer!")

    seq_bundles = {"abs": (tr_seq_abs, va_seq_abs, te_seq_abs), "z3": (tr_seq_z3, va_seq_z3, te_seq_z3)}
    dl_rows: list[dict[str, Any]] = []
    dl_va_probs: dict[str, np.ndarray] = {}
    dl_te_probs: dict[str, np.ndarray] = {}
    dl_histories: dict[str, Any] = {}

    for spec in resolve_neural_model_specs(cfg):
        p_va, p_te, hist, fit_s, inf_s = _train_one_neural_model(
            spec, data, seq_bundles, tr_cfg, seed=seed, models_dir=models_dir
        )
        dl_histories[spec.history_key] = hist
        dl_rows.append(
            evaluate_and_format_row(
                spec.display_name, spec.family, spec.frame,
                data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
                fit_s, inf_s, seed=seed,
            )
        )
        key = make_pred_key(spec.display_name, plus_to_word=True)
        dl_va_probs[key] = p_va.astype(np.float32)
        dl_te_probs[key] = p_te.astype(np.float32)

    # Merge Part A + Part B and fit Val-only Ensemble & Temperature Calibration
    s3a_df = pd.read_csv(res_dir / "s3a_tuned_ml.csv")
    s3a_va = np.load(preds_dir / "s3a_val_probs.npz")
    s3a_te = np.load(preds_dir / "s3a_test_probs.npz")
    with open(res_dir / "s3a_best_hyperparams.json", "r", encoding="utf-8") as f:
        best_hp = json.load(f)

    all_va_lookup = {**{k: s3a_va[k] for k in s3a_va.files}, **dl_va_probs}
    all_te_lookup = {**{k: s3a_te[k] for k in s3a_te.files}, **dl_te_probs}

    print("\n=== [Step 3-C] Post-hoc Temperature Calibration & Diverse Multi-Family Ensemble ===")
    t_gru = fit_temperature_scaling(all_va_lookup[make_pred_key("Causal-GRU (Z3-Equiv)")], data.y_va)
    t_lgb = fit_temperature_scaling(all_va_lookup[make_pred_key("LightGBM (Z3-Tuned)")], data.y_va)

    cand_va = [all_va_lookup[make_pred_key(nm)] for nm in ENSEMBLE_MEMBER_NAMES]
    cand_te = [all_te_lookup[make_pred_key(nm)] for nm in ENSEMBLE_MEMBER_NAMES]

    ens_weights = fit_simplex_ensemble(cand_va, data.y_va)
    print("  Val-Optimized Multi-Family Ensemble Weights:")
    for nm, w in zip(ENSEMBLE_MEMBER_NAMES, ens_weights):
        print(f"    {nm:32s}: {w:.4f}")

    p_va_ens = blend_probabilities(cand_va, ens_weights)
    p_te_ens = blend_probabilities(cand_te, ens_weights)
    t_ens = fit_temperature_scaling(p_va_ens, data.y_va)
    p_va_ens_cal = apply_temperature_scaling(p_va_ens, t_ens)
    p_te_ens_cal = apply_temperature_scaling(p_te_ens, t_ens)

    for ens_name, p_v, p_t in [
        ("Multi-Family Ensemble (Z3)", p_va_ens, p_te_ens),
        ("Multi-Family Ensemble (Z3+TempCal)", p_va_ens_cal, p_te_ens_cal),
    ]:
        dl_rows.append(
            evaluate_and_format_row(
                ens_name, "Ensemble", "Z3-Equiv",
                data.y_va, p_v, data.p_va_ids, data.y_te, p_t, data.p_te_ids,
                0.1, 0.01, seed=seed,
            )
        )
        key = make_pred_key(ens_name, plus_to_word=True)
        dl_va_probs[key] = p_v.astype(np.float32)
        dl_te_probs[key] = p_t.astype(np.float32)

    all_va = {**{k: s3a_va[k] for k in s3a_va.files}, **dl_va_probs}
    all_te = {**{k: s3a_te[k] for k in s3a_te.files}, **dl_te_probs}
    res_df = pd.concat([s3a_df, pd.DataFrame(dl_rows)], ignore_index=True).sort_values("test_log_loss").reset_index(drop=True)
    res_df.to_csv(res_dir / "s3_tuned_ml_and_dl.csv", index=False)
    np.savez_compressed(preds_dir / "s3_val_probs.npz", **all_va)
    np.savez_compressed(preds_dir / "s3_test_probs.npz", **all_te)
    save_json(
        {
            "best_hyperparams": best_hp,
            "temperatures": {"gru_z3": t_gru, "lgbm_z3": t_lgb, "ensemble": t_ens},
            "ensemble_weights": {nm: float(w) for nm, w in zip(ENSEMBLE_MEMBER_NAMES, ens_weights)},
        },
        res_dir / "s3_tuning_and_ensemble_meta.json",
    )
    save_json(dl_histories, res_dir / "s3_dl_histories.json")

    print("\n=== [Step 3] Combined Leaderboard Sorted by Test Log Loss ===")
    print(
        res_df[["model", "family", "frame", "val_acc", "val_log_loss", "test_acc", "test_log_loss", "test_brier", "test_ece"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n[Step 3] Completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Tune traditional ML, train deep models, calibrate & ensemble.")
    parser.add_argument("--part", choices=["ml", "dl", "all"], default="all")
    parser.add_argument(
        "--tuning-mode",
        choices=["fixed", "search"],
        default="fixed",
        help="'fixed' retrains all models from scratch using configs/fixed_hyperparams.json; 'search' runs fresh Optuna/grid search.",
    )
    parser.add_argument(
        "--allow-cache",
        action="store_true",
        help="Only in --tuning-mode search: reuse existing results/s3_*_tune/optuna CSVs if present.",
    )
    args = parser.parse_args()

    cfg = load_config(ROOT)
    fixed_hp_all = load_fixed_hyperparams(ROOT / "configs" / "fixed_hyperparams.json") if args.tuning_mode == "fixed" else {}
    if args.tuning_mode == "fixed":
        print("[Step 3] Mode = FIXED: freshly retraining all models using audited configs/fixed_hyperparams.json.")
    else:
        tr_cfg = cfg["training"]
        print(
            f"[Step 3] Mode = SEARCH (allow_cache={args.allow_cache}): "
            f"LGBM_Z3={tr_cfg.get('optuna_trials_lgbm_z3', 30)}, LGBM_Abs={tr_cfg.get('optuna_trials_lgbm_abs', 20)}, "
            f"XGB_Z3={tr_cfg.get('optuna_trials_xgb_z3', 18)}, XGB_Abs={tr_cfg.get('optuna_trials_xgb_abs', 18)} trials."
        )

    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    models_dir = ROOT / "models"
    preds_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    data = load_primary_benchmark_data(ROOT, cfg, load_trials=(args.part in ("dl", "all")))
    if args.part in ("ml", "all"):
        run_tuned_ml_part(data, cfg, args.tuning_mode, args.allow_cache, fixed_hp_all, res_dir, preds_dir, models_dir)
    if args.part in ("dl", "all"):
        run_dl_and_ensemble_part(data, cfg, res_dir, preds_dir, models_dir)


if __name__ == "__main__":
    main()
