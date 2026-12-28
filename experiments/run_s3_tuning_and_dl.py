"""Stage S3: Optuna Hyperparameter Optimization (--part ml), PyTorch Deep Sequence Models (--part dl), Calibration & Ensemble.

Strict anti-leakage protocol:
  - Hyperparameter search optimizes strictly on Dev (Train->Val player split / Dev Group CV).
  - Early stopping, temperature scaling, and ensemble weights are fit ONLY on Val players.
  - The 37 independent Test players are NEVER used during tuning, early stopping, or ensembling.
  - Full checkpointing per model supports seamless resume & reproducibility.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import yaml
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import save_json
from src.deep_models import (
    CausalRNNModel,
    CausalTransformerModel,
    build_trajectory_tensors,
    train_sequence_model,
    train_tabular_mlp,
    verify_sequence_model_causality,
)
from src.features import z3_probs_to_absolute_probs
from src.metrics import evaluate_predictions, normalize_probs
from src.traditional_ml import fit_and_predict_tabular


def fit_temperature_scaling(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    p = normalize_probs(probs_val)
    logits = np.log(p)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        e = np.exp(scaled)
        q = e / e.sum(axis=1, keepdims=True)
        return float(log_loss(y_val, np.clip(q, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(nll, x0=[0.0], method="BFGS")
    return float(np.exp(res.x[0]))


def apply_temperature_scaling(probs: np.ndarray, temp: float) -> np.ndarray:
    p = normalize_probs(probs)
    logits = np.log(p) / temp
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_simplex_ensemble(probs_list_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    k = len(probs_list_val)

    def obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        blend = sum(w[i] * probs_list_val[i] for i in range(k))
        return float(log_loss(y_val, np.clip(blend, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(obj, x0=np.zeros(k), method="BFGS")
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


def fast_optuna_lgbm_val(
    X_tr, y_tr, X_va_fit, y_va_fit, X_va_eval, y_va_abs, ref_va, is_z3: bool, n_trials: int, seed: int, n_jobs: int
):
    """Optuna TPE optimizing held-out Val-player Log Loss (37 unseen players, zero Test access)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []

    def objective(trial) -> float:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "n_estimators": 600,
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
        mdl = lgb.LGBMClassifier(**params)
        p_va, _, _ = fit_and_predict_tabular(mdl, X_tr, y_tr, X_va_eval, X_va_fit, y_va_fit, early_stopping_rounds=35)
        if is_z3:
            p_va = z3_probs_to_absolute_probs(p_va, ref_va)
        ll = float(log_loss(y_va_abs, normalize_probs(p_va), labels=[0, 1, 2]))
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


def fast_optuna_xgb_val(
    X_tr, y_tr, X_va_fit, y_va_fit, X_va_eval, y_va_abs, ref_va, is_z3: bool, n_trials: int, seed: int, n_jobs: int
):
    """Optuna TPE for XGBoost optimizing held-out Val-player Log Loss (37 unseen players)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []

    def objective(trial) -> float:
        params = {
            "objective": "multi:softprob",
            "num_class": 3,
            "n_estimators": 600,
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
        mdl = xgb.XGBClassifier(**params)
        p_va, _, _ = fit_and_predict_tabular(mdl, X_tr, y_tr, X_va_eval, X_va_fit, y_va_fit, early_stopping_rounds=35)
        if is_z3:
            p_va = z3_probs_to_absolute_probs(p_va, ref_va)
        ll = float(log_loss(y_va_abs, normalize_probs(p_va), labels=[0, 1, 2]))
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


def main() -> None:
    parser = argparse.ArgumentParser()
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

    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["random_seed"]
    tr_cfg = cfg["training"]
    n_jobs = int(tr_cfg["n_jobs"])
    n_trials_lgb_z3 = int(tr_cfg.get("optuna_trials_lgbm_z3", 30))
    n_trials_lgb_abs = int(tr_cfg.get("optuna_trials_lgbm_abs", 20))
    n_trials_xgb_z3 = int(tr_cfg.get("optuna_trials_xgb_z3", 18))
    n_trials_xgb_abs = int(tr_cfg.get("optuna_trials_xgb_abs", 18))
    mlp_epochs = int(tr_cfg.get("mlp_epochs", 35))
    mlp_patience = int(tr_cfg.get("mlp_patience", 6))
    seq_epochs = int(tr_cfg.get("seq_epochs", 70))
    seq_patience = int(tr_cfg.get("seq_patience", 12))
    seq_batch_size = int(tr_cfg.get("seq_batch_size", 16))
    min_round = cfg["splits"]["primary_eval_min_round"]

    fixed_hp_all = {}
    if args.tuning_mode == "fixed":
        with open(ROOT / "configs/fixed_hyperparams.json", "r", encoding="utf-8") as f:
            fixed_hp_all = json.load(f)["best_hyperparams"]
        print("[S3] Mode = FIXED: freshly retraining all models using audited configs/fixed_hyperparams.json (zero saved predictions reused).")
    else:
        print(
            f"[S3] Mode = SEARCH (allow_cache={args.allow_cache}): "
            f"LGBM_Z3={n_trials_lgb_z3}, LGBM_Abs={n_trials_lgb_abs}, XGB_Z3={n_trials_xgb_z3}, XGB_Abs={n_trials_xgb_abs} trials."
        )
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    models_dir = ROOT / "models"
    preds_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    abs_df = pd.read_parquet(proc_dir / "primary_features_w10.parquet")
    z3_df = pd.read_parquet(proc_dir / "primary_features_z3_w10.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")

    with open(res_dir / "s1_data_audit_and_features.json", "r", encoding="utf-8") as f:
        s1_meta = json.load(f)

    abs_feat_cols = [c for cols in s1_meta["feature_groups"].values() for c in cols]
    z3_feat_cols = s1_meta["z3_feature_names"]

    abs_df = abs_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")

    eval_mask = (abs_df["round_index"] >= min_round) & (abs_df["is_valid_target"])
    tr_mask = eval_mask & (abs_df["split"] == "train")
    va_mask = eval_mask & (abs_df["split"] == "val")
    te_mask = eval_mask & (abs_df["split"] == "test")

    tr_z3_mask = tr_mask & (z3_df["target_z3"] >= 0)
    va_z3_mask = va_mask & (z3_df["target_z3"] >= 0)

    X_tr = abs_df.loc[tr_mask, abs_feat_cols].values.astype(np.float32)
    y_tr = abs_df.loc[tr_mask, "human_move"].values.astype(int)
    X_va = abs_df.loc[va_mask, abs_feat_cols].values.astype(np.float32)
    y_va = abs_df.loc[va_mask, "human_move"].values.astype(int)
    X_te = abs_df.loc[te_mask, abs_feat_cols].values.astype(np.float32)
    y_te = abs_df.loc[te_mask, "human_move"].values.astype(int)

    p_va_ids = abs_df.loc[va_mask, "player_id"].values
    p_te_ids = abs_df.loc[te_mask, "player_id"].values

    X_tr_z3 = z3_df.loc[tr_z3_mask, z3_feat_cols].values.astype(np.float32)
    y_tr_z3 = z3_df.loc[tr_z3_mask, "target_z3"].values.astype(int)
    X_va_z3_fit = z3_df.loc[va_z3_mask, z3_feat_cols].values.astype(np.float32)
    y_va_z3_fit = z3_df.loc[va_z3_mask, "target_z3"].values.astype(int)
    X_va_z3 = z3_df.loc[va_mask, z3_feat_cols].values.astype(np.float32)
    X_te_z3 = z3_df.loc[te_mask, z3_feat_cols].values.astype(np.float32)
    ref_va = z3_df.loc[va_mask, "ref_move"].values.astype(int)
    ref_te = z3_df.loc[te_mask, "ref_move"].values.astype(int)

    def make_key(name: str) -> str:
        return name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("+", "plus")

    def eval_row(name: str, family: str, frame: str, p_va: np.ndarray, p_te: np.ndarray, fit_s: float, inf_s: float) -> dict:
        m_va = evaluate_predictions(y_va, p_va, p_va_ids, n_bootstrap=1000, seed=seed)
        m_te = evaluate_predictions(y_te, p_te, p_te_ids, n_bootstrap=2000, seed=seed)
        print(
            f"  [{family:13s}] {name:36s} | Val Acc={m_va['accuracy']:.4f} LL={m_va['log_loss']:.4f} | "
            f"Test Acc={m_te['accuracy']:.4f} [{m_te['player_acc_ci95_lo']:.4f},{m_te['player_acc_ci95_hi']:.4f}] "
            f"LL={m_te['log_loss']:.4f} Brier={m_te['brier_score']:.4f} ECE={m_te['ece']:.4f} ({fit_s:.1f}s)"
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

    # =========================================================================
    # PART A: OPTUNA & GRID HYPERPARAMETER OPTIMIZATION (TRADITIONAL ML)
    # =========================================================================
    if args.part in ("ml", "all"):
        print("\n=== [S3-A] Traditional ML Hyperparameter Optimization (Zero Test Leakage) ===")
        ml_rows = []
        ml_va_probs = {}
        ml_te_probs = {}
        best_hp = {}

        # 1. LogisticRegression (Z3-Tuned)
        from src.traditional_ml import tune_logistic_regression, tune_random_forest

        lr_csv = res_dir / "s3_tune_lr_z3.csv"
        if args.tuning_mode == "fixed":
            lr_best = dict(fixed_hp_all["LogisticRegression_Z3"])
            print(f"-> Retraining LogisticRegression (Z3) with fixed C={lr_best['C']}...")
        elif args.allow_cache and lr_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_tune_lr_z3.csv...")
            lr_hist = pd.read_csv(lr_csv)
            lr_best_row = lr_hist.sort_values("cv_log_loss").iloc[0]
            lr_best = {"C": float(lr_best_row["C"]), "cv_log_loss": float(lr_best_row["cv_log_loss"])}
        else:
            print("-> Tuning Logistic Regression (Z3-Equiv)...")
            dev_z3_m = (eval_mask & abs_df["split"].isin(["train", "val"]) & (z3_df["target_z3"] >= 0))
            lr_best, lr_hist = tune_logistic_regression(
                z3_df.loc[dev_z3_m, z3_feat_cols].values.astype(np.float32),
                z3_df.loc[dev_z3_m, "target_z3"].values.astype(int),
                z3_df.loc[dev_z3_m, "cv_fold"].values.astype(int),
                is_z3=True,
                ref_dev=z3_df.loc[dev_z3_m, "ref_move"].values.astype(int),
                y_abs_dev=z3_df.loc[dev_z3_m, "human_move"].values.astype(int),
                seed=seed,
            )
            lr_hist.to_csv(lr_csv, index=False)
        best_hp["LogisticRegression_Z3"] = lr_best
        lr_mdl = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, C=float(lr_best["C"]), random_state=seed))])
        p_va_rel, fit_s, _ = fit_and_predict_tabular(lr_mdl, X_tr_z3, y_tr_z3, X_va_z3)
        t1 = time.perf_counter()
        p_te_rel = lr_mdl.predict_proba(X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_lr = z3_probs_to_absolute_probs(p_va_rel, ref_va)
        p_te_lr = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        ml_rows.append(eval_row("LogisticRegression (Z3-Tuned)", "Tuned-ML", "Z3-Equiv", p_va_lr, p_te_lr, fit_s, inf_s))
        ml_va_probs[make_key("LogisticRegression (Z3-Tuned)")] = p_va_lr.astype(np.float32)
        ml_te_probs[make_key("LogisticRegression (Z3-Tuned)")] = p_te_lr.astype(np.float32)
        joblib.dump(lr_mdl, models_dir / "lr_z3_tuned.joblib")

        # 2. RandomForest (Z3-Tuned)
        rf_csv = res_dir / "s3_tune_rf_z3.csv"
        if args.tuning_mode == "fixed":
            rf_params = dict(fixed_hp_all["RandomForest_Z3"])
            best_hp["RandomForest_Z3"] = dict(rf_params)
            print(f"-> Retraining RandomForest (Z3) with fixed params {rf_params}...")
        elif args.allow_cache and rf_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_tune_rf_z3.csv...")
            rf_hist = pd.read_csv(rf_csv)
            rf_br = rf_hist.sort_values("cv_log_loss").iloc[0]
            mf_val = rf_br["max_features"]
            try:
                mf_val = float(mf_val)
            except (ValueError, TypeError):
                mf_val = str(mf_val)
            rf_params = {
                "n_estimators": 300,
                "max_depth": int(rf_br["max_depth"]),
                "min_samples_leaf": int(rf_br["min_samples_leaf"]),
                "max_features": mf_val,
            }
            best_hp["RandomForest_Z3"] = {**rf_params, "cv_log_loss": float(rf_br["cv_log_loss"])}
        else:
            print("-> Tuning Random Forest (Z3-Equiv)...")
            dev_z3_m = (eval_mask & abs_df["split"].isin(["train", "val"]) & (z3_df["target_z3"] >= 0))
            rf_best, rf_hist = tune_random_forest(
                z3_df.loc[dev_z3_m, z3_feat_cols].values.astype(np.float32),
                z3_df.loc[dev_z3_m, "target_z3"].values.astype(int),
                z3_df.loc[dev_z3_m, "cv_fold"].values.astype(int),
                is_z3=True,
                ref_dev=z3_df.loc[dev_z3_m, "ref_move"].values.astype(int),
                y_abs_dev=z3_df.loc[dev_z3_m, "human_move"].values.astype(int),
                seed=seed,
                n_jobs=n_jobs,
            )
            rf_hist.to_csv(rf_csv, index=False)
            best_hp["RandomForest_Z3"] = rf_best
            rf_params = {k: v for k, v in rf_best.items() if k != "cv_log_loss"}
        rf_mdl = RandomForestClassifier(**rf_params, n_jobs=n_jobs, random_state=seed)
        p_va_rel, fit_s, _ = fit_and_predict_tabular(rf_mdl, X_tr_z3, y_tr_z3, X_va_z3)
        t1 = time.perf_counter()
        p_te_rel = rf_mdl.predict_proba(X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_rf = z3_probs_to_absolute_probs(p_va_rel, ref_va)
        p_te_rf = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        ml_rows.append(eval_row("RandomForest (Z3-Tuned)", "Tuned-ML", "Z3-Equiv", p_va_rf, p_te_rf, fit_s, inf_s))
        ml_va_probs[make_key("RandomForest (Z3-Tuned)")] = p_va_rf.astype(np.float32)
        ml_te_probs[make_key("RandomForest (Z3-Tuned)")] = p_te_rf.astype(np.float32)

        # 3. LightGBM (Abs-Tuned)
        lgb_abs_csv = res_dir / "s3_optuna_lgbm_abs.csv"
        if args.tuning_mode == "fixed":
            lgb_abs_best = {**fixed_hp_all["LightGBM_Abs"], "n_jobs": n_jobs}
            print("-> Retraining LightGBM (Absolute) with fixed audited hyperparams...")
        elif args.allow_cache and lgb_abs_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_optuna_lgbm_abs.csv...")
            h = pd.read_csv(lgb_abs_csv)
            br = h.sort_values("cv_log_loss").iloc[0]
            lgb_abs_best = {
                "objective": "multiclass", "num_class": 3, "n_estimators": 800, "subsample_freq": 1,
                "learning_rate": float(br["learning_rate"]), "num_leaves": int(br["num_leaves"]),
                "max_depth": int(br["max_depth"]), "min_child_samples": int(br["min_child_samples"]),
                "subsample": float(br["subsample"]), "colsample_bytree": float(br["colsample_bytree"]),
                "reg_alpha": float(br["reg_alpha"]), "reg_lambda": float(br["reg_lambda"]),
                "random_state": seed, "n_jobs": n_jobs, "verbose": -1,
            }
        else:
            print(f"-> Tuning LightGBM (Absolute) via Optuna ({n_trials_lgb_abs} trials)...")
            lgb_abs_best, h = fast_optuna_lgbm_val(X_tr, y_tr, X_va, y_va, X_va, y_va, None, False, n_trials_lgb_abs, seed, n_jobs)
            h.to_csv(lgb_abs_csv, index=False)
        best_hp["LightGBM_Abs"] = lgb_abs_best
        lgb_abs_mdl = lgb.LGBMClassifier(**lgb_abs_best)
        p_va_la, fit_s, _ = fit_and_predict_tabular(lgb_abs_mdl, X_tr, y_tr, X_va, X_va, y_va, early_stopping_rounds=40)
        t1 = time.perf_counter()
        p_te_la = lgb_abs_mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1
        ml_rows.append(eval_row("LightGBM (Abs-Tuned)", "Tuned-ML", "Absolute", p_va_la, p_te_la, fit_s, inf_s))
        ml_va_probs[make_key("LightGBM (Abs-Tuned)")] = p_va_la.astype(np.float32)
        ml_te_probs[make_key("LightGBM (Abs-Tuned)")] = p_te_la.astype(np.float32)
        joblib.dump(lgb_abs_mdl, models_dir / "lgbm_abs_tuned.joblib")

        # 4. LightGBM (Z3-Tuned)
        lgb_z3_csv = res_dir / "s3_optuna_lgbm_z3.csv"
        if args.tuning_mode == "fixed":
            lgb_z3_best = {**fixed_hp_all["LightGBM_Z3"], "n_jobs": n_jobs}
            print("-> Retraining LightGBM (Z3-Equiv) with fixed audited hyperparams...")
        elif args.allow_cache and lgb_z3_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_optuna_lgbm_z3.csv...")
            h = pd.read_csv(lgb_z3_csv)
            br = h.sort_values("cv_log_loss").iloc[0]
            lgb_z3_best = {
                "objective": "multiclass", "num_class": 3, "n_estimators": 800, "subsample_freq": 1,
                "learning_rate": float(br["learning_rate"]), "num_leaves": int(br["num_leaves"]),
                "max_depth": int(br["max_depth"]), "min_child_samples": int(br["min_child_samples"]),
                "subsample": float(br["subsample"]), "colsample_bytree": float(br["colsample_bytree"]),
                "reg_alpha": float(br["reg_alpha"]), "reg_lambda": float(br["reg_lambda"]),
                "random_state": seed + 1, "n_jobs": n_jobs, "verbose": -1,
            }
        else:
            print(f"-> Tuning LightGBM (Z3-Equiv) via Optuna ({n_trials_lgb_z3} trials)...")
            lgb_z3_best, lgb_z3_hist = fast_optuna_lgbm_val(
                X_tr_z3, y_tr_z3, X_va_z3_fit, y_va_z3_fit, X_va_z3, y_va, ref_va, True, n_trials_lgb_z3, seed + 1, n_jobs
            )
            lgb_z3_hist.to_csv(lgb_z3_csv, index=False)
        best_hp["LightGBM_Z3"] = lgb_z3_best
        lgb_z3_mdl = lgb.LGBMClassifier(**lgb_z3_best)
        p_va_rel, fit_s, _ = fit_and_predict_tabular(lgb_z3_mdl, X_tr_z3, y_tr_z3, X_va_z3, X_va_z3_fit, y_va_z3_fit, early_stopping_rounds=40)
        t1 = time.perf_counter()
        p_te_rel = lgb_z3_mdl.predict_proba(X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_lz = z3_probs_to_absolute_probs(p_va_rel, ref_va)
        p_te_lz = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        ml_rows.append(eval_row("LightGBM (Z3-Tuned)", "Tuned-ML", "Z3-Equiv", p_va_lz, p_te_lz, fit_s, inf_s))
        ml_va_probs[make_key("LightGBM (Z3-Tuned)")] = p_va_lz.astype(np.float32)
        ml_te_probs[make_key("LightGBM (Z3-Tuned)")] = p_te_lz.astype(np.float32)
        joblib.dump(lgb_z3_mdl, models_dir / "lgbm_z3_tuned.joblib")

        # 5. XGBoost (Abs-Tuned)
        xgb_abs_csv = res_dir / "s3_optuna_xgb_abs.csv"
        if args.tuning_mode == "fixed":
            xgb_abs_best = {**fixed_hp_all["XGBoost_Abs"], "n_jobs": n_jobs}
            print("-> Retraining XGBoost (Absolute) with fixed audited hyperparams...")
        elif args.allow_cache and xgb_abs_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_optuna_xgb_abs.csv...")
            h = pd.read_csv(xgb_abs_csv)
            br = h.sort_values("cv_log_loss").iloc[0]
            xgb_abs_best = {
                "objective": "multi:softprob", "num_class": 3, "n_estimators": 800,
                "learning_rate": float(br["learning_rate"]), "max_depth": int(br["max_depth"]),
                "min_child_weight": float(br["min_child_weight"]), "subsample": float(br["subsample"]),
                "colsample_bytree": float(br["colsample_bytree"]), "reg_alpha": float(br["reg_alpha"]),
                "reg_lambda": float(br["reg_lambda"]), "gamma": float(br["gamma"]),
                "eval_metric": "mlogloss", "tree_method": "hist", "random_state": seed, "n_jobs": n_jobs,
            }
        else:
            print(f"-> Tuning XGBoost (Absolute) via Optuna ({n_trials_xgb_abs} trials)...")
            xgb_abs_best, xgb_abs_hist = fast_optuna_xgb_val(
                X_tr, y_tr, X_va, y_va, X_va, y_va, None, False, n_trials_xgb_abs, seed, n_jobs
            )
            xgb_abs_hist.to_csv(xgb_abs_csv, index=False)
        best_hp["XGBoost_Abs"] = xgb_abs_best
        xgb_abs_mdl = xgb.XGBClassifier(**xgb_abs_best)
        p_va_xa, fit_s, _ = fit_and_predict_tabular(xgb_abs_mdl, X_tr, y_tr, X_va, X_va, y_va, early_stopping_rounds=40)
        t1 = time.perf_counter()
        p_te_xa = xgb_abs_mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1
        ml_rows.append(eval_row("XGBoost (Abs-Tuned)", "Tuned-ML", "Absolute", p_va_xa, p_te_xa, fit_s, inf_s))
        ml_va_probs[make_key("XGBoost (Abs-Tuned)")] = p_va_xa.astype(np.float32)
        ml_te_probs[make_key("XGBoost (Abs-Tuned)")] = p_te_xa.astype(np.float32)
        joblib.dump(xgb_abs_mdl, models_dir / "xgb_abs_tuned.joblib")

        # 6. XGBoost (Z3-Tuned)
        xgb_z3_csv = res_dir / "s3_optuna_xgb_z3.csv"
        if args.tuning_mode == "fixed":
            xgb_z3_best = {**fixed_hp_all["XGBoost_Z3"], "n_jobs": n_jobs}
            print("-> Retraining XGBoost (Z3-Equiv) with fixed audited hyperparams...")
        elif args.allow_cache and xgb_z3_csv.exists():
            print("-> [CACHE] Reusing existing results/s3_optuna_xgb_z3.csv...")
            h = pd.read_csv(xgb_z3_csv)
            br = h.sort_values("cv_log_loss").iloc[0]
            xgb_z3_best = {
                "objective": "multi:softprob", "num_class": 3, "n_estimators": 800,
                "learning_rate": float(br["learning_rate"]), "max_depth": int(br["max_depth"]),
                "min_child_weight": float(br["min_child_weight"]), "subsample": float(br["subsample"]),
                "colsample_bytree": float(br["colsample_bytree"]), "reg_alpha": float(br["reg_alpha"]),
                "reg_lambda": float(br["reg_lambda"]), "gamma": float(br["gamma"]),
                "eval_metric": "mlogloss", "tree_method": "hist", "random_state": seed + 2, "n_jobs": n_jobs,
            }
        else:
            print(f"-> Tuning XGBoost (Z3-Equiv) via Optuna ({n_trials_xgb_z3} trials)...")
            xgb_z3_best, xgb_z3_hist = fast_optuna_xgb_val(
                X_tr_z3, y_tr_z3, X_va_z3_fit, y_va_z3_fit, X_va_z3, y_va, ref_va, True, n_trials_xgb_z3, seed + 2, n_jobs
            )
            xgb_z3_hist.to_csv(xgb_z3_csv, index=False)
        best_hp["XGBoost_Z3"] = xgb_z3_best
        xgb_z3_mdl = xgb.XGBClassifier(**xgb_z3_best)
        p_va_rel, fit_s, _ = fit_and_predict_tabular(xgb_z3_mdl, X_tr_z3, y_tr_z3, X_va_z3, X_va_z3_fit, y_va_z3_fit, early_stopping_rounds=40)
        t1 = time.perf_counter()
        p_te_rel = xgb_z3_mdl.predict_proba(X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_xz = z3_probs_to_absolute_probs(p_va_rel, ref_va)
        p_te_xz = z3_probs_to_absolute_probs(p_te_rel, ref_te)
        ml_rows.append(eval_row("XGBoost (Z3-Tuned)", "Tuned-ML", "Z3-Equiv", p_va_xz, p_te_xz, fit_s, inf_s))
        ml_va_probs[make_key("XGBoost (Z3-Tuned)")] = p_va_xz.astype(np.float32)
        ml_te_probs[make_key("XGBoost (Z3-Tuned)")] = p_te_xz.astype(np.float32)
        joblib.dump(xgb_z3_mdl, models_dir / "xgb_z3_tuned.joblib")

        pd.DataFrame(ml_rows).to_csv(res_dir / "s3a_tuned_ml.csv", index=False)
        np.savez_compressed(preds_dir / "s3a_val_probs.npz", **ml_va_probs)
        np.savez_compressed(preds_dir / "s3a_test_probs.npz", **ml_te_probs)
        save_json(best_hp, res_dir / "s3a_best_hyperparams.json")
        print("[S3-A] Traditional ML Optuna tuning finished & checkpointed!")

    # =========================================================================
    # PART B: PYTORCH DEEP LEARNING + FULL-TRAJECTORY SEQUENCE MODELS + ENSEMBLE
    # =========================================================================
    if args.part in ("dl", "all"):
        print("\n=== [S3-B] PyTorch Deep Tabular & Full-Trajectory Causal Sequence Models ===")
        dl_rows = []
        dl_va_probs = {}
        dl_te_probs = {}
        dl_histories = {}

        # 7. Residual Tabular MLP (Absolute & Z3-Equiv)
        p_va_mlp_abs, p_te_mlp_abs, h_mlp_abs, fit_s, inf_s = train_tabular_mlp(
            X_tr, y_tr, X_va, y_va, X_te, hidden_dim=128, n_blocks=2, dropout=0.35, lr=1e-3, weight_decay=2e-2, epochs=mlp_epochs, patience=mlp_patience, seed=seed
        )
        dl_histories["ResidualMLP_Abs"] = h_mlp_abs
        dl_rows.append(eval_row("Residual-MLP (Absolute)", "Deep-Tabular", "Absolute", p_va_mlp_abs, p_te_mlp_abs, fit_s, inf_s))
        dl_va_probs[make_key("Residual-MLP (Absolute)")] = p_va_mlp_abs.astype(np.float32)
        dl_te_probs[make_key("Residual-MLP (Absolute)")] = p_te_mlp_abs.astype(np.float32)

        p_va_mlp_z3, p_te_mlp_z3, h_mlp_z3, fit_s, inf_s = train_tabular_mlp(
            X_tr_z3, y_tr_z3, X_va_z3_fit, y_va_z3_fit, X_te_z3,
            hidden_dim=128, n_blocks=2, dropout=0.35, lr=1e-3, weight_decay=2e-2, epochs=mlp_epochs, patience=mlp_patience, seed=seed + 3,
            is_z3=True, ref_va=z3_df.loc[va_z3_mask, "ref_move"].values.astype(int), ref_te=ref_te,
        )
        if len(p_va_mlp_z3) != len(y_va):
            p_va_full = np.full((len(y_va), 3), 1.0 / 3.0)
            p_va_full[z3_df.loc[va_mask, "target_z3"].values >= 0] = p_va_mlp_z3
            p_va_mlp_z3 = p_va_full
        dl_histories["ResidualMLP_Z3"] = h_mlp_z3
        dl_rows.append(eval_row("Residual-MLP (Z3-Equiv)", "Deep-Tabular", "Z3-Equiv", p_va_mlp_z3, p_te_mlp_z3, fit_s, inf_s))
        dl_va_probs[make_key("Residual-MLP (Z3-Equiv)")] = p_va_mlp_z3.astype(np.float32)
        dl_te_probs[make_key("Residual-MLP (Z3-Equiv)")] = p_te_mlp_z3.astype(np.float32)

        # Full 300-round trajectory tensors
        tr_seq_abs = build_trajectory_tensors(trials, splits, "train", z3_mode=False, min_eval_round=min_round)
        va_seq_abs = build_trajectory_tensors(trials, splits, "val", z3_mode=False, min_eval_round=min_round)
        te_seq_abs = build_trajectory_tensors(trials, splits, "test", z3_mode=False, min_eval_round=min_round)

        tr_seq_z3 = build_trajectory_tensors(trials, splits, "train", z3_mode=True, min_eval_round=min_round)
        va_seq_z3 = build_trajectory_tensors(trials, splits, "val", z3_mode=True, min_eval_round=min_round)
        te_seq_z3 = build_trajectory_tensors(trials, splits, "test", z3_mode=True, min_eval_round=min_round)

        assert (va_seq_abs["y_abs"][va_seq_abs["eval_mask"]] == y_va).all()
        assert (te_seq_abs["y_abs"][te_seq_abs["eval_mask"]] == y_te).all()
        assert (va_seq_z3["y_abs"][va_seq_z3["eval_mask"]] == y_va).all()
        assert (te_seq_z3["y_abs"][te_seq_z3["eval_mask"]] == y_te).all()

        verify_sequence_model_causality(CausalRNNModel(27, 64, 2, 0.2, "gru"), 27)
        verify_sequence_model_causality(CausalRNNModel(23, 64, 2, 0.2, "lstm"), 23)
        verify_sequence_model_causality(CausalTransformerModel(23, 64, 4, 2, 128, 0.2), 23)
        print("  [Verified] Strict mathematical causality holds for GRU, LSTM, and Causal Transformer!")

        # 8. Causal-GRU (Absolute)
        gru_abs = CausalRNNModel(in_dim=27, hidden_dim=96, num_layers=2, dropout=0.25, rnn_type="gru")
        p_va_ga, p_te_ga, h_ga, fit_s, inf_s, gru_abs = train_sequence_model(
            gru_abs, tr_seq_abs, va_seq_abs, te_seq_abs, z3_mode=False, lr=2e-3, weight_decay=1e-2, batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=seed
        )
        dl_histories["CausalGRU_Abs"] = h_ga
        dl_rows.append(eval_row("Causal-GRU (Absolute)", "Deep-Sequence", "Absolute", p_va_ga, p_te_ga, fit_s, inf_s))
        dl_va_probs[make_key("Causal-GRU (Absolute)")] = p_va_ga.astype(np.float32)
        dl_te_probs[make_key("Causal-GRU (Absolute)")] = p_te_ga.astype(np.float32)
        torch.save(gru_abs.state_dict(), models_dir / "causal_gru_abs.pt")

        # 9. Causal-GRU (Z3-Equiv)
        gru_z3 = CausalRNNModel(in_dim=23, hidden_dim=96, num_layers=2, dropout=0.25, rnn_type="gru")
        p_va_gz, p_te_gz, h_gz, fit_s, inf_s, gru_z3 = train_sequence_model(
            gru_z3, tr_seq_z3, va_seq_z3, te_seq_z3, z3_mode=True, lr=2e-3, weight_decay=1e-2, batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=seed + 1
        )
        dl_histories["CausalGRU_Z3"] = h_gz
        dl_rows.append(eval_row("Causal-GRU (Z3-Equiv)", "Deep-Sequence", "Z3-Equiv", p_va_gz, p_te_gz, fit_s, inf_s))
        dl_va_probs[make_key("Causal-GRU (Z3-Equiv)")] = p_va_gz.astype(np.float32)
        dl_te_probs[make_key("Causal-GRU (Z3-Equiv)")] = p_te_gz.astype(np.float32)
        torch.save(gru_z3.state_dict(), models_dir / "causal_gru_z3.pt")

        # 10. Causal-LSTM (Z3-Equiv)
        lstm_z3 = CausalRNNModel(in_dim=23, hidden_dim=96, num_layers=2, dropout=0.25, rnn_type="lstm")
        p_va_lz3, p_te_lz3, h_lz3, fit_s, inf_s, lstm_z3 = train_sequence_model(
            lstm_z3, tr_seq_z3, va_seq_z3, te_seq_z3, z3_mode=True, lr=2e-3, weight_decay=1e-2, batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=seed + 2
        )
        dl_histories["CausalLSTM_Z3"] = h_lz3
        dl_rows.append(eval_row("Causal-LSTM (Z3-Equiv)", "Deep-Sequence", "Z3-Equiv", p_va_lz3, p_te_lz3, fit_s, inf_s))
        dl_va_probs[make_key("Causal-LSTM (Z3-Equiv)")] = p_va_lz3.astype(np.float32)
        dl_te_probs[make_key("Causal-LSTM (Z3-Equiv)")] = p_te_lz3.astype(np.float32)
        torch.save(lstm_z3.state_dict(), models_dir / "causal_lstm_z3.pt")

        # 11. Causal-Transformer (Absolute)
        tf_abs = CausalTransformerModel(in_dim=27, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.20)
        p_va_ta, p_te_ta, h_ta, fit_s, inf_s, tf_abs = train_sequence_model(
            tf_abs, tr_seq_abs, va_seq_abs, te_seq_abs, z3_mode=False, lr=2e-3, weight_decay=1e-2, batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=seed + 3
        )
        dl_histories["CausalTransformer_Abs"] = h_ta
        dl_rows.append(eval_row("Causal-Transformer (Absolute)", "Deep-Sequence", "Absolute", p_va_ta, p_te_ta, fit_s, inf_s))
        dl_va_probs[make_key("Causal-Transformer (Absolute)")] = p_va_ta.astype(np.float32)
        dl_te_probs[make_key("Causal-Transformer (Absolute)")] = p_te_ta.astype(np.float32)
        torch.save(tf_abs.state_dict(), models_dir / "causal_transformer_abs.pt")

        # 12. Causal-Transformer (Z3-Equiv)
        tf_z3 = CausalTransformerModel(in_dim=23, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.20)
        p_va_tz, p_te_tz, h_tz, fit_s, inf_s, tf_z3 = train_sequence_model(
            tf_z3, tr_seq_z3, va_seq_z3, te_seq_z3, z3_mode=True, lr=2e-3, weight_decay=1e-2, batch_size=seq_batch_size, epochs=seq_epochs, patience=seq_patience, seed=seed + 4
        )
        dl_histories["CausalTransformer_Z3"] = h_tz
        dl_rows.append(eval_row("Causal-Transformer (Z3-Equiv)", "Deep-Sequence", "Z3-Equiv", p_va_tz, p_te_tz, fit_s, inf_s))
        dl_va_probs[make_key("Causal-Transformer (Z3-Equiv)")] = p_va_tz.astype(np.float32)
        dl_te_probs[make_key("Causal-Transformer (Z3-Equiv)")] = p_te_tz.astype(np.float32)
        torch.save(tf_z3.state_dict(), models_dir / "causal_transformer_z3.pt")

        # Merge S3-A and S3-B + Calibration + Multi-Family Ensemble
        s3a_df = pd.read_csv(res_dir / "s3a_tuned_ml.csv")
        s3a_va = np.load(preds_dir / "s3a_val_probs.npz")
        s3a_te = np.load(preds_dir / "s3a_test_probs.npz")
        with open(res_dir / "s3a_best_hyperparams.json", "r", encoding="utf-8") as f:
            best_hp = json.load(f)

        print("\n=== [S3-C] Post-hoc Temperature Calibration & Diverse Multi-Family Ensemble ===")
        p_va_lgb_z3 = s3a_va[make_key("LightGBM (Z3-Tuned)")]
        p_te_lgb_z3 = s3a_te[make_key("LightGBM (Z3-Tuned)")]
        p_va_xgb_z3 = s3a_va[make_key("XGBoost (Z3-Tuned)")]
        p_te_xgb_z3 = s3a_te[make_key("XGBoost (Z3-Tuned)")]

        t_gru = fit_temperature_scaling(p_va_gz, y_va)
        t_lgb = fit_temperature_scaling(p_va_lgb_z3, y_va)

        cand_names = [
            "LightGBM (Z3-Tuned)",
            "XGBoost (Z3-Tuned)",
            "Residual-MLP (Z3-Equiv)",
            "Causal-GRU (Z3-Equiv)",
            "Causal-LSTM (Z3-Equiv)",
            "Causal-Transformer (Z3-Equiv)",
        ]
        cand_va = [p_va_lgb_z3, p_va_xgb_z3, p_va_mlp_z3, p_va_gz, p_va_lz3, p_va_tz]
        cand_te = [p_te_lgb_z3, p_te_xgb_z3, p_te_mlp_z3, p_te_gz, p_te_lz3, p_te_tz]

        ens_weights = fit_simplex_ensemble(cand_va, y_va)
        print("  Val-Optimized Multi-Family Ensemble Weights:")
        for nm, w in zip(cand_names, ens_weights):
            print(f"    {nm:32s}: {w:.4f}")

        p_va_ens = sum(w * p for w, p in zip(ens_weights, cand_va))
        p_te_ens = sum(w * p for w, p in zip(ens_weights, cand_te))
        t_ens = fit_temperature_scaling(p_va_ens, y_va)
        p_va_ens_cal = apply_temperature_scaling(p_va_ens, t_ens)
        p_te_ens_cal = apply_temperature_scaling(p_te_ens, t_ens)

        dl_rows.append(eval_row("Multi-Family Ensemble (Z3)", "Ensemble", "Z3-Equiv", p_va_ens, p_te_ens, 0.1, 0.01))
        dl_rows.append(eval_row("Multi-Family Ensemble (Z3+TempCal)", "Ensemble", "Z3-Equiv", p_va_ens_cal, p_te_ens_cal, 0.1, 0.01))
        dl_va_probs[make_key("Multi-Family Ensemble (Z3)")] = p_va_ens.astype(np.float32)
        dl_te_probs[make_key("Multi-Family Ensemble (Z3)")] = p_te_ens.astype(np.float32)
        dl_va_probs[make_key("Multi-Family Ensemble (Z3+TempCal)")] = p_va_ens_cal.astype(np.float32)
        dl_te_probs[make_key("Multi-Family Ensemble (Z3+TempCal)")] = p_te_ens_cal.astype(np.float32)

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
                "ensemble_weights": {nm: float(w) for nm, w in zip(cand_names, ens_weights)},
            },
            res_dir / "s3_tuning_and_ensemble_meta.json",
        )
        save_json(dl_histories, res_dir / "s3_dl_histories.json")

        print("\n=== [S3] Combined Leaderboard Sorted by Test Log Loss ===")
        print(
            res_df[["model", "family", "frame", "val_acc", "val_log_loss", "test_acc", "test_log_loss", "test_brier", "test_ece"]]
            .round(4)
            .to_string(index=False)
        )
        print("\n[S3] Completed successfully!")


if __name__ == "__main__":
    main()
