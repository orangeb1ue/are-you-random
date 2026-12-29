"""Interactive Single-Model Inspector, Trainer & Hyperparameter Tuner.

Lets readers inspect any of the 35 benchmark models, locate its exact source code and
tuning routine, and train/tune a single model without running the full multi-stage pipeline.

Examples:
  # List all 35 registered models (or filter by family)
  python scripts/train_model.py --list
  python scripts/train_model.py --list --family Tuned-ML

  # Show exact source code pointers, hyperparameters & published metrics for one model
  python scripts/train_model.py --info lgbm_z3_tuned

  # Run a single model on processed real data (fixed audited hyperparams or fresh Optuna search)
  python scripts/train_model.py --model lgbm_z3_tuned --mode fixed
  python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 10

  # Try any individual model in ~3 seconds with zero external data (--synthetic)
  python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 3 --synthetic
  python scripts/train_model.py --model causal_gru_z3 --synthetic --epochs 5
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import (
    GlobalPriorBaseline,
    OnlineIndividualVMM,
    PlayerOnlineFreqBaseline,
    PopulationMarkovChain,
    UniformBaseline,
    VariableOrderMarkovModel,
    WSLSRuleBaseline,
)
from src.data_loader import compute_rps_outcome
from src.dataset_io import (
    PrimaryBenchmarkData,
    evaluate_and_format_row,
    load_config,
    load_primary_benchmark_data,
)
from src.features import (
    build_causal_features,
    build_z3_equivariant_features,
    z3_probs_to_absolute_probs,
)
from src.model_registry import (
    MODEL_REGISTRY,
    TUNED_TABULAR_SPECS,
    format_model_table_plain,
    get_model_spec,
    list_models,
    resolve_neural_model_specs,
)
from src.splits import create_primary_splits
from src.traditional_ml import fit_and_predict_tabular, make_default_traditional_models
from src.tuning import (
    LR_C_GRID,
    load_fixed_hyperparams,
    tune_lightgbm_optuna,
    tune_logistic_regression,
    tune_random_forest,
    tune_xgboost_optuna,
)


def _build_synthetic_benchmark_data(
    n_players: int = 24,
    n_rounds: int = 60,
    seed: int = 42,
    min_round: int = 2,
    dirichlet_alpha: float = 1.0,
) -> PrimaryBenchmarkData:
    """Create a self-contained synthetic player-grouped dataset for quick single-model trials."""
    rng = np.random.default_rng(seed)
    strategies = ["prev_move_positive", "opponent_prev_move_nil", "win_nil_lose_positive"]
    rows, players = [], []
    for i in range(n_players):
        pid, gid = f"syn_p{i:02d}", f"syn_g{i:02d}"
        strat = strategies[i % len(strategies)]
        players.append({"player_id": pid, "game_id": gid, "bot_strategy": strat})
        last_h = int(rng.integers(0, 3))
        for r in range(1, n_rounds + 1):
            if r == 1:
                hm, om = last_h, int(rng.integers(0, 3))
            else:
                hm = (last_h + 1) % 3 if rng.random() < 0.72 else int(rng.integers(0, 3))
                om = last_h if rng.random() < 0.85 else int(rng.integers(0, 3))
            oc = compute_rps_outcome(hm, om)
            rows.append(
                {
                    "game_id": gid,
                    "player_id": pid,
                    "round_index": r,
                    "bot_strategy": strat,
                    "human_move": hm,
                    "opp_move": om,
                    "outcome": oc,
                    "player_rt": float(rng.uniform(400, 1100)),
                    "outcome_viewtime": 900.0,
                    "player_points": float(3.0 if oc == 2 else (-1.0 if oc == 0 else 0.0)),
                    "is_valid_target": True,
                }
            )
            last_h = hm

    trials = pd.DataFrame(rows)
    players_df = pd.DataFrame(players)
    splits = create_primary_splits(players_df, n_cv_folds=3, random_seed=seed)

    abs_df, feat_groups = build_causal_features(trials, window=5, alpha=dirichlet_alpha)
    z3_df, z3_feat_cols = build_z3_equivariant_features(abs_df, window=5)
    abs_feat_cols = [c for cols in feat_groups.values() for c in cols]

    abs_df = abs_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")
    z3_df = z3_df.merge(splits[["player_id", "split", "cv_fold"]], on="player_id", how="left")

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
        s1_meta={"feature_groups": feat_groups, "z3_feature_names": z3_feat_cols},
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


def _lookup_reference_metrics(display_name: str) -> dict[str, Any] | None:
    ref_dir = ROOT / "results" / "reference"
    for csv_name in ("s2_baseline_and_default_ml.csv", "s3_tuned_ml_and_dl.csv"):
        path = ref_dir / csv_name
        if path.exists():
            df = pd.read_csv(path)
            hit = df[df["model"] == display_name]
            if not hit.empty:
                row = hit.iloc[0]
                return {
                    "test_acc": round(float(row["test_acc"]), 4),
                    "test_log_loss": round(float(row["test_log_loss"]), 4),
                    "test_brier": round(float(row["test_brier"]), 4),
                    "test_ece": round(float(row["test_ece"]), 4),
                }
    if display_name == "Fixed-Share Adaptive Meta (Ours)":
        path = ref_dir / "s5_innovations_summary.json"
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))["fixed_share_test_metrics"]
            return {
                "test_acc": round(float(m["accuracy"]), 4),
                "test_log_loss": round(float(m["log_loss"]), 4),
                "test_brier": round(float(m["brier_score"]), 4),
                "test_ece": round(float(m["ece"]), 4),
            }
    return None


def print_model_info(identifier: str) -> int:
    spec = get_model_spec(identifier)
    cfg = load_config(ROOT)
    fixed_hp = load_fixed_hyperparams(ROOT / "configs" / "fixed_hyperparams.json")
    neural_map = {s.model_id: s for s in resolve_neural_model_specs(cfg)}
    ref_metrics = _lookup_reference_metrics(spec.display_name)

    info: dict[str, Any] = {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "family": spec.family,
        "frame": spec.frame,
        "pipeline_step": f"experiments/{spec.pipeline_step}.py",
        "definition_source": spec.definition_source,
        "tuning_source": spec.tuning_source,
        "description": spec.description,
    }
    if spec.hyperparam_key and spec.hyperparam_key in fixed_hp:
        info["audited_hyperparams"] = fixed_hp[spec.hyperparam_key]
    elif spec.model_id in neural_map:
        ns = neural_map[spec.model_id]
        info["architecture_config"] = {**ns.arch_kwargs, "lr": ns.lr, "weight_decay": ns.weight_decay}
    if ref_metrics:
        info["reference_test_metrics_37_players"] = ref_metrics
    info["run_example"] = f"python scripts/train_model.py --model {spec.model_id}"
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def run_single_model(
    identifier: str,
    mode: str = "fixed",
    trials_override: int | None = None,
    epochs_override: int | None = None,
    synthetic: bool = False,
    cfg_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a single registered model cleanly from the command line."""
    spec = get_model_spec(identifier)
    cfg = cfg_override if cfg_override is not None else load_config(ROOT)
    seed = int(cfg["project"]["random_seed"])
    n_jobs = int(cfg["training"]["n_jobs"])
    min_round = int(cfg["splits"]["primary_eval_min_round"])
    dirichlet_alpha = float(cfg["features"].get("dirichlet_alpha", 1.0))

    if spec.model_id in ("ensemble_z3", "ensemble_z3_tempcal", "fixed_share_meta"):
        raise SystemExit(
            f"'{spec.model_id}' aggregates predictions from multiple base models.\n"
            f"Run its stage directly:\n"
            f"  - Ensemble:    python experiments/step3_tune_and_train.py --part all --tuning-mode {mode}\n"
            f"  - Fixed-Share: python experiments/step5_online_meta_and_xai.py"
        )

    need_trials = spec.family == "Deep-Sequence"
    if synthetic:
        print(f"[train_model] Running '{spec.model_id}' on SYNTHETIC 24-player cohort (zero external data)...")
        data = _build_synthetic_benchmark_data(seed=seed, min_round=min_round, dirichlet_alpha=dirichlet_alpha)
    else:
        proc_check = ROOT / cfg["data"]["processed_dir"] / "primary_features_w10.parquet"
        if not proc_check.exists():
            raise SystemExit(
                f"Processed data not found at {proc_check}.\n"
                "Run `python scripts/download_data.py && python experiments/step1_prepare_data.py` first,\n"
                "or pass `--synthetic` to test this model immediately on synthetic data."
            )
        print(f"[train_model] Running '{spec.model_id}' on real primary cohort (109 Train / 37 Val / 37 Test)...")
        data = load_primary_benchmark_data(ROOT, cfg, load_trials=need_trials)

    n_boot = 100 if synthetic else 1000
    n_boot_te = 200 if synthetic else 2000

    # 1. Baselines & Markov family (9 models)
    baseline_factories = {
        "uniform": lambda: UniformBaseline(),
        "global_prior": lambda: GlobalPriorBaseline(alpha=dirichlet_alpha),
        "player_online_freq": lambda: PlayerOnlineFreqBaseline(alpha=dirichlet_alpha),
        "wsls_rule": lambda: WSLSRuleBaseline(alpha=dirichlet_alpha),
        "markov1_own": lambda: PopulationMarkovChain(order=1, include_opp=False, alpha=dirichlet_alpha),
        "markov1_joint": lambda: PopulationMarkovChain(order=1, include_opp=True, alpha=dirichlet_alpha),
        "markov2_joint": lambda: PopulationMarkovChain(order=2, include_opp=True, alpha=2.0),
        "vmm_z3": lambda: VariableOrderMarkovModel(alpha=2.0),
        "online_vmm": lambda: OnlineIndividualVMM(alpha=1.5),
    }
    if spec.model_id in baseline_factories:
        mdl = baseline_factories[spec.model_id]()
        t0 = time.perf_counter()
        mdl.fit(data.abs_df.loc[data.tr_mask])
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        if isinstance(mdl, OnlineIndividualVMM):
            va_full = data.abs_df.loc[data.abs_df["split"] == "val"].copy().reset_index(drop=True)
            te_full = data.abs_df.loc[data.abs_df["split"] == "test"].copy().reset_index(drop=True)
            p_va = mdl.predict_proba(va_full)[((va_full["round_index"] >= min_round) & va_full["is_valid_target"]).values]
            p_te = mdl.predict_proba(te_full)[((te_full["round_index"] >= min_round) & te_full["is_valid_target"]).values]
        else:
            p_va = mdl.predict_proba(data.abs_df.loc[data.va_mask])
            p_te = mdl.predict_proba(data.abs_df.loc[data.te_mask])
        inf_s = time.perf_counter() - t1
        return evaluate_and_format_row(
            spec.display_name, spec.family, spec.frame,
            data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
            fit_s, inf_s, seed=seed, n_bootstrap_val=n_boot, n_bootstrap_test=n_boot_te,
        )

    # 2. Untuned Traditional ML (10 models: 6 Abs + 4 Z3)
    default_ml_map = {
        "logreg_abs_default": ("LogisticRegression (Default)", False),
        "linear_svm_abs_default": ("LinearSVM-Calibrated (Default)", False),
        "rbf_svm_abs_default": ("RBF-Kernel-SVM (Nystroem)", False),
        "rf_abs_default": ("RandomForest (Default)", False),
        "lgbm_abs_default": ("LightGBM (Default)", False),
        "xgb_abs_default": ("XGBoost (Default)", False),
        "logreg_z3_default": ("LogisticRegression (Default)", True),
        "rf_z3_default": ("RandomForest (Default)", True),
        "lgbm_z3_default": ("LightGBM (Default)", True),
        "xgb_z3_default": ("XGBoost (Default)", True),
    }
    if spec.model_id in default_ml_map:
        base_key, is_z3 = default_ml_map[spec.model_id]
        mdl = make_default_traditional_models(seed=seed, n_jobs=n_jobs)[base_key]()
        X_tr, y_tr = (data.X_tr_z3, data.y_tr_z3) if is_z3 else (data.X_tr, data.y_tr)
        X_va, X_te = (data.X_va_z3, data.X_te_z3) if is_z3 else (data.X_va, data.X_te)
        p_va, fit_s, _ = fit_and_predict_tabular(mdl, X_tr, y_tr, X_va)
        t1 = time.perf_counter()
        p_te = mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1
        if is_z3:
            p_va = z3_probs_to_absolute_probs(p_va, data.ref_va)
            p_te = z3_probs_to_absolute_probs(p_te, data.ref_te)
        return evaluate_and_format_row(
            spec.display_name, spec.family, spec.frame,
            data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
            fit_s, inf_s, seed=seed, n_bootstrap_val=n_boot, n_bootstrap_test=n_boot_te,
        )

    # 3. Tuned Traditional ML (6 models)
    tuned_map = {s.model_id: s for s in TUNED_TABULAR_SPECS}
    if spec.model_id in tuned_map:
        ts = tuned_map[spec.model_id]
        fixed_hp = load_fixed_hyperparams(ROOT / "configs" / "fixed_hyperparams.json")
        tune_cfg = cfg.get("tuning", {})
        es_search = int(cfg["training"].get("early_stopping_rounds_search", 35))
        es_final = int(cfg["training"].get("early_stopping_rounds_final", 40))
        n_trials = trials_override or int(cfg["training"].get(ts.trial_config_key or "", ts.default_trials))
        X_tr, y_tr = (data.X_tr_z3, data.y_tr_z3) if ts.is_z3 else (data.X_tr, data.y_tr)
        X_va_fit, y_va_fit = (data.X_va_z3_fit, data.y_va_z3_fit) if ts.is_z3 else (data.X_va, data.y_va)
        X_va, X_te = (data.X_va_z3, data.X_te_z3) if ts.is_z3 else (data.X_va, data.X_te)
        ref_va = data.ref_va if ts.is_z3 else None

        if mode == "fixed":
            params = {**fixed_hp[ts.hyperparam_key]}
            if ts.estimator_type in ("lgbm", "xgb"):
                params["n_jobs"] = n_jobs
            print(f"  Using audited fixed hyperparameters from configs/fixed_hyperparams.json[{ts.hyperparam_key}]")
        else:
            print(f"  Running fresh hyperparameter search ({ts.estimator_type}, trials={n_trials}) via src/tuning.py...")
            if ts.estimator_type == "lr":
                dev_m = data.eval_mask & data.abs_df["split"].isin(["train", "val"]) & (data.z3_df["target_z3"] >= 0)
                params, _ = tune_logistic_regression(
                    data.z3_df.loc[dev_m, data.z3_feat_cols].values.astype(np.float32),
                    data.z3_df.loc[dev_m, "target_z3"].values.astype(int),
                    data.z3_df.loc[dev_m, "cv_fold"].values.astype(int),
                    is_z3=True,
                    ref_dev=data.z3_df.loc[dev_m, "ref_move"].values.astype(int),
                    y_abs_dev=data.z3_df.loc[dev_m, "human_move"].values.astype(int),
                    seed=seed,
                    c_grid=tune_cfg.get("lr_c_grid", LR_C_GRID),
                )
            elif ts.estimator_type == "rf":
                dev_m = data.eval_mask & data.abs_df["split"].isin(["train", "val"]) & (data.z3_df["target_z3"] >= 0)
                params, _ = tune_random_forest(
                    data.z3_df.loc[dev_m, data.z3_feat_cols].values.astype(np.float32),
                    data.z3_df.loc[dev_m, "target_z3"].values.astype(int),
                    data.z3_df.loc[dev_m, "cv_fold"].values.astype(int),
                    is_z3=True,
                    ref_dev=data.z3_df.loc[dev_m, "ref_move"].values.astype(int),
                    y_abs_dev=data.z3_df.loc[dev_m, "human_move"].values.astype(int),
                    seed=seed,
                    n_jobs=n_jobs,
                    rf_grid=tune_cfg.get("rf_grid"),
                )
            elif ts.estimator_type == "lgbm":
                params, _ = tune_lightgbm_optuna(
                    X_tr, y_tr, eval_protocol="val",
                    X_va_fit=X_va_fit, y_va_fit=y_va_fit, X_va_eval=X_va, y_va_abs=data.y_va,
                    ref_va=ref_va, is_z3=ts.is_z3, n_trials=n_trials, seed=seed + ts.seed_offset, n_jobs=n_jobs,
                    search_space=tune_cfg.get("lgbm_search_space"), early_stopping_rounds=es_search,
                )
            else:
                params, _ = tune_xgboost_optuna(
                    X_tr, y_tr, eval_protocol="val",
                    X_va_fit=X_va_fit, y_va_fit=y_va_fit, X_va_eval=X_va, y_va_abs=data.y_va,
                    ref_va=ref_va, is_z3=ts.is_z3, n_trials=n_trials, seed=seed + ts.seed_offset, n_jobs=n_jobs,
                    search_space=tune_cfg.get("xgb_search_space"), early_stopping_rounds=es_search,
                )
            print(f"  Best search params: {params}")

        if ts.estimator_type == "lr":
            mdl = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, C=float(params["C"]), random_state=seed))])
        elif ts.estimator_type == "rf":
            rf_clean = {k: v for k, v in params.items() if k != "cv_log_loss"}
            mdl = RandomForestClassifier(**rf_clean, n_jobs=n_jobs, random_state=seed)
        elif ts.estimator_type == "lgbm":
            mdl = lgb.LGBMClassifier(**params)
        else:
            mdl = xgb.XGBClassifier(**params)

        es_use = es_final if ts.early_stopping_rounds else None
        p_va, fit_s, _ = fit_and_predict_tabular(
            mdl, X_tr, y_tr, X_va,
            X_val=X_va_fit if es_use else None,
            y_val=y_va_fit if es_use else None,
            early_stopping_rounds=es_use,
        )
        t1 = time.perf_counter()
        p_te = mdl.predict_proba(X_te)
        inf_s = time.perf_counter() - t1
        if ts.is_z3:
            p_va = z3_probs_to_absolute_probs(p_va, data.ref_va)
            p_te = z3_probs_to_absolute_probs(p_te, data.ref_te)
        return evaluate_and_format_row(
            spec.display_name, spec.family, spec.frame,
            data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
            fit_s, inf_s, seed=seed, n_bootstrap_val=n_boot, n_bootstrap_test=n_boot_te,
        )

    # 4. PyTorch Deep Tabular & Sequence Models (7 models)
    neural_map = {s.model_id: s for s in resolve_neural_model_specs(cfg)}
    if spec.model_id in neural_map:
        from src.deep_models import (
            CausalRNNModel,
            CausalTransformerModel,
            build_trajectory_tensors,
            set_torch_seed,
            train_sequence_model,
            train_tabular_mlp,
        )

        ns = neural_map[spec.model_id]
        model_seed = seed + ns.seed_offset
        if ns.arch_type == "resmlp":
            epochs = epochs_override or (6 if synthetic else int(cfg["training"].get("mlp_epochs", 35)))
            patience = min(epochs, int(cfg["training"].get("mlp_patience", 6)))
            mlp_batch_size = int(cfg["training"].get("mlp_batch_size", 256))
            if ns.is_z3:
                p_va, p_te, _, fit_s, inf_s = train_tabular_mlp(
                    data.X_tr_z3, data.y_tr_z3, data.X_va_z3_fit, data.y_va_z3_fit, data.X_te_z3,
                    **ns.arch_kwargs, lr=ns.lr, weight_decay=ns.weight_decay,
                    batch_size=mlp_batch_size, epochs=epochs, patience=patience, seed=model_seed,
                    is_z3=True, ref_va=data.z3_df.loc[data.va_z3_mask, "ref_move"].values.astype(int), ref_te=data.ref_te,
                )
                if len(p_va) != len(data.y_va):
                    p_va_full = np.full((len(data.y_va), 3), 1.0 / 3.0)
                    p_va_full[data.z3_df.loc[data.va_mask, "target_z3"].values >= 0] = p_va
                    p_va = p_va_full
            else:
                p_va, p_te, _, fit_s, inf_s = train_tabular_mlp(
                    data.X_tr, data.y_tr, data.X_va, data.y_va, data.X_te,
                    **ns.arch_kwargs, lr=ns.lr, weight_decay=ns.weight_decay,
                    batch_size=mlp_batch_size, epochs=epochs, patience=patience, seed=model_seed,
                )
        else:
            epochs = epochs_override or (6 if synthetic else int(cfg["training"].get("seq_epochs", 70)))
            patience = min(epochs, int(cfg["training"].get("seq_patience", 12)))
            batch_size = int(cfg["training"].get("seq_batch_size", 16))
            seq_len = int(data.trials["round_index"].max())
            tr_seq = build_trajectory_tensors(data.trials, data.splits, "train", seq_len=seq_len, z3_mode=ns.is_z3, min_eval_round=min_round)
            va_seq = build_trajectory_tensors(data.trials, data.splits, "val", seq_len=seq_len, z3_mode=ns.is_z3, min_eval_round=min_round)
            te_seq = build_trajectory_tensors(data.trials, data.splits, "test", seq_len=seq_len, z3_mode=ns.is_z3, min_eval_round=min_round)
            set_torch_seed(model_seed)
            model = CausalTransformerModel(**ns.arch_kwargs) if ns.arch_type == "transformer" else CausalRNNModel(**ns.arch_kwargs)
            p_va, p_te, _, fit_s, inf_s, _ = train_sequence_model(
                model, tr_seq, va_seq, te_seq,
                z3_mode=ns.is_z3, lr=ns.lr, weight_decay=ns.weight_decay,
                batch_size=batch_size, epochs=epochs, patience=patience, seed=model_seed,
            )
        return evaluate_and_format_row(
            spec.display_name, spec.family, spec.frame,
            data.y_va, p_va, data.p_va_ids, data.y_te, p_te, data.p_te_ids,
            fit_s, inf_s, seed=seed, n_bootstrap_val=n_boot, n_bootstrap_test=n_boot_te,
        )

    raise KeyError(f"Unhandled model_id: {spec.model_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect, train, or tune any single model in the 35-model benchmark.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List all 35 registered benchmark models.")
    group.add_argument("--info", metavar="MODEL_ID", help="Print source code pointers, hyperparams & metrics for a model.")
    group.add_argument("--model", metavar="MODEL_ID", help="Train and evaluate a single model standalone.")
    parser.add_argument("--family", default=None, help="Filter --list by family (e.g. Tuned-ML, Deep-Sequence).")
    parser.add_argument("--frame", default=None, help="Filter --list by frame (e.g. Z3-Equiv, Absolute).")
    parser.add_argument("--mode", choices=["fixed", "search"], default="fixed", help="For tuned ML: fixed audited params or fresh search.")
    parser.add_argument("--trials", type=int, default=None, help="Override Optuna trial count in --mode search.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count for PyTorch deep models.")
    parser.add_argument("--synthetic", action="store_true", help="Run on a fast 24-player synthetic dataset (zero external data).")
    args = parser.parse_args()

    if args.list:
        models = list_models(family=args.family, frame=args.frame)
        print(f"Registered Benchmark Models ({len(models)} / {len(MODEL_REGISTRY)} total):\n")
        print(format_model_table_plain(models))
        return 0

    if args.info:
        return print_model_info(args.info)

    row = run_single_model(
        args.model,
        mode=args.mode,
        trials_override=args.trials,
        epochs_override=args.epochs,
        synthetic=args.synthetic,
    )
    print("\nSummary:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
