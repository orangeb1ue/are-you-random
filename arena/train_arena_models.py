"""Train & package the flagship models from Are-You-Really-Random for the interactive RPS Arena.

Uses the exact causal feature pipeline (src/features.py), exact Z3-equivariant
representation, and exact S3-tuned hyperparameters (results/s3_tuning_and_ensemble_meta.json)
trained across both real human datasets:
  - hm_rps_public (183 humans x 300 rounds = 54,780 valid moves)
  - rps-dyads     (106 humans x 300 rounds = 31,772 valid moves, human-vs-human)

Saves all production arena artifacts into `models/arena/`:
  - lgbm_z3.joblib          (Tuned LightGBM Z3-Equiv)
  - xgb_z3.joblib           (Tuned XGBoost Z3-Equiv)
  - resmlp_z3.pt            (Residual Tabular MLP Z3-Equiv + scaler)
  - causal_gru_z3.pt        (Full-Trajectory Causal-GRU Z3-Equiv)
  - causal_gru_abs.pt       (Full-Trajectory Causal-GRU Absolute)
  - cohort_prior_z3.npz     (Stratified human cohort prior sample for fast N-round personal fine-tuning)
  - arena_meta.json         (Feature names, ensemble weights, temperatures, cohort benchmarks, Round-1 prior)
"""

from __future__ import annotations

import copy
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
import torch.nn.functional as F
import xgboost as xgb
import yaml
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import load_and_clean_dyads, load_and_clean_primary, save_json
from src.deep_models import (
    CausalRNNModel,
    TabularResMLP,
    build_trajectory_tensors,
    set_torch_seed,
)
from src.features import (
    build_causal_features,
    build_z3_equivariant_features,
    z3_probs_to_absolute_probs,
)
from src.metrics import evaluate_predictions, normalize_probs


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    p = normalize_probs(probs)
    logits = np.log(p)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        s = logits / t
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        q = e / e.sum(axis=1, keepdims=True)
        return float(log_loss(y, np.clip(q, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(nll, x0=[0.0], method="BFGS")
    return float(np.exp(res.x[0]))


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    p = normalize_probs(probs)
    logits = np.log(p) / temp
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_simplex_weights(probs_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    k = len(probs_list)

    def obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        blend = sum(w[i] * probs_list[i] for i in range(k))
        return float(log_loss(y, np.clip(blend, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))

    res = minimize(obj, x0=np.zeros(k), method="BFGS")
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


def train_resmlp_artifact(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
    seed: int = 42,
):
    set_torch_seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(X_tr_s),
        torch.from_numpy(y_tr.astype(np.int64)),
        torch.from_numpy(w_tr.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=512, shuffle=True)
    X_va_t = torch.from_numpy(X_va_s).to(device)
    y_va_t = torch.from_numpy(y_va.astype(np.int64)).to(device)

    model = TabularResMLP(X_tr_s.shape[1], hidden_dim=128, n_blocks=2, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    epochs = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by, bw in loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            opt.zero_grad()
            logits = model(bx)
            per_loss = F.cross_entropy(logits, by, reduction="none")
            loss = (per_loss * bw).sum() / bw.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(F.cross_entropy(model(X_va_t), y_va_t).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 6:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va_rel = F.softmax(model(X_va_t), dim=-1).cpu().numpy()

    return model.cpu(), scaler, p_va_rel


def train_gru_artifact(
    tr_data: dict,
    va_data: dict,
    in_dim: int,
    z3_mode: bool,
    device: torch.device,
    seed: int = 42,
):
    set_torch_seed(seed)
    model = CausalRNNModel(in_dim=in_dim, hidden_dim=96, num_layers=2, dropout=0.25, rnn_type="gru").to(device)

    X_tr = torch.from_numpy(tr_data["X"])
    y_tr = torch.from_numpy(tr_data["y_target"])
    X_va = torch.from_numpy(va_data["X"]).to(device)
    y_va = torch.from_numpy(va_data["y_target"]).to(device)

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=24, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    epochs = 65
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits.reshape(-1, 3), by.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va)
            va_loss = float(F.cross_entropy(va_logits.reshape(-1, 3), y_va.reshape(-1), ignore_index=-100).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 10:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = F.softmax(model(X_va), dim=-1).cpu().numpy()
    mask = va_data["eval_mask"]
    flat_p = va_probs[mask]
    if z3_mode:
        flat_p = z3_probs_to_absolute_probs(flat_p, va_data["ref_move"][mask])
    return model.cpu(), flat_p


def main() -> None:
    t_start = time.perf_counter()
    with open(ROOT / "configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    hp_sources = [
        ROOT / "results/s3_tuning_and_ensemble_meta.json",
        ROOT / "configs/fixed_hyperparams.json",
        ROOT / "results/reference/s3_tuning_and_ensemble_meta.json",
    ]
    hp_path = next((p for p in hp_sources if p.exists()), None)
    if hp_path is None:
        raise FileNotFoundError(
            "Hyperparameter config not found. Expected configs/fixed_hyperparams.json or results/s3_tuning_and_ensemble_meta.json."
        )
    print(f"[Arena Train] Loading audited model hyperparameters from {hp_path.relative_to(ROOT)}")
    with open(hp_path, "r", encoding="utf-8") as f:
        s3_meta = json.load(f)

    seed = cfg["project"]["random_seed"]
    window = cfg["features"]["default_window"]
    alpha = cfg["features"]["dirichlet_alpha"]
    out_dir = ROOT / "models" / "arena"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arena Train] Using PyTorch device: {device}")

    # 1. Load BOTH real human cohorts
    print("[1/6] Loading primary (183 human-vs-bot) and dyads (106 human-vs-human) datasets...")
    primary_trials, _, audit_p = load_and_clean_primary(
        ROOT / cfg["data"]["primary_raw_csv"],
        ROOT / cfg["data"]["primary_summary_csv"],
        ROOT / cfg["data"]["primary_slider_csv"],
        ROOT / cfg["data"]["primary_freeresp_csv"],
        game_rounds=cfg["data"]["game_rounds"],
    )
    dyad_trials, _, audit_d = load_and_clean_dyads(
        ROOT / cfg["data"]["dyads_raw_csv"],
        game_rounds=cfg["data"]["game_rounds"],
    )
    print(f"  Primary: {audit_p['clean_games']} players, {audit_p['valid_rps_trials']} valid moves")
    print(f"  Dyads  : {audit_d['clean_players']} players ({audit_d['clean_dyads']} dyads), {audit_d['valid_rps_trials']} valid moves")

    # Combine with domain tag; prefix player_ids to guarantee global uniqueness
    p_cols = [
        "game_id", "player_id", "round_index", "bot_strategy",
        "human_move", "opp_move", "outcome", "player_rt",
        "outcome_viewtime", "player_points", "is_valid_target",
    ]
    p_df = primary_trials[p_cols].copy()
    p_df["player_id"] = "P_" + p_df["player_id"].astype(str)
    p_df["domain"] = "primary"

    d_df = dyad_trials[p_cols].copy()
    d_df["player_id"] = "D_" + d_df["player_id"].astype(str)
    d_df["domain"] = "dyad"

    all_trials = pd.concat([p_df, d_df], ignore_index=True)
    all_trials = all_trials.sort_values(["player_id", "round_index"]).reset_index(drop=True)

    # Empirical Round-1 opening move prior from all 289 real humans
    r1_moves = all_trials.loc[(all_trials["round_index"] == 1) & all_trials["is_valid_target"], "human_move"].values.astype(int)
    r1_counts = np.bincount(r1_moves, minlength=3).astype(float)
    r1_prior = (r1_counts + 1.0) / (r1_counts.sum() + 3.0)
    print(f"  Empirical Round-1 Prior (R/P/S): {np.round(r1_prior, 4).tolist()}")

    # Player-grouped split: 82% train / 18% val (stratified by bot_strategy/domain; dyads grouped by game_id)
    rng = np.random.default_rng(seed)
    val_pids = set()
    # Hold out ~18% of primary players per bot_strategy
    for strat, grp in p_df[["player_id", "bot_strategy"]].drop_duplicates().groupby("bot_strategy"):
        pids = sorted(grp["player_id"].tolist())
        n_v = max(2, int(round(len(pids) * 0.18)))
        chosen = rng.choice(pids, size=n_v, replace=False)
        val_pids.update(chosen.tolist())
    # Hold out ~18% of dyad games (both players together to prevent dyad leakage!)
    dyad_games = sorted(d_df["game_id"].unique().tolist())
    n_vg = max(4, int(round(len(dyad_games) * 0.18)))
    val_gids = set(rng.choice(dyad_games, size=n_vg, replace=False).tolist())
    val_pids.update(d_df.loc[d_df["game_id"].isin(val_gids), "player_id"].unique().tolist())

    splits_df = all_trials[["player_id", "domain"]].drop_duplicates().reset_index(drop=True)
    splits_df["split"] = splits_df["player_id"].apply(lambda pid: "val" if pid in val_pids else "train")
    print(
        f"  Combined Split: Train={(splits_df['split']=='train').sum()} players, "
        f"Val={(splits_df['split']=='val').sum()} players"
    )

    # 2. Build strict causal features + Z3-equivariant features
    print("[2/6] Building strict causal & Z3-equivariant features for all 289 players...")
    abs_df, _ = build_causal_features(all_trials, window=window, alpha=alpha)
    z3_df, z3_feat_cols = build_z3_equivariant_features(abs_df, window=window)
    z3_df = z3_df.merge(splits_df, on="player_id", how="left")

    # Domain sample weights: give human-vs-human dyads 1.6x weight so models excel in live human-vs-AI play
    z3_df["sample_weight"] = np.where(z3_df["domain"] == "dyad", 1.6, 1.0).astype(np.float32)

    eval_mask = (z3_df["round_index"] >= 2) & z3_df["is_valid_target"]
    tr_mask = eval_mask & (z3_df["split"] == "train") & (z3_df["target_z3"] >= 0)
    va_mask = eval_mask & (z3_df["split"] == "val")
    va_z3_fit_mask = va_mask & (z3_df["target_z3"] >= 0)

    X_tr = z3_df.loc[tr_mask, z3_feat_cols].values.astype(np.float32)
    y_tr = z3_df.loc[tr_mask, "target_z3"].values.astype(int)
    w_tr = z3_df.loc[tr_mask, "sample_weight"].values.astype(np.float32)

    X_va_fit = z3_df.loc[va_z3_fit_mask, z3_feat_cols].values.astype(np.float32)
    y_va_fit = z3_df.loc[va_z3_fit_mask, "target_z3"].values.astype(int)

    X_va = z3_df.loc[va_mask, z3_feat_cols].values.astype(np.float32)
    y_va_abs = z3_df.loc[va_mask, "human_move"].values.astype(int)
    ref_va = z3_df.loc[va_mask, "ref_move"].values.astype(int)
    p_va_ids = z3_df.loc[va_mask, "player_id"].values
    va_is_dyad = (z3_df.loc[va_mask, "domain"] == "dyad").values

    def log_eval(label: str, probs: np.ndarray) -> dict:
        ev_all = evaluate_predictions(y_va_abs, probs, p_va_ids, n_bootstrap=200, seed=seed)
        ev_d = evaluate_predictions(y_va_abs[va_is_dyad], probs[va_is_dyad], p_va_ids[va_is_dyad], n_bootstrap=200, seed=seed)
        ev_p = evaluate_predictions(y_va_abs[~va_is_dyad], probs[~va_is_dyad], p_va_ids[~va_is_dyad], n_bootstrap=200, seed=seed)
        print(
            f"  {label:28s} | All Acc={ev_all['accuracy']:.4f} LL={ev_all['log_loss']:.4f} | "
            f"Primary={ev_p['accuracy']:.4f} | H-vs-H Dyads={ev_d['accuracy']:.4f}"
        )
        return {
            "val_all_acc": float(ev_all["accuracy"]),
            "val_all_ll": float(ev_all["log_loss"]),
            "val_primary_acc": float(ev_p["accuracy"]),
            "val_dyads_acc": float(ev_d["accuracy"]),
        }

    metrics_summary = {}

    # 3. Train LightGBM (Z3-Tuned)
    print("[3/6] Training LightGBM (Z3-Tuned) & XGBoost (Z3-Tuned)...")
    lgb_params = dict(s3_meta["best_hyperparams"]["LightGBM_Z3"])
    lgb_params["n_jobs"] = 4
    lgb_mdl = lgb.LGBMClassifier(**lgb_params)
    lgb_mdl.fit(
        X_tr, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va_fit, y_va_fit)],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    p_va_lgb = z3_probs_to_absolute_probs(lgb_mdl.predict_proba(X_va), ref_va)
    metrics_summary["lgbm_z3"] = log_eval("LightGBM (Z3-Tuned)", p_va_lgb)
    joblib.dump(lgb_mdl, out_dir / "lgbm_z3.joblib")

    # 4. Train XGBoost (Z3-Tuned)
    xgb_params = dict(s3_meta["best_hyperparams"]["XGBoost_Z3"])
    xgb_params["n_jobs"] = 4
    xgb_params["early_stopping_rounds"] = 45
    xgb_mdl = xgb.XGBClassifier(**xgb_params)
    xgb_mdl.fit(
        X_tr, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va_fit, y_va_fit)],
        verbose=False,
    )
    p_va_xgb = z3_probs_to_absolute_probs(xgb_mdl.predict_proba(X_va), ref_va)
    metrics_summary["xgb_z3"] = log_eval("XGBoost (Z3-Tuned)", p_va_xgb)
    joblib.dump(xgb_mdl, out_dir / "xgb_z3.joblib")

    # 5. Train Residual-MLP (Z3-Equiv)
    print("[4/6] Training PyTorch Residual-MLP (Z3-Equiv)...")
    resmlp, mlp_scaler, _ = train_resmlp_artifact(X_tr, y_tr, w_tr, X_va_fit, y_va_fit, device=device, seed=seed + 3)
    with torch.no_grad():
        p_va_mlp_rel = F.softmax(resmlp(torch.from_numpy(mlp_scaler.transform(X_va).astype(np.float32))), dim=-1).numpy()
    p_va_mlp = z3_probs_to_absolute_probs(p_va_mlp_rel, ref_va)
    metrics_summary["resmlp_z3"] = log_eval("Residual-MLP (Z3-Equiv)", p_va_mlp)
    torch.save(
        {
            "state_dict": resmlp.state_dict(),
            "in_dim": int(X_tr.shape[1]),
            "hidden_dim": 128,
            "n_blocks": 2,
            "dropout": 0.35,
            "scaler_mean": mlp_scaler.mean_.astype(np.float32),
            "scaler_scale": mlp_scaler.scale_.astype(np.float32),
        },
        out_dir / "resmlp_z3.pt",
    )

    # 6. Train Full-Trajectory Causal-GRU (Z3-Equiv & Absolute)
    print("[5/6] Training PyTorch Causal-GRU (Z3-Equiv & Absolute) on full 300-round trajectories...")
    tr_seq_z3 = build_trajectory_tensors(all_trials, splits_df, "train", z3_mode=True, min_eval_round=2)
    va_seq_z3 = build_trajectory_tensors(all_trials, splits_df, "val", z3_mode=True, min_eval_round=2)
    tr_seq_abs = build_trajectory_tensors(all_trials, splits_df, "train", z3_mode=False, min_eval_round=2)
    va_seq_abs = build_trajectory_tensors(all_trials, splits_df, "val", z3_mode=False, min_eval_round=2)

    assert (va_seq_z3["y_abs"][va_seq_z3["eval_mask"]] == y_va_abs).all(), "Val sequence alignment mismatch!"

    gru_z3, p_va_gru_z3 = train_gru_artifact(tr_seq_z3, va_seq_z3, in_dim=23, z3_mode=True, device=device, seed=seed + 1)
    metrics_summary["causal_gru_z3"] = log_eval("Causal-GRU (Z3-Equiv)", p_va_gru_z3)
    torch.save(
        {"state_dict": gru_z3.state_dict(), "in_dim": 23, "hidden_dim": 96, "num_layers": 2, "dropout": 0.25, "rnn_type": "gru"},
        out_dir / "causal_gru_z3.pt",
    )

    gru_abs, p_va_gru_abs = train_gru_artifact(tr_seq_abs, va_seq_abs, in_dim=27, z3_mode=False, device=device, seed=seed + 2)
    metrics_summary["causal_gru_abs"] = log_eval("Causal-GRU (Absolute)", p_va_gru_abs)
    torch.save(
        {"state_dict": gru_abs.state_dict(), "in_dim": 27, "hidden_dim": 96, "num_layers": 2, "dropout": 0.25, "rnn_type": "gru"},
        out_dir / "causal_gru_abs.pt",
    )

    # 7. Fit Val-Optimized Calibrated Multi-Family Ensemble
    print("[6/6] Fitting Multi-Family Ensemble weights, temperature calibration & cohort prior bank...")
    ens_names = ["lgbm_z3", "xgb_z3", "resmlp_z3", "causal_gru_z3", "causal_gru_abs"]
    ens_val_probs = [p_va_lgb, p_va_xgb, p_va_mlp, p_va_gru_z3, p_va_gru_abs]
    ens_w = fit_simplex_weights(ens_val_probs, y_va_abs)
    p_va_ens = sum(w * p for w, p in zip(ens_w, ens_val_probs))
    ens_temp = fit_temperature(p_va_ens, y_va_abs)
    p_va_ens_cal = apply_temperature(p_va_ens, ens_temp)
    metrics_summary["ensemble_z3_cal"] = log_eval("Multi-Family Ensemble (Cal)", p_va_ens_cal)
    print("  Ensemble Weights:", {k: round(float(v), 4) for k, v in zip(ens_names, ens_w)}, f"Temp={ens_temp:.4f}")

    # Save a compact stratified prior bank (3,600 trials: 2,200 dyads + 1,400 primary) for instant N-round Personal Fine-Tuning
    tr_df_valid = z3_df.loc[tr_mask].reset_index(drop=True)
    idx_d = tr_df_valid.index[tr_df_valid["domain"] == "dyad"].values
    idx_p = tr_df_valid.index[tr_df_valid["domain"] == "primary"].values
    pick_d = rng.choice(idx_d, size=min(2200, len(idx_d)), replace=False)
    pick_p = rng.choice(idx_p, size=min(1400, len(idx_p)), replace=False)
    pick = np.concatenate([pick_d, pick_p])
    np.savez_compressed(
        out_dir / "cohort_prior_z3.npz",
        X=tr_df_valid.loc[pick, z3_feat_cols].values.astype(np.float32),
        y=tr_df_valid.loc[pick, "target_z3"].values.astype(np.int64),
    )

    # Optional display-only reference stats (read from results/ or results/reference/, never crash if absent)
    cluster_path = next(
        (p for p in [ROOT / "results/s5_cluster_summary.csv", ROOT / "results/reference/s5_cluster_summary.csv"] if p.exists()),
        None,
    )
    s3_bench_path = next(
        (p for p in [ROOT / "results/s3_tuned_ml_and_dl.csv", ROOT / "results/reference/s3_tuned_ml_and_dl.csv"] if p.exists()),
        None,
    )
    clusters_records = pd.read_csv(cluster_path).to_dict(orient="records") if cluster_path else []
    s3_lb_records = (
        pd.read_csv(s3_bench_path)[["model", "family", "frame", "test_acc", "test_log_loss", "test_ece"]].to_dict(orient="records")
        if s3_bench_path
        else []
    )

    meta = {
        "z3_feature_names": z3_feat_cols,
        "window": window,
        "alpha": alpha,
        "round1_prior": [float(x) for x in r1_prior],
        "ensemble_order": ens_names,
        "ensemble_weights": {k: float(v) for k, v in zip(ens_names, ens_w)},
        "ensemble_temperature": float(ens_temp),
        "val_metrics": metrics_summary,
        "paper_benchmarks": {
            "fixed_share_test_acc": 0.7370,
            "ensemble_test_acc": 0.7345,
            "lgbm_z3_test_acc": 0.7323,
            "xgb_z3_test_acc": 0.7315,
            "resmlp_z3_test_acc": 0.7260,
            "gru_abs_test_acc": 0.7207,
            "online_vmm_test_acc": 0.7024,
            "dyads_hvh_acc": 0.4934,
            "uniform_acc": 1.0 / 3.0,
            "uniform_entropy_bits": float(np.log2(3.0)),
            "human_primary_h_marg": 1.525,
            "human_primary_h_cond": 0.913,
            "human_dyad_h_cond": 1.397,
        },
        "clusters": clusters_records,
        "s3_leaderboard": s3_lb_records,
        "training_cohort": {
            "n_primary_players": int(audit_p["clean_games"]),
            "n_dyad_players": int(audit_d["clean_players"]),
            "total_players": int(audit_p["clean_games"] + audit_d["clean_players"]),
            "total_valid_moves": int(audit_p["valid_rps_trials"] + audit_d["valid_rps_trials"]),
        },
    }
    save_json(meta, out_dir / "arena_meta.json")
    print(f"\n[Arena Train] All flagship models saved to {out_dir} in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
