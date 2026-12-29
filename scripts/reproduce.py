"""Unified cross-platform reproduction orchestrator for Are-You-Really-Random.

Explicitly distinguishes four transparent reproduction tiers:
  - smoke    : Zero external data or pretrained weights. Runs synthetic end-to-end
               causality, Z3 symmetry, group split, fitting, prediction & neural checks (~5-15s).
  - baseline : Verifies pinned upstream datasets, runs S1 (clean/split/features) and
               S2 (19 baselines + default ML models).
  - main     : Runs S1 -> S2 -> S3 (--tuning-mode fixed: retrains all tuned ML & PyTorch
               deep sequence models from scratch with audited configs/fixed_hyperparams.json,
               re-fits Val ensemble weights & temperature calibration, evaluates on Test).
  - full     : End-to-end reproduction from scratch including fresh hyperparameter search
               (S3 --tuning-mode search), ablations/controls/stats/dyads (S4), innovations
               & XAI (S5), figures (S6), deepening LOSO/moderation/controls/DiD (S9),
               S9 figures, and scientific verification. Supports --resume across stages.

The run manifest records environment, commands and timing. The stage cache records
input and output hashes for verified reuse. Never reads private folders or fakes success
using reference files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _pkg_version(mod_name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(mod_name)
    except Exception:
        return None


def collect_env_info() -> dict:
    pkgs = ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "xgboost", "torch", "optuna", "shap", "statsmodels", "flask", "matplotlib"]
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: _pkg_version(p) for p in pkgs},
    }
    try:
        import torch
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch_cuda_available"] = False
    return info


def run_step(name: str, cmd: list[str], cwd: Path) -> dict:
    print(f"\n==================== [STEP] {name} ====================")
    print("CMD:", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    status = "ok" if proc.returncode == 0 else "failed"
    print(f"[STEP] {name} -> {status.upper()} ({elapsed:.2f}s, exit={proc.returncode})")
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{name}' failed with exit code {proc.returncode}")
    return {"step": name, "cmd": cmd, "status": status, "elapsed_sec": elapsed}


def run_smoke_mode() -> dict:
    """Zero-external-data synthetic end-to-end verification of core scientific invariants."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb

    from src.baselines import OnlineIndividualVMM
    from src.data_loader import compute_rps_outcome
    from src.features import (
        FORBIDDEN_SUBSTRINGS,
        build_causal_features,
        build_z3_equivariant_features,
        verify_strict_causality,
        z3_probs_to_absolute_probs,
    )
    from src.metrics import evaluate_predictions, evaluate_uniform_theoretical
    from src.splits import create_primary_splits, verify_split_integrity

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    # 1. Generate synthetic 24-player x 60-round dataset with realistic cyclic habit + timeouts
    strategies = ["prev_move_positive", "opponent_prev_move_nil", "win_nil_lose_positive"]
    rows = []
    players = []
    for i in range(24):
        pid = f"syn_p{i:02d}"
        gid = f"syn_g{i:02d}"
        strat = strategies[i % len(strategies)]
        players.append({"player_id": pid, "game_id": gid, "bot_strategy": strat})
        last_h = int(rng.integers(0, 3))
        for r in range(1, 61):
            if r == 1:
                hm = last_h
                om = int(rng.integers(0, 3))
            else:
                # 75% shift+1 habit so predictive models beat uniform clearly
                hm = (last_h + 1) % 3 if rng.random() < 0.75 else int(rng.integers(0, 3))
                om = last_h if rng.random() < 0.85 else int(rng.integers(0, 3))
            is_timeout = (i == 0 and r == 15)
            if is_timeout:
                rows.append({
                    "game_id": gid, "player_id": pid, "round_index": r, "bot_strategy": strat,
                    "human_move": -1, "opp_move": om, "outcome": 0, "player_rt": np.nan,
                    "outcome_viewtime": 800.0, "player_points": -1.0, "is_valid_target": False,
                })
            else:
                oc = compute_rps_outcome(hm, om)
                rows.append({
                    "game_id": gid, "player_id": pid, "round_index": r, "bot_strategy": strat,
                    "human_move": hm, "opp_move": om, "outcome": oc,
                    "player_rt": float(rng.uniform(400, 1100)), "outcome_viewtime": 900.0,
                    "player_points": float(3.0 if oc == 2 else (-1.0 if oc == 0 else 0.0)),
                    "is_valid_target": True,
                })
                last_h = hm

    trials_df = pd.DataFrame(rows)
    players_df = pd.DataFrame(players)

    # 2. Group splits & disjointness
    splits_df = create_primary_splits(players_df, n_cv_folds=3, random_seed=42)
    split_audit = verify_split_integrity(trials_df, splits_df, group_col="player_id")

    # 3. Causal features & perturbation invariance
    abs_df, feat_groups = build_causal_features(trials_df, window=5, alpha=1.0)
    z3_df, z3_cols = build_z3_equivariant_features(abs_df, window=5)
    all_names = [c for cols in feat_groups.values() for c in cols] + z3_cols
    assert not any(any(b in c for b in FORBIDDEN_SUBSTRINGS) for c in all_names)
    causality_rep = verify_strict_causality(trials_df, window=5)
    assert causality_rep["causality_test_passed"] and causality_rep["max_abs_diff_up_to_perturbed_round"] == 0.0

    # 4. Z3 exact inverse check
    ref = np.array([0, 1, 2, -1], dtype=int)
    p_rel = np.array([[0.1, 0.7, 0.2], [0.2, 0.5, 0.3], [0.3, 0.6, 0.1], [0.9, 0.05, 0.05]])
    p_abs = z3_probs_to_absolute_probs(p_rel, ref)
    assert np.allclose(p_abs[0], [0.1, 0.7, 0.2])
    assert np.allclose(p_abs[1], [0.3, 0.2, 0.5])
    assert np.allclose(p_abs[2], [0.6, 0.1, 0.3])
    assert np.allclose(p_abs[3], [1 / 3, 1 / 3, 1 / 3])

    # 5. Fit & evaluate Uniform, Online VMM, LogReg-Z3, LightGBM-Z3 on synthetic split
    z3_df = z3_df.merge(splits_df[["player_id", "split"]], on="player_id", how="left")
    eval_m = (z3_df["round_index"] >= 2) & z3_df["is_valid_target"]
    tr_m = eval_m & (z3_df["split"] == "train") & (z3_df["target_z3"] >= 0)
    te_m = eval_m & (z3_df["split"] == "test")

    X_tr = z3_df.loc[tr_m, z3_cols].values.astype(np.float32)
    y_tr = z3_df.loc[tr_m, "target_z3"].values.astype(int)
    X_te = z3_df.loc[te_m, z3_cols].values.astype(np.float32)
    y_te = z3_df.loc[te_m, "human_move"].values.astype(int)
    ref_te = z3_df.loc[te_m, "ref_move"].values.astype(int)
    p_te_ids = z3_df.loc[te_m, "player_id"].values

    unif = evaluate_uniform_theoretical(y_te, p_te_ids)
    assert abs(unif["accuracy"] - 1.0 / 3.0) < 1e-12

    lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=200, random_state=42))])
    lr.fit(X_tr, y_tr)
    p_lr = z3_probs_to_absolute_probs(lr.predict_proba(X_te), ref_te)
    ev_lr = evaluate_predictions(y_te, p_lr, p_te_ids, n_bootstrap=100, seed=42)

    gbm = lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=40, random_state=42, n_jobs=2, verbose=-1)
    gbm.fit(X_tr, y_tr)
    p_gbm = z3_probs_to_absolute_probs(gbm.predict_proba(X_te), ref_te)
    ev_gbm = evaluate_predictions(y_te, p_gbm, p_te_ids, n_bootstrap=100, seed=42)

    ovmm = OnlineIndividualVMM(alpha=1.0).predict_proba(trials_df)
    ovmm_te = ovmm[te_m.values]
    ev_ovmm = evaluate_predictions(y_te, ovmm_te, p_te_ids, n_bootstrap=100, seed=42)

    assert ev_lr["accuracy"] > 0.60 and ev_gbm["accuracy"] > 0.60 and ev_ovmm["accuracy"] > 0.55

    # 6. Neural sequence causality check (if PyTorch is installed)
    neural_checked = False
    try:
        from src.deep_models import CausalRNNModel, CausalTransformerModel, verify_sequence_model_causality
        assert verify_sequence_model_causality(CausalRNNModel(27, 32, 1, 0.0, "gru"), 27)
        assert verify_sequence_model_causality(CausalRNNModel(23, 32, 1, 0.0, "lstm"), 23)
        assert verify_sequence_model_causality(CausalTransformerModel(23, 32, 4, 1, 64, 0.0), 23)
        neural_checked = True
    except ImportError:
        neural_checked = False

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "mode": "smoke",
        "synthetic_only": True,
        "elapsed_sec": elapsed,
        "split_audit": split_audit,
        "causality_passed": True,
        "z3_inverse_passed": True,
        "neural_causality_checked": neural_checked,
        "synthetic_test_acc": {
            "uniform_theoretical": round(unif["accuracy"], 4),
            "online_vmm": round(ev_ovmm["accuracy"], 4),
            "logreg_z3": round(ev_lr["accuracy"], 4),
            "lgbm_z3": round(ev_gbm["accuracy"], 4),
        },
    }
    print("\n=== [SMOKE] SYNTHETIC PIPELINE VERIFICATION PASSED ===")
    print(json.dumps(summary, indent=2))
    return summary


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_outputs(stage: str, tuning: str) -> list[str]:
    """Required products, including inputs consumed only in later stages."""
    if stage == "S1":
        return [
            f"data/processed/{cohort}_{suffix}"
            for cohort in ("primary", "dyads")
            for suffix in ("trials.parquet", "features_w10.parquet", "features_z3_w10.parquet",
                           "players.csv", "splits.csv")
        ] + ["results/s1_" + f for f in ("data_audit_and_features.json", "bot_strategy_summary.csv",
                                         "player_eda_primary.csv", "player_eda_dyads.csv")]
    if stage in ("S2", "S3a", "S3b"):
        prefix = {"S2": "s2", "S3a": "s3a", "S3b": "s3"}[stage]
        outputs = [f"results/preds/{prefix}_{split}_probs.npz" for split in ("val", "test")]
        if stage == "S2":
            return outputs + ["results/s2_baseline_and_default_ml.csv"]
        if stage == "S3a":
            outputs += ["results/s3a_tuned_ml.csv", "results/s3a_best_hyperparams.json"]
            outputs += [f"models/{m}_tuned.joblib" for m in ("lr_z3", "lgbm_abs", "lgbm_z3", "xgb_abs", "xgb_z3")]
            if tuning == "search":
                outputs += [f"results/s3_{name}.csv" for name in (
                    "tune_lr_z3", "tune_rf_z3", "optuna_lgbm_abs", "optuna_lgbm_z3", "optuna_xgb_abs", "optuna_xgb_z3")]
            return outputs
        return outputs + ["results/s3_tuned_ml_and_dl.csv", "results/s3_tuning_and_ensemble_meta.json",
                          "results/s3_dl_histories.json"] + [
            f"models/causal_{m}.pt" for m in ("gru_abs", "gru_z3", "lstm_z3", "transformer_abs", "transformer_z3")]
    tables = {
        "S4": "null_controls window_sweep feature_ablations all183_player_oof_metrics all183_by_bot_strategy dyads_external_validation paired_significance_tests nested_oof_folds",
        "S5": "z3_sample_efficiency online_adaptation_trajectory aha_changepoints aha_aligned_trajectories info_theory_vs_ml_primary info_theory_dyads player_clusters cluster_summary shap_global_importance shap_group_shares",
        "S9_loso": "loso_by_strategy generalization_hierarchy",
        "S9_rest": "moderation_by_strategy strengthened_controls_raw strengthened_controls_summary regime_signal_decomposition",
    }
    extras = {
        "S4": ["s4_summary_meta.json", "preds/s4_all183_oof_lgbm_z3.npz", "preds/s4_nested_oof.npz"],
        "S5": ["s5_innovations_summary.json", "preds/s5_fixed_share_test.npz"],
        "S9_loso": ["s9_loso_meta.json"],
        "S9_rest": ["s9_deepening_summary.json"],
    }
    prefix = stage.split("_")[0].lower()
    return [f"results/{prefix}_{name}.csv" for name in tables[stage].split()] + [
        "results/" + name for name in extras[stage]]


def run_pipeline(args, manifest: dict) -> None:
    """Checkpoint each successful stage. A rerun invalidates all its dependants."""
    cache_path = ROOT / "results" / "stage_cache.json"
    cache = {}
    if args.resume and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cache, dict):
                cache = {}
        except ValueError:
            print("[RESUME] Unreadable stage cache, rebuilding.")
    tuning = "fixed" if args.mode == "main" else "search"
    sources = [*sorted((ROOT / "configs").glob("*.*")), *sorted((ROOT / "src").glob("*.py"))]
    common = {str(p.relative_to(ROOT)): fingerprint(p) for p in sources}
    manifest["input_hashes"] = common
    completed = {}

    def save_cache():
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(completed, indent=2), encoding="utf-8")
        tmp.replace(cache_path)

    def stage(name, script, *flags):
        script = "experiments/" + script + ".py"
        cmd = [sys.executable, script, *flags]
        key = {"cmd": cmd[1:], "inputs": common, "script": fingerprint(ROOT / script),
               "environment": manifest["environment"]}
        paths = stage_outputs(name, tuning)

        def hashes():
            return {p: fingerprint(ROOT / p) for p in paths
                    if (ROOT / p).is_file() and (ROOT / p).stat().st_size}

        old = cache.get(name)
        if (isinstance(old, dict) and old.get("key") == key
                and isinstance(old.get("outputs"), dict) and set(old["outputs"]) == set(paths)
                and old["outputs"] == hashes()):
            print(f"[RESUME] {name} inputs and outputs verified.")
            manifest["steps"].append({"step": name, "cmd": cmd, "status": "reused"})
            completed[name] = old
            return
        cache.clear()
        save_cache()  # invalidate before execution, including interrupted runs
        manifest["steps"].append(run_step(name, cmd, ROOT))
        outputs = hashes()
        missing = sorted(set(paths) - outputs.keys())
        if missing:
            raise RuntimeError(f"{name} missing outputs: {missing}")
        completed[name] = {"key": key, "outputs": outputs}
        save_cache()

    def run_script(name, script_rel_path, *flags):
        manifest["steps"].append(run_step(name, [sys.executable, script_rel_path, *flags], ROOT))

    stage("S1", "step1_prepare_data")
    stage("S2", "step2_benchmark_baselines")
    if args.mode == "baseline":
        return
    for part, name in [("ml", "S3a"), ("dl", "S3b")]:
        stage(name, "step3_tune_and_train", "--part", part, "--tuning-mode", tuning)
    if args.mode == "main":
        run_script("verify_core_integrity", "scripts/verify_results.py", "--check-integrity", "--allow-partial")
        return
    stage("S4", "step4_ablations_and_stats")
    stage("S5", "step5_online_meta_and_xai")
    if not args.skip_figures:
        run_script("Step7_core_figures", "experiments/step7_plot_figures.py", "--group", "core")
    stage("S9_loso", "step6_generalization_deepening", "--part", "loso")
    stage("S9_rest", "step6_generalization_deepening", "--part", "rest")
    if not args.skip_figures:
        run_script("Step7_deepening_figures", "experiments/step7_plot_figures.py", "--group", "deepening")
    run_script(
        "verify_full_integrity",
        "scripts/verify_results.py",
        "--check-integrity",
        *([] if args.skip_figures else ["--check-figures"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce Are-You-Really-Random experiments.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "baseline", "main", "full"],
        required=True,
        help="smoke (synthetic), baseline (Steps 1-2), main (Steps 1-3 fixed hyperparams), full (Steps 1-7 fresh search).",
    )
    parser.add_argument("--local-mirror", type=Path, default=None, help="Optional local mirror dir for download_data.py.")
    parser.add_argument("--resume", action="store_true", help="Reuse compatible stages with complete, unchanged outputs.")
    parser.add_argument("--skip-figures", action="store_true", help="In full mode, skip figure generation (Step 7).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    manifest = {
        "mode": args.mode,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "environment": collect_env_info(),
        "steps": [],
    }

    if args.mode == "smoke":
        smoke_res = run_smoke_mode()
        manifest["steps"].append({"step": "smoke_synthetic", "status": "ok", "elapsed_sec": smoke_res["elapsed_sec"]})
        manifest["smoke_summary"] = smoke_res
        manifest["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
        with open(res_dir / "run_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return 0

    # Verify or fetch pinned upstream data first
    data_cmd = [py, "scripts/download_data.py"]
    if args.local_mirror is not None:
        data_cmd += ["--local-mirror", str(args.local_mirror)]
    manifest["steps"].append(run_step("data_verify_or_fetch", data_cmd, ROOT))

    run_pipeline(args, manifest)
    manifest["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    with open(res_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[REPRODUCE] {args.mode} mode completed in {manifest['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
