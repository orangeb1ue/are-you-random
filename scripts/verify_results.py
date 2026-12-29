"""Independent verification of locally reproduced outputs against audited reference results.

Key rules:
  1. Never compares `results/reference/` against itself. Fails clearly if `results/`
     has not been generated locally.
  2. Checks exact discrete invariants (sample counts, splits, class counts, causal 0.0).
  3. Checks continuous metrics against pre-stated tolerances:
       - Deterministic baselines & analytical metrics: abs_tol = 1e-9
       - Tree models (LightGBM/XGBoost/RF fixed hyperparams): abs_tol = 0.008 (acc), 0.010 (ll)
       - Stochastic PyTorch neural models / multi-family ensemble: abs_tol = 0.015 (acc), 0.020 (ll)
  4. Also checks reference bundle integrity and privacy hygiene (`results/reference/`).

Usage:
  python scripts/verify_results.py                       # Verify S1-S3 outputs in results/
  python scripts/verify_results.py --mode baseline       # Verify S1-S2 outputs
  python scripts/verify_results.py --mode main           # Verify S1-S3 outputs
  python scripts/verify_results.py --mode full           # Verify S1-S9 outputs
  python scripts/verify_results.py --check-ref-only      # Only verify results/reference/ integrity
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "results" / "reference"
RUN_DIR = ROOT / "results"

UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)


def check_reference_integrity() -> list[dict]:
    checks = []
    required = [
        "s1_data_audit_and_features.json",
        "s2_baseline_and_default_ml.csv",
        "s3_tuned_ml_and_dl.csv",
        "s4_dyads_external_validation.csv",
        "s4_nested_oof_folds.csv",
        "s9_loso_meta.json",
        "s4_summary_meta.json",
        "s9_deepening_summary.json",
        "s5_innovations_summary.json",
        "s9_strengthened_controls_summary.csv",
        "s9_generalization_hierarchy.csv",
    ]
    missing = [f for f in required if not (REF_DIR / f).exists()]
    checks.append({
        "name": "ref_required_files",
        "status": "PASS" if not missing else "FAIL",
        "got": len(required) - len(missing),
        "ref": len(required),
        "diff": len(missing),
        "tol": 0,
    })

    uuid_hits = 0
    for p in sorted(REF_DIR.glob("*")):
        if p.is_file() and p.suffix.lower() in (".csv", ".json", ".txt", ".md"):
            if UUID_RE.search(p.read_text(encoding="utf-8", errors="ignore")):
                uuid_hits += 1
    checks.append({
        "name": "ref_privacy_zero_uuids",
        "status": "PASS" if uuid_hits == 0 else "FAIL",
        "got": uuid_hits,
        "ref": 0,
        "diff": uuid_hits,
        "tol": 0,
    })

    if not missing:
        nested = read_json(REF_DIR, "s4_summary_meta.json")["nested_oof"]
        did = read_json(REF_DIR, "s9_deepening_summary.json")["behavioral_regime_shift_did"]
        s1 = json.loads((REF_DIR / "s1_data_audit_and_features.json").read_text(encoding="utf-8"))
        s3 = pd.read_csv(REF_DIR / "s3_tuned_ml_and_dl.csv").set_index("model")
        s4_dyad = pd.read_csv(REF_DIR / "s4_dyads_external_validation.csv").set_index(["model", "scope"])
        anchors = [
            ("ref_nested_oof", nested["accuracy"], 0.7116117216117216, 1e-9),
            ("ref_did_shift", did["did_tests"]["acc_jump"]["did_shift_minus_ctrl"], 0.30852742108762066, 1e-9),
            ("ref_primary_players", s1["audit_primary"]["clean_games"], 183, 0),
            ("ref_primary_eval_rounds", s1["audit_primary"]["valid_trials_round_ge_2"], 54600, 0),
            ("ref_ensemble_test_acc", round(float(s3.loc["Multi-Family Ensemble (Z3+TempCal)", "test_acc"]), 5), 0.73452, 1e-5),
            ("ref_dyads_zero_shot_acc", round(float(s4_dyad.loc[("LightGBM-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad"), "accuracy"]), 5), 0.49117, 1e-5),
        ]
        for name, got, exp, tol in anchors:
            diff = abs(got - exp)
            checks.append({"name": name, "status": "PASS" if diff <= tol else "FAIL", "got": got, "ref": exp, "diff": diff, "tol": tol})
    return checks


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_json(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def probabilities(archive, key, count):
    p = archive[key]
    require(p.shape == (count, 3) and np.issubdtype(p.dtype, np.floating), f"{key}: invalid shape or dtype")
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            and np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0), f"{key}: invalid probabilities")
    return p.astype(float)


def evaluation_rows():
    proc = ROOT / "data/processed"
    frame = pd.read_parquet(proc / "primary_features_w10.parquet",
                            columns=["player_id", "round_index", "is_valid_target", "human_move"])
    splits = pd.read_csv(proc / "primary_splits.csv")
    require(splits.split.value_counts().to_dict() == {"train": 109, "val": 37, "test": 37}, "Primary split counts")
    df = frame.merge(splits[["player_id", "split"]], on="player_id", how="left", validate="many_to_one")
    require(df.split.notna().all(), "Unassigned players")
    rows = df.loc[(df.round_index >= 2) & df.is_valid_target]
    require(len(rows) == 54600 and not rows.duplicated(["player_id", "round_index"]).any(), "Invalid trial keys")
    return rows


def verify_predictions(stage, table):
    df = evaluation_rows()
    for part, count in [("val", 11046), ("test", 11033)]:
        y = df.loc[df.split == part, "human_move"].to_numpy(int)
        require(len(y) == count, f"Wrong {part} sample size")
        if part == "test":
            require(np.bincount(y).tolist() == [3351, 3759, 3923], "Wrong test class counts")
        with np.load(RUN_DIR / "preds" / f"{stage}_{part}_probs.npz") as z:
            for name, row in table.iterrows():
                key = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                if stage == "s3":
                    key = key.replace("+", "plus")
                p = probabilities(z, key, count)
                if name == "Uniform Random":
                    require(np.allclose(p, 1/3), "Uniform baseline is not uniform")
                    continue
                p = np.clip(p, 1e-6, 1 - 1e-6)
                p /= p.sum(axis=1, keepdims=True)
                ll = -np.log(p[np.arange(count), y]).mean()
                acc = (p.argmax(axis=1) == y).mean()
                # Float32 serialization can create ties. Preserve exact ensemble checks.
                tol = 1e-9 if name.endswith("(Z3+TempCal)") else 1/count + 1e-9
                require(abs(acc - row[part + "_acc"]) <= tol and abs(ll - row[part + "_log_loss"]) < 1e-6,
                        f"{name} {part}: prediction/CSV mismatch ({acc}, {ll})")


def check_metrics(actual, expected, n, units, acc_tol=0.008, ll_tol=0.010):
    require(actual["n_samples"] == n and actual["n_players"] == units, "Incorrect sample or group count")
    for key, tol in (("accuracy", acc_tol), ("log_loss", ll_tol)):
        require(abs(actual[key] - expected[key]) <= tol, f"{key} differs from reference by more than {tol}")


def full_checks():
    """Validate structure, published anchors and agreement across independent artifacts."""
    def csv(filename, index=None):
        return pd.read_csv(RUN_DIR / filename, index_col=index)

    for name, fields in {
        "s4_null_controls": ["accuracy", "log_loss"],
        "s4_feature_ablations": ["n_features", "accuracy", "log_loss"],
        "s4_window_sweep": ["window_W", "accuracy", "log_loss"],
        "s4_paired_significance_tests": ["n_players", "wilcoxon_p_holm", "perm_p_holm"],
        "s4_all183_by_bot_strategy": ["n_players", "lgbm_z3_acc", "lgbm_z3_ll"],
        "s5_z3_sample_efficiency": ["n_train_players", "z3_acc", "abs_acc"],
        "s5_online_adaptation_trajectory": ["round_start", "FixedShare_Meta_acc"],
        "s5_cluster_summary": ["n_players", "oof_ml_acc_mean"],
        "s5_shap_global_importance": ["mean_abs_shap_total"],
        "s5_shap_group_shares": ["share_pct"],
        "s9_loso_by_strategy": ["n_players", "loso_lgbm_acc", "loso_lgbm_ll"],
        "s9_regime_signal_decomposition": ["Full_Interactive_acc", "Full_Interactive_ll"],
        "s9_moderation_by_strategy": ["n", "pearson_r"],
    }.items():
        path = name + ".csv"
        frame = csv(path)
        ref = pd.read_csv(REF_DIR / path)
        require(set(ref.columns) <= set(frame.columns) and len(frame) == len(ref)
                and np.isfinite(frame[fields].to_numpy(dtype=float)).all(), f"Invalid {name}")
        if name == "s4_paired_significance_tests":
            require((frame.n_players == 37).all() and frame[fields[1:]].apply(lambda c: c.between(0, 1)).all().all()
                    and set(zip(frame.comparison, frame.metric)) == set(zip(ref.comparison, ref.metric)), "Bad paired tests")
        yield name

    for model, scope in [("LightGBM-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad"),
                         ("LightGBM-Z3 (5-Fold Dyad-CV All53)", "InDomain-5FoldDyad")]:
        name = "s4_dyads_external_validation.csv"
        index = ["model", "scope"]
        check_metrics(csv(name, index).loc[(model, scope)], pd.read_csv(REF_DIR / name, index_col=index).loc[(model, scope)],
                      31669, 53)
        yield scope

    for name, count in [("tune_lr_z3", 9), ("tune_rf_z3", 12), ("optuna_lgbm_abs", 20),
                        ("optuna_lgbm_z3", 30), ("optuna_xgb_abs", 18), ("optuna_xgb_z3", 18)]:
        trials = csv(f"s3_{name}.csv")
        ident = "C" if name == "tune_lr_z3" else "trial"
        require(len(trials) == trials[ident].nunique() == count and np.isfinite(trials.cv_log_loss).all()
                and (trials.cv_log_loss > 0).all(), f"Invalid search history: {name}")
        yield name

    df = evaluation_rows()
    folds = csv("s4_nested_oof_folds.csv")
    require(sorted(folds.outer_fold) == list(range(5)) and (folds.inner_fold == (folds.outer_fold+1) % 5).all()
            and folds.n_samples.sum() == 54600 and folds.n_players.sum() == 183
            and folds.num_leaves.isin([7, 15, 31]).all() and (folds.best_iteration > 0).all(), "Invalid nested folds")
    for name, key, filename, n, units in [
        ("s4_summary_meta.json", "nested_oof", "s4_nested_oof.npz", 54600, 183),
        ("s4_summary_meta.json", "all183_oof_overall", "s4_all183_oof_lgbm_z3.npz", 54600, 183),
        ("s5_innovations_summary.json", "fixed_share_test_metrics", "s5_fixed_share_test.npz", 11033, 37),
        ("s9_loso_meta.json", "lgbm_z3", None, 54600, 183),
    ]:
        row = read_json(RUN_DIR, name)[key]
        ref = read_json(REF_DIR, name)[key]
        check_metrics(row, ref, n, units, *([0.015, 0.02] if units == 37 else []))
        if filename:
            with np.load(RUN_DIR / "preds" / filename) as z:
                preds = probabilities(z, "probs", n)
                rows = df if units == 183 else df.loc[df.split == "test"]
                y = rows.human_move.to_numpy(int)
                if units == 183:
                    require(np.array_equal(z["y_true"], y) and np.array_equal(z["round_index"], rows.round_index),
                            f"Incorrect {key} targets")
                    if key == "nested_oof":
                        require(np.array_equal(z["player_id"], rows.player_id), "Incorrect nested player IDs")
                preds = np.clip(preds, 1e-6, 1 - 1e-6)
                preds /= preds.sum(axis=1, keepdims=True)
                ll = -np.log(preds[np.arange(n), y]).mean()
                require(abs((preds.argmax(1) == y).mean() - row["accuracy"]) <= 1/n + 1e-9
                        and abs(ll - row["log_loss"]) < 1e-6, f"Incorrect {key} predictions")
        yield key

    name = "s9_generalization_hierarchy.csv"
    levels = csv(name, "level")
    ref = pd.read_csv(REF_DIR / name, index_col="level")
    require(levels.index.is_unique and len(levels) == 4, "Incorrect number of generalization levels")
    for label, row in ref.iterrows():
        actual = levels.loc[label]
        require(actual.n_units == row.n_units and abs(actual.accuracy - row.accuracy) <= 0.008
                and abs(actual.log_loss - row.log_loss) <= 0.010, f"Incorrect {label}")
    yield "generalization_hierarchy"

    name = "s9_strengthened_controls_summary.csv"
    summary = csv(name, "experiment")
    raw = csv("s9_strengthened_controls_raw.csv")
    expected_controls = pd.read_csv(REF_DIR / name, index_col="experiment")
    require(summary.index.is_unique and set(summary.index) == set(expected_controls.index)
            and set(raw["experiment"]) == set(expected_controls.index)
            and len(raw) == expected_controls.n_reps.sum(), "Incorrect control roster")
    for label, row in expected_controls.iterrows():
        actual = summary.loc[label]
        reps = raw[raw.experiment == label]
        require(len(reps) == actual.n_reps == row.n_reps and reps.rep.nunique() == len(reps)
                and np.isfinite(reps[["accuracy", "log_loss", "brier"]]).all().all()
                and abs(reps.accuracy.mean() - actual.acc_mean) < 1e-9
                and abs(reps.log_loss.mean() - actual.ll_mean) < 1e-9
                and abs(actual.acc_mean - row.acc_mean) <= 0.008
                and abs(actual.ll_mean - row.ll_mean) <= 0.010, f"Incorrect control {label}")
        yield label

    name = "s9_deepening_summary.json"
    results = read_json(RUN_DIR, name)
    did = results["behavioral_regime_shift_did"]
    require((did["n_shift"], did["n_ctrl"], did["bootstrap_resamples"]) == (66, 117, 2000)
            and did["prediction_source"] == "s4_nested_oof" and did["matching"] == "all_control_by_shift_pairs",
            "Wrong matching protocol")
    expected = read_json(REF_DIR, name)["behavioral_regime_shift_did"]
    for key, ref in expected["did_tests"].items():
        row = did["did_tests"][key]
        effect = row["did_shift_minus_ctrl"]
        require(abs(effect - (row["shift_mean"] - row["matched_ctrl_mean"])) < 1e-9
                and row["ci95_lo"] < effect < row["ci95_hi"]
                and all(abs(row[k] - ref[k]) <= (0.015 if key == "acc_jump" else 1e-9)
                        for k in ("did_shift_minus_ctrl", "ci95_lo", "ci95_hi")), f"Invalid DiD {key}")
    yield "matched_did"


def run_integrity_audit(allow_partial: bool = False, check_figures: bool = False) -> int:
    """Verify split disjointness, zero forbidden features, strict causality, and generated artifacts."""
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from scripts.reproduce import stage_outputs
    from src.deep_models import CausalRNNModel, CausalTransformerModel, verify_sequence_model_causality
    from src.features import FORBIDDEN_SUBSTRINGS, verify_strict_causality
    from src.splits import verify_split_integrity

    proc_dir = ROOT / "data/processed"
    fig_dir = ROOT / "figures"
    checks: dict = {}

    trials = pd.read_parquet(proc_dir / "primary_trials.parquet")
    splits = pd.read_csv(proc_dir / "primary_splits.csv")
    dyad_trials = pd.read_parquet(proc_dir / "dyads_trials.parquet")
    dyad_splits = pd.read_csv(proc_dir / "dyads_splits.csv")

    checks["primary_split_integrity"] = verify_split_integrity(trials, splits, group_col="player_id")
    checks["dyad_split_integrity"] = verify_split_integrity(dyad_trials, dyad_splits, group_col="game_id")

    s1 = read_json(RUN_DIR, "s1_data_audit_and_features.json")
    all_feat_names = [c for grp in s1["feature_groups"].values() for c in grp] + s1["z3_feature_names"]
    bad_hits = [c for c in all_feat_names if any(b in c for b in FORBIDDEN_SUBSTRINGS)]
    require(len(bad_hits) == 0, f"Forbidden features found: {bad_hits}")
    checks["zero_forbidden_features"] = True

    checks["tabular_causality"] = verify_strict_causality(trials, window=10)
    require(verify_sequence_model_causality(CausalRNNModel(27, 64, 2, 0.2, "gru"), 27), "GRU causality check failed")
    require(verify_sequence_model_causality(CausalRNNModel(23, 64, 2, 0.2, "lstm"), 23), "LSTM causality check failed")
    require(verify_sequence_model_causality(CausalTransformerModel(23, 64, 4, 2, 128, 0.2), 23), "Transformer causality check failed")
    checks["neural_sequence_causality"] = True

    stages = ["S2", "S3a", "S3b"] if allow_partial else ["S2", "S3a", "S3b", "S4", "S5"]
    pred_audit = {}
    for stage in stages:
        for path in stage_outputs(stage, "fixed"):
            if not path.endswith(".npz"):
                continue
            count = 54600 if stage == "S4" else (11046 if "_val_" in path else 11033)
            with np.load(ROOT / path) as z:
                keys = ["probs"] if stage in ("S4", "S5") else z.files
                require(bool(keys), f"Empty prediction archive: {path}")
                for key in keys:
                    probabilities(z, key, count)
                    pred_audit[f"{path}:{key}"] = True
    checks["prediction_arrays_verified"] = len(pred_audit)

    core_csvs = ["s1_bot_strategy_summary.csv", "s2_baseline_and_default_ml.csv", "s3_tuned_ml_and_dl.csv"]
    extended_csvs = [
        "s4_nested_oof_folds.csv", "s4_null_controls.csv", "s4_window_sweep.csv",
        "s4_feature_ablations.csv", "s4_all183_by_bot_strategy.csv", "s4_dyads_external_validation.csv",
        "s4_paired_significance_tests.csv", "s5_z3_sample_efficiency.csv",
        "s5_online_adaptation_trajectory.csv", "s5_cluster_summary.csv",
        "s5_shap_global_importance.csv", "s9_loso_by_strategy.csv", "s9_generalization_hierarchy.csv",
        "s9_moderation_by_strategy.csv", "s9_strengthened_controls_summary.csv",
        "s9_regime_signal_decomposition.csv",
    ]
    expected_csvs = core_csvs if allow_partial else (core_csvs + extended_csvs)
    missing_csvs = [c for c in expected_csvs if not (RUN_DIR / c).exists() or (RUN_DIR / c).stat().st_size == 0]
    require(len(missing_csvs) == 0, f"Missing/empty scientific CSVs: {missing_csvs}")
    checks["scientific_csvs_verified"] = len(expected_csvs)

    if check_figures:
        expected_figs = [
            "fig01_behavior_landscape", "fig02_model_benchmark", "fig03_z3_equivariance_innovation",
            "fig04_optuna_and_dl_convergence", "fig05_null_controls_and_ablations",
            "fig06_rational_predictability_paradox", "fig07_aha_changepoint_dynamics",
            "fig08_online_adaptation_meta", "fig09_info_theory_and_calibration",
            "fig10_player_phenotyping_and_survey", "fig11_shap_interpretability",
            "fig12_loso_and_moderation", "fig13_controls_and_did",
        ]
        missing_figs = [
            f"{stem}.{ext}"
            for stem in expected_figs
            for ext in ("png", "svg")
            if not (fig_dir / f"{stem}.{ext}").exists() or (fig_dir / f"{stem}.{ext}").stat().st_size == 0
        ]
        require(len(missing_figs) == 0, f"Missing/empty figures: {missing_figs}")
        checks["figures_verified"] = len(expected_figs) * 2

    out_path = RUN_DIR / "s7_verification_report.json"
    out_path.write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== [Verify] ALL SCIENTIFIC INTEGRITY & ANTI-LEAKAGE CHECKS PASSED ===")
    print(json.dumps(checks, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Independently verify locally generated results and scientific invariants.")
    parser.add_argument("--mode", choices=["baseline", "main", "full"], default="main")
    parser.add_argument("--check-ref-only", action="store_true", help="Only verify results/reference/ integrity.")
    parser.add_argument("--check-integrity", action="store_true", help="Run anti-leakage, split, causality & artifact checks.")
    parser.add_argument("--allow-partial", action="store_true", help="With --check-integrity: verify only Steps 1-3.")
    parser.add_argument("--check-figures", action="store_true", help="With --check-integrity: also verify all 13 figures.")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    if args.check_integrity:
        return run_integrity_audit(allow_partial=args.allow_partial, check_figures=args.check_figures)

    checks: list[dict] = []
    try:
        checks.extend(check_reference_integrity())

        if not args.check_ref_only:
            # 1. Verify Step 1 discrete invariants (must exist in results/, NOT results/reference/)
            s1_run_path = RUN_DIR / "s1_data_audit_and_features.json"
            if not s1_run_path.exists():
                checks.append({"name": "S1_generated", "status": "FAIL", "detail": "results/s1_data_audit_and_features.json not found. Run scripts/reproduce.py first."})
            else:
                s1_run = json.loads(s1_run_path.read_text(encoding="utf-8"))
                s1_ref = json.loads((REF_DIR / "s1_data_audit_and_features.json").read_text(encoding="utf-8"))
                for key in ["clean_games", "total_human_trials", "valid_rps_trials", "timeout_trials", "valid_trials_round_ge_2", "rps_rule_mismatches"]:
                    g, r = s1_run["audit_primary"][key], s1_ref["audit_primary"][key]
                    checks.append({"name": f"S1_primary:{key}", "status": "PASS" if g == r else "FAIL", "got": g, "ref": r, "diff": abs(g - r), "tol": 0})
                for key in ["clean_dyads", "clean_players", "valid_rps_trials", "timeout_trials"]:
                    g, r = s1_run["audit_dyads"][key], s1_ref["audit_dyads"][key]
                    checks.append({"name": f"S1_dyads:{key}", "status": "PASS" if g == r else "FAIL", "got": g, "ref": r, "diff": abs(g - r), "tol": 0})
                for key in ("split_audit_primary", "split_audit_dyads"):
                    require(s1_run[key] == s1_ref[key], f"Wrong {key}")
                c_ok = bool(s1_run["causality_report"]["causality_test_passed"]) and s1_run["causality_report"]["max_abs_diff_up_to_perturbed_round"] == 0.0
                checks.append({"name": "S1_causality_perturbation", "status": "PASS" if c_ok else "FAIL", "got": s1_run["causality_report"]["max_abs_diff_up_to_perturbed_round"], "ref": 0.0, "tol": 0.0})

            stages = [("s2", "s2_baseline_and_default_ml.csv", 19)]
            if args.mode in ("main", "full"):
                stages.append(("s3", "s3_tuned_ml_and_dl.csv", 15))
            for stage, filename, count in stages:
                table = pd.read_csv(RUN_DIR / filename, index_col="model")
                ref = pd.read_csv(REF_DIR / filename, index_col="model")
                require(len(table) == count and table.index.is_unique and set(table.index) == set(ref.index),
                        f"Invalid model roster: {filename}")
                for model, expected in ref.iterrows():
                    if expected.family in ("Baseline", "Markov", "Online-Only"):
                        acc_tol, ll_tol = 1e-9, 1e-9
                    elif expected.family in ("Deep-Sequence", "Deep-Tabular", "Ensemble"):
                        acc_tol, ll_tol = 0.015, 0.020
                    else:
                        acc_tol, ll_tol = 0.008, 0.010
                    actual = table.loc[model]
                    da = abs(actual.test_acc - expected.test_acc)
                    dl = abs(actual.test_log_loss - expected.test_log_loss)
                    checks.append({
                        "name": f"{stage.upper()}:{model}",
                        "status": "PASS" if da <= acc_tol and dl <= ll_tol else "FAIL",
                        "got_acc": float(actual.test_acc), "ref_acc": float(expected.test_acc),
                        "diff_acc": float(da), "got_ll": float(actual.test_log_loss),
                        "ref_ll": float(expected.test_log_loss), "diff_ll": float(dl),
                        "tol": f"acc<={acc_tol}, ll<={ll_tol}",
                    })
                verify_predictions(stage, table)
                checks.append({"name": f"{stage.upper()}_independent_recompute", "status": "PASS"})

            if args.mode == "full":
                for name in full_checks():
                    checks.append({"name": name, "status": "PASS"})
    except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError, EOFError, zipfile.BadZipFile) as exc:
        checks.append({"name": "artifact_validation", "status": "FAIL", "detail": str(exc)})

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    summary = {"mode": "ref-only" if args.check_ref_only else args.mode, "passed": n_pass, "failed": n_fail, "checks": checks}

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== [VERIFY RESULTS] mode={summary['mode']} | PASS={n_pass} | FAIL={n_fail} ===")
    for c in checks:
        if c["status"] != "PASS":
            print("  [FAIL]", c)
    if n_fail == 0:
        print("All checked invariants and tolerances PASSED.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
