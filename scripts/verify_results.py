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
        s1 = json.loads((REF_DIR / "s1_data_audit_and_features.json").read_text(encoding="utf-8"))
        s3 = pd.read_csv(REF_DIR / "s3_tuned_ml_and_dl.csv").set_index("model")
        s4_dyad = pd.read_csv(REF_DIR / "s4_dyads_external_validation.csv").set_index(["model", "scope"])
        anchors = [
            ("ref_primary_players", s1["audit_primary"]["clean_games"], 183, 0),
            ("ref_primary_eval_rounds", s1["audit_primary"]["valid_trials_round_ge_2"], 54600, 0),
            ("ref_ensemble_test_acc", round(float(s3.loc["Multi-Family Ensemble (Z3+TempCal)", "test_acc"]), 5), 0.73452, 1e-5),
            ("ref_dyads_zero_shot_acc", round(float(s4_dyad.loc[("LightGBM-Z3 (Zero-Shot from Bot)", "ZeroShot-All53Dyad"), "accuracy"]), 5), 0.49117, 1e-5),
        ]
        for name, got, exp, tol in anchors:
            diff = abs(got - exp)
            checks.append({"name": name, "status": "PASS" if diff <= tol else "FAIL", "got": got, "ref": exp, "diff": diff, "tol": tol})
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Independently verify locally generated results against reference.")
    parser.add_argument("--mode", choices=["baseline", "main", "full"], default="main")
    parser.add_argument("--check-ref-only", action="store_true")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    checks: list[dict] = []
    checks.extend(check_reference_integrity())

    if not args.check_ref_only:
        # 1. Verify S1 discrete invariants (must exist in results/, NOT results/reference/)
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
            c_ok = bool(s1_run["causality_report"]["causality_test_passed"]) and s1_run["causality_report"]["max_abs_diff_up_to_perturbed_round"] == 0.0
            checks.append({"name": "S1_causality_perturbation", "status": "PASS" if c_ok else "FAIL", "got": s1_run["causality_report"]["max_abs_diff_up_to_perturbed_round"], "ref": 0.0, "tol": 0.0})

        # 2. Verify S2 (19 models)
        s2_run_path = RUN_DIR / "s2_baseline_and_default_ml.csv"
        if not s2_run_path.exists():
            checks.append({"name": "S2_generated", "status": "FAIL", "detail": "results/s2_baseline_and_default_ml.csv not found."})
        else:
            s2_run = pd.read_csv(s2_run_path).set_index("model")
            s2_ref = pd.read_csv(REF_DIR / "s2_baseline_and_default_ml.csv").set_index("model")
            checks.append({"name": "S2_model_count", "status": "PASS" if len(s2_run) == 19 else "FAIL", "got": len(s2_run), "ref": 19, "tol": 0})
            for mdl in s2_ref.index:
                if mdl not in s2_run.index:
                    checks.append({"name": f"S2:{mdl}", "status": "FAIL", "detail": "Missing model row"})
                    continue
                is_det = s2_ref.loc[mdl, "family"] in ("Baseline", "Markov", "Online-Only")
                acc_tol = 1e-9 if is_det else 0.008
                ll_tol = 1e-9 if is_det else 0.010
                da = abs(float(s2_run.loc[mdl, "test_acc"]) - float(s2_ref.loc[mdl, "test_acc"]))
                dl = abs(float(s2_run.loc[mdl, "test_log_loss"]) - float(s2_ref.loc[mdl, "test_log_loss"]))
                checks.append({
                    "name": f"S2:{mdl}",
                    "status": "PASS" if (da <= acc_tol and dl <= ll_tol) else "FAIL",
                    "got_acc": round(float(s2_run.loc[mdl, "test_acc"]), 5),
                    "ref_acc": round(float(s2_ref.loc[mdl, "test_acc"]), 5),
                    "diff_acc": round(da, 6),
                    "got_ll": round(float(s2_run.loc[mdl, "test_log_loss"]), 5),
                    "ref_ll": round(float(s2_ref.loc[mdl, "test_log_loss"]), 5),
                    "diff_ll": round(dl, 6),
                    "tol": f"acc<={acc_tol}, ll<={ll_tol}",
                })

        # 3. Verify S3 (main/full) + independent recomputation from s3_test_probs.npz
        if args.mode in ("main", "full"):
            s3_run_path = RUN_DIR / "s3_tuned_ml_and_dl.csv"
            s3_npz_path = RUN_DIR / "preds" / "s3_test_probs.npz"
            if not s3_run_path.exists():
                checks.append({"name": "S3_generated", "status": "FAIL", "detail": "results/s3_tuned_ml_and_dl.csv not found."})
            else:
                s3_run = pd.read_csv(s3_run_path).set_index("model")
                s3_ref = pd.read_csv(REF_DIR / "s3_tuned_ml_and_dl.csv").set_index("model")
                for mdl in s3_ref.index:
                    if mdl not in s3_run.index:
                        checks.append({"name": f"S3:{mdl}", "status": "FAIL", "detail": "Missing model row"})
                        continue
                    is_dl = s3_ref.loc[mdl, "family"] in ("Deep-Sequence", "Deep-Tabular", "Ensemble")
                    acc_tol = 0.015 if is_dl else 0.008
                    ll_tol = 0.020 if is_dl else 0.010
                    da = abs(float(s3_run.loc[mdl, "test_acc"]) - float(s3_ref.loc[mdl, "test_acc"]))
                    dl = abs(float(s3_run.loc[mdl, "test_log_loss"]) - float(s3_ref.loc[mdl, "test_log_loss"]))
                    checks.append({
                        "name": f"S3:{mdl}",
                        "status": "PASS" if (da <= acc_tol and dl <= ll_tol) else "FAIL",
                        "got_acc": round(float(s3_run.loc[mdl, "test_acc"]), 5),
                        "ref_acc": round(float(s3_ref.loc[mdl, "test_acc"]), 5),
                        "diff_acc": round(da, 6),
                        "got_ll": round(float(s3_run.loc[mdl, "test_log_loss"]), 5),
                        "ref_ll": round(float(s3_ref.loc[mdl, "test_log_loss"]), 5),
                        "diff_ll": round(dl, 6),
                        "tol": f"acc<={acc_tol}, ll<={ll_tol}",
                    })
                # Independent recomputation of test_acc from freshly saved s3_test_probs.npz + primary_features_w10.parquet
                feat_pq = ROOT / "data" / "processed" / "primary_features_w10.parquet"
                splits_csv = ROOT / "data" / "processed" / "primary_splits.csv"
                if s3_npz_path.exists() and feat_pq.exists() and splits_csv.exists():
                    df_f = pd.read_parquet(feat_pq).merge(pd.read_csv(splits_csv)[["player_id", "split"]], on="player_id", how="left")
                    te_m = (df_f["round_index"] >= 2) & df_f["is_valid_target"] & (df_f["split"] == "test")
                    y_te = df_f.loc[te_m, "human_move"].values.astype(int)
                    z = np.load(s3_npz_path)
                    ens_key = "Multi-Family_Ensemble_Z3plusTempCal"
                    if ens_key in z.files:
                        p_ens = z[ens_key]
                        recomp_acc = float((np.argmax(p_ens, axis=1) == y_te).mean())
                        csv_acc = float(s3_run.loc["Multi-Family Ensemble (Z3+TempCal)", "test_acc"])
                        diff_re = abs(recomp_acc - csv_acc)
                        checks.append({
                            "name": "S3_independent_recompute_ensemble",
                            "status": "PASS" if (len(y_te) == 11033 and diff_re < 1e-9) else "FAIL",
                            "got": recomp_acc,
                            "ref": csv_acc,
                            "n_test": int(len(y_te)),
                            "diff": diff_re,
                            "tol": 1e-9,
                        })

        # 4. Verify S4, S5, S9 when --mode full
        if args.mode == "full":
            for fname in [
                "s4_dyads_external_validation.csv",
                "s4_feature_ablations.csv",
                "s4_paired_significance_tests.csv",
                "s5_innovations_summary.json",
                "s9_generalization_hierarchy.csv",
                "s9_strengthened_controls_summary.csv",
                "s9_deepening_summary.json",
            ]:
                p = RUN_DIR / fname
                checks.append({
                    "name": f"Full_artifact:{fname}",
                    "status": "PASS" if (p.exists() and p.stat().st_size > 0) else "FAIL",
                    "detail": "present" if p.exists() else "NOT GENERATED YET",
                })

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
