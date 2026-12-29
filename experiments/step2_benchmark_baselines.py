"""Step 2: Benchmark 9 Baselines/Markov Models and 10 Default Traditional ML Models (19 models total).

Compares BOTH Standard Absolute-Frame (252 features) and Z3-Equivariant Relative-Frame
(243 features) under strict player-grouped train/val/test evaluation (rounds 2..300,
valid targets only). See `docs/MODELS.md` and `src/model_registry.py` for the full index.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.baselines import (
    GlobalPriorBaseline,
    OnlineIndividualVMM,
    PlayerOnlineFreqBaseline,
    PopulationMarkovChain,
    UniformBaseline,
    VariableOrderMarkovModel,
    WSLSRuleBaseline,
)
from src.dataset_io import (
    evaluate_and_format_row,
    load_config,
    load_primary_benchmark_data,
    make_pred_key,
)
from src.features import z3_probs_to_absolute_probs
from src.model_registry import Z3_DEFAULT_SUBSET
from src.traditional_ml import fit_and_predict_tabular, make_default_traditional_models


def main() -> None:
    cfg = load_config(ROOT)
    seed = int(cfg["project"]["random_seed"])
    n_jobs = int(cfg["training"]["n_jobs"])
    min_round = int(cfg["splits"]["primary_eval_min_round"])
    dirichlet_alpha = float(cfg["features"].get("dirichlet_alpha", 1.0))

    res_dir = ROOT / "results"
    preds_dir = res_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    data = load_primary_benchmark_data(ROOT, cfg, load_trials=False)
    print(
        f"Primary eval counts (round >= {min_round}, valid target): "
        f"Train={data.tr_mask.sum()}, Val={data.va_mask.sum()}, Test={data.te_mask.sum()}"
    )

    results_rows: list[dict] = []
    saved_val_probs: dict[str, np.ndarray] = {}
    saved_test_probs: dict[str, np.ndarray] = {}

    def record(name: str, family: str, frame: str, p_va: np.ndarray, p_te: np.ndarray, fit_s: float, inf_s: float) -> None:
        row = evaluate_and_format_row(
            name, family, frame,
            data.y_va, p_va, data.p_va_ids,
            data.y_te, p_te, data.p_te_ids,
            fit_s, inf_s, seed=seed,
        )
        results_rows.append(row)
        key = make_pred_key(name, plus_to_word=False)
        saved_val_probs[key] = p_va.astype(np.float32)
        saved_test_probs[key] = p_te.astype(np.float32)

    # =========================================================================
    # 1. BASELINE & MARKOV MODELS (9 models)
    # =========================================================================
    print("\n=== [Step 2] Running Baselines & Markov Models (9 models) ===")
    baselines = [
        ("Uniform Random", "Baseline", "Absolute", UniformBaseline()),
        ("Global Empirical Prior", "Baseline", "Absolute", GlobalPriorBaseline(alpha=dirichlet_alpha)),
        ("Player Online Frequency", "Baseline", "Online", PlayerOnlineFreqBaseline(alpha=dirichlet_alpha)),
        ("WSLS Heuristic Rule", "Baseline", "Z3-Rule", WSLSRuleBaseline(alpha=dirichlet_alpha)),
        ("Markov-1 (Own)", "Markov", "Absolute", PopulationMarkovChain(order=1, include_opp=False, alpha=dirichlet_alpha)),
        ("Markov-1 (Joint Own+Opp)", "Markov", "Absolute", PopulationMarkovChain(order=1, include_opp=True, alpha=dirichlet_alpha)),
        ("Markov-2 (Joint Own+Opp)", "Markov", "Absolute", PopulationMarkovChain(order=2, include_opp=True, alpha=2.0)),
        ("Variable-Order Markov (VMM-Z3)", "Markov", "Z3-Equiv", VariableOrderMarkovModel(alpha=2.0)),
        ("Online Individual VMM", "Online-Only", "Online-Z3", OnlineIndividualVMM(alpha=1.5)),
    ]

    for name, family, frame, mdl in baselines:
        t0 = time.perf_counter()
        mdl.fit(data.abs_df.loc[data.tr_mask])
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        if isinstance(mdl, OnlineIndividualVMM):
            va_full = data.abs_df.loc[data.abs_df["split"] == "val"].copy().reset_index(drop=True)
            te_full = data.abs_df.loc[data.abs_df["split"] == "test"].copy().reset_index(drop=True)
            p_va_all = mdl.predict_proba(va_full)
            p_te_all = mdl.predict_proba(te_full)
            va_sub = (va_full["round_index"] >= min_round) & (va_full["is_valid_target"])
            te_sub = (te_full["round_index"] >= min_round) & (te_full["is_valid_target"])
            p_va = p_va_all[va_sub.values]
            p_te = p_te_all[te_sub.values]
        else:
            p_va = mdl.predict_proba(data.abs_df.loc[data.va_mask])
            p_te = mdl.predict_proba(data.abs_df.loc[data.te_mask])
        inf_s = time.perf_counter() - t1
        record(name, family, frame, p_va, p_te, fit_s, inf_s)

    # =========================================================================
    # 2. DEFAULT TRADITIONAL ML MODELS — ABSOLUTE FRAME (6 models, 252 features)
    # =========================================================================
    print("\n=== [Step 2] Training Untuned Traditional ML Models (Absolute Frame, 252 features) ===")
    default_models = make_default_traditional_models(seed=seed, n_jobs=n_jobs)
    for name, builder in default_models.items():
        mdl = builder()
        p_va, fit_s, _ = fit_and_predict_tabular(mdl, data.X_tr, data.y_tr, data.X_va)
        t1 = time.perf_counter()
        p_te = mdl.predict_proba(data.X_te)
        inf_s = time.perf_counter() - t1
        record(name, "Traditional-ML", "Absolute", p_va, p_te, fit_s, inf_s)

    # =========================================================================
    # 3. DEFAULT TRADITIONAL ML MODELS — Z3-EQUIVARIANT FRAME (4 models, 243 features)
    # =========================================================================
    print("\n=== [Step 2] Training Untuned Traditional ML Models (Z3-Equivariant Frame, 243 features) ===")
    for base_name in Z3_DEFAULT_SUBSET:
        mdl = default_models[base_name]()
        p_va_rel, fit_s, _ = fit_and_predict_tabular(mdl, data.X_tr_z3, data.y_tr_z3, data.X_va_z3)
        t1 = time.perf_counter()
        p_te_rel = mdl.predict_proba(data.X_te_z3)
        inf_s = time.perf_counter() - t1
        p_va_abs = z3_probs_to_absolute_probs(p_va_rel, data.ref_va)
        p_te_abs = z3_probs_to_absolute_probs(p_te_rel, data.ref_te)
        z3_name = base_name.replace("(Default)", "(Z3-Equiv Default)")
        record(z3_name, "Traditional-ML", "Z3-Equiv", p_va_abs, p_te_abs, fit_s, inf_s)

    res_df = pd.DataFrame(results_rows).sort_values("test_log_loss").reset_index(drop=True)
    res_df.to_csv(res_dir / "s2_baseline_and_default_ml.csv", index=False)
    np.savez_compressed(preds_dir / "s2_val_probs.npz", **saved_val_probs)
    np.savez_compressed(preds_dir / "s2_test_probs.npz", **saved_test_probs)

    print("\n=== [Step 2] Leaderboard Sorted by Test Log Loss ===")
    print(
        res_df[["model", "frame", "val_acc", "val_log_loss", "test_acc", "test_log_loss", "test_brier", "test_ece"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n[Step 2] Completed successfully!")


if __name__ == "__main__":
    main()
