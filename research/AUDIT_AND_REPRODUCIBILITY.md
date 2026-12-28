# Scientific Audit & Reproducibility Guide

This document provides full transparency on the experimental protocols, hyperparameter search budgets, leakage audits, known methodological nuances, and step-by-step reproduction commands for **Are You Really Random?**.

---

## 1. Strict Anti-Leakage & Statistical Invariants

1. **Temporal Causality**: Every feature and neural sequence step predicting round `t` (`t >= 2`) consumes strictly rounds `1..t-1`. Contemporaneous moves, outcomes, reaction times (`player_rt[t]`), and post-experiment survey items are excluded. Verified by automated causal perturbation tests (`verify_strict_causality` and `verify_sequence_model_causality`: perturbing round 50 onward produces `max_abs_diff = 0.0` for all rounds `<= 50`).
2. **Timeout Masking**: 120 timeout rounds (`player_move == 'none'`) in `hm_rps_public` and 28 in `rps-dyads` are retained in timeline alignment, masked out of targets/evaluation, and encoded with sentinel missing states in subsequent lagged features.
3. **Group-Disjoint Splits**:
   - Primary (`hm_rps_public`, 183 players): stratified by `bot_strategy`, grouped by `player_id` into **109 Train / 37 Val / 37 Test** (0 shared players; 11,033 held-out test rounds).
   - External (`rps-dyads`, 53 dyads = 106 humans): grouped by `game_id` (31 / 11 / 11 dyads and 5-fold dyad-grouped CV; 0 shared dyads; 31,669 valid rounds).
   - All scalers, early stopping, Optuna tuning, temperature calibration, and simplex ensemble weights are fit strictly without touching the 37 Test players.
4. **Clustered Statistical Inference**: All 95% confidence intervals use player- or dyad-level cluster bootstrap (`B = 2,000`). Pairwise model comparisons use paired Wilcoxon signed-rank tests + 10,000 sign-flip permutation tests with Holm-Bonferroni correction across 17 comparisons.
5. **Theoretical Uniform Baseline**: Evaluated at exact analytical expectation (`Acc = 1/3`, `Log Loss = ln 3 = 1.0986`, `Brier = 2/3`, `ECE = 0`) rather than deterministic `argmax` tie-breaking.

---

## 2. Transparent Disclosure of Methodological Nuances

- **Validation Set Reuse in S3/S5**: The 37-player `val` split is shared across S3 early stopping, direct-Val Optuna trials, temperature scaling (`T = 0.902`), simplex ensemble weighting, and S5 Fixed-Share `(eta, alpha)` grid selection. Therefore reported `val_*` scores are mildly optimistic; the 37-player `test` set remains strictly untouched and unbiased.
- **Historical Optuna Search Budgets (`configs/experiment_config.yaml` vs `configs/fixed_hyperparams.json`)**:
  - Historical reference `s3_optuna_lgbm_abs.csv` contains 16 Dev-CV trials from an earlier tuning run, whereas `s3_optuna_lgbm_z3.csv` ran 30 direct-Val trials (`XGBoost` ran 18 each; `LR` 9-pt grid; `RF` 12-pt grid).
  - Untuned head-to-head S2 comparisons (`LogReg`, `RF`, `LGBM`, `XGB`) and matched deep-model comparisons (`ResMLP`, `Causal-Transformer`) all used 100% identical budgets and independently confirm the Z₃ symmetry advantage.
  - In this release, `experiments/run_s3_tuning_and_dl.py` exposes explicit `--tuning-mode fixed` (retrains from scratch using `configs/fixed_hyperparams.json`, zero cached predictions reused) and `--tuning-mode search` (fresh Optuna/grid search using exact budgets in `configs/experiment_config.yaml`).
- **Numerical Best vs. Statistical Significance**: Fixed-Share online replay achieves the highest numerical accuracy on Test (`73.70%`, `8,131/11,033`) vs. the static calibrated ensemble (`73.45%`, `8,104/11,033`, `LL 0.5963`, `ECE 0.0059`), but the paired difference is **not statistically significant** (`Acc p = 0.707`, `LL p = 0.080`). We treat the static calibrated ensemble as the primary probability-optimal result and Fixed-Share as an online adaptation extension.
- **Redundant Feature Pair in Z₃ Matrix**: `z3_g3_wsls_abs_pd{0,1,2}` equals `g3_hum_wsls_self_p{0,1,2}` on valid-reference rows (splitting per-feature TreeSHAP across the pair while leaving `G3_Outcome_WSLS` group totals unaffected).
- **S9-4 Behavioral Regime Shift DiD**: Round-matched DiD confirms that broad pre-vs-post RT speedup is confounded by practice (`DiD p = 0.075` n.s.), while ML accuracy jump (`+30.40 pp`, `p = 1.24e-14`), peak-to-post RT drop (`-0.196 log-RT`, `p = 1.69e-4`), and post-experiment Survey Q4 (`p = 1.02e-5`) remain robust.

---

## 3. Reproduction Modes & Expected Verification Tolerances

| Mode | Command | What It Actually Runs | External Data? |
| :--- | :--- | :--- | :---: |
| **Smoke** | `python scripts/reproduce.py --mode smoke` | Synthetic 24-player × 60-round pipeline: splits, causality (`0.0`), Z₃ inverse, Online VMM, LogReg, LightGBM, PyTorch sequence causality (~10s). | No |
| **Baseline** | `python scripts/reproduce.py --mode baseline` | Pinned data SHA-256 verification → S1 cleaning/splits/features → S2 all 19 baselines & default ML (~3–4 min). | Yes |
| **Main** | `python scripts/reproduce.py --mode main` | S1 → S2 → S3 (`--tuning-mode fixed`: retrains all tuned ML + 7 PyTorch deep models from scratch, re-fits Val ensemble weights & temperature, evaluates Test) + integrity check (~6–12 min on GPU; ~15–25 min CPU). | Yes |
| **Full** | `python scripts/reproduce.py --mode full` | Complete S1–S9 from scratch including fresh Optuna search (`--tuning-mode search`), S4 ablations/dyads/stats, S5 XAI/Fixed-Share/clusters, S6 figures, S9 LOSO/moderation/retrained controls/DiD, S9 figures. Supports `--resume`. | Yes |
| **Verify** | `python scripts/verify_results.py --mode main` | Independently recomputes generated outputs in `results/` against `results/reference/` and verifies reference bundle integrity & zero-UUID privacy hygiene. | After run |

### Pre-Stated Verification Tolerances (`scripts/verify_results.py`)
- **Discrete invariants** (player counts `183`/`53`, eval rounds `54,600`/`11,033`/`31,669`, split overlap `0`, causal perturbation error `0.0`): **exact (`tol = 0`)**.
- **Deterministic baselines & Markov models**: `abs_tol = 1e-9`.
- **Tree models retrained with fixed hyperparameters** (minor cross-platform floating-point / OpenMP thread reduction variance): `acc <= 0.008`, `log_loss <= 0.010`.
- **Stochastic PyTorch neural models & freshly re-weighted multi-family ensemble** (GPU/CPU cuDNN kernel nondeterminism across PyTorch versions): `acc <= 0.015`, `log_loss <= 0.020`.
