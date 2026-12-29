# 35-Model Benchmark & Hyperparameter Tuning Map

This guide is the single-page code map for all **35 models** evaluated on the 37 held-out test players (11,033 rounds) in `are-you-random`.

- **Programmatic registry**: [`src/model_registry.py`](../src/model_registry.py) (`MODEL_REGISTRY`, 35 entries)
- **All hyperparameter tuning code**: [`src/tuning.py`](../src/tuning.py) (Logistic Regression grid, Random Forest grid, LightGBM Optuna TPE, XGBoost Optuna TPE, Fixed-Share validation grid)
- **Calibration & ensembling**: [`src/calibration.py`](../src/calibration.py) (shared by research and `arena/`)
- **Audited fixed hyperparameters**: [`configs/fixed_hyperparams.json`](../configs/fixed_hyperparams.json)

---

## Quick Single-Model Commands

You do **not** have to run the entire multi-stage reproduction script to inspect or run a model. All **35 models** can be queried via `--list` / `--info`, **32 base models** run standalone via `scripts/train_model.py`, and the **3 multi-model combinators** (`ensemble_z3`, `ensemble_z3_tempcal`, `fixed_share_meta`) run through `step3` / `step5`:

```bash
# List all 35 models with their IDs, families, and tuning routines
python scripts/train_model.py --list
python scripts/train_model.py --list --family Tuned-ML

# Inspect exact code locations, hyperparameters, and reference metrics for one model
python scripts/train_model.py --info lgbm_z3_tuned

# Run a standalone base model on processed real data (fixed audited params OR fresh Optuna search)
python scripts/train_model.py --model lgbm_z3_tuned --mode fixed
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 10

# Quick synthetic test without external data (a few seconds for baselines/trees; longer for CPU sequence models)
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 3 --synthetic
python scripts/train_model.py --model causal_gru_z3 --synthetic --epochs 5
```

---

## Complete 35-Model Directory

All Test Accuracy and Log Loss values below come directly from [`results/reference/`](../results/reference/) (37 unseen test players, 11,033 rounds).

### Group A — Baselines, Markov Chains & Online Individual (9 models · [`experiments/step2_benchmark_baselines.py`](../experiments/step2_benchmark_baselines.py))

| # | `model_id` | Leaderboard Name | Frame | Model Definition | Tuning / Protocol | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| 1 | `uniform` | Uniform Random | Absolute | [`src/baselines.py`](../src/baselines.py) (`UniformBaseline`) | Analytical exact (1/3, ln 3) | 33.33% | 1.0986 |
| 2 | `global_prior` | Global Empirical Prior | Absolute | [`src/baselines.py`](../src/baselines.py) (`GlobalPriorBaseline`) | Fixed Dirichlet `alpha=1.0` | 35.56% | 1.0970 |
| 3 | `player_online_freq` | Player Online Frequency | Online | [`src/baselines.py`](../src/baselines.py) (`PlayerOnlineFreqBaseline`) | Fixed Dirichlet `alpha=1.0` | 38.14% | 1.0678 |
| 4 | `wsls_rule` | WSLS Heuristic Rule | Z3-Rule | [`src/baselines.py`](../src/baselines.py) (`WSLSRuleBaseline`) | Fixed Dirichlet `alpha=1.0` | 45.27% | 1.0355 |
| 5 | `markov1_own` | Markov-1 (Own) | Absolute | [`src/baselines.py`](../src/baselines.py) (`PopulationMarkovChain`) | `order=1, include_opp=False` | 43.69% | 1.0562 |
| 6 | `markov1_joint` | Markov-1 (Joint Own+Opp) | Absolute | [`src/baselines.py`](../src/baselines.py) (`PopulationMarkovChain`) | `order=1, include_opp=True` | 46.47% | 1.0321 |
| 7 | `markov2_joint` | Markov-2 (Joint Own+Opp) | Absolute | [`src/baselines.py`](../src/baselines.py) (`PopulationMarkovChain`) | `order=2, include_opp=True` | 66.09% | 0.7735 |
| 8 | `vmm_z3` | Variable-Order Markov (VMM-Z3) | Z3-Equiv | [`src/baselines.py`](../src/baselines.py) (`VariableOrderMarkovModel`) | Fixed backoff `alpha=2.0` | 67.94% | 0.7293 |
| 9 | `online_vmm` | Online Individual VMM | Online-Z3 | [`src/baselines.py`](../src/baselines.py) (`OnlineIndividualVMM`) | Pure online `alpha=1.5` | 70.24% | 0.7236 |

### Group B — Untuned Traditional ML: Absolute Frame, 252 features (6 models · [`experiments/step2_benchmark_baselines.py`](../experiments/step2_benchmark_baselines.py))

| # | `model_id` | Leaderboard Name | Model Definition | Tuning / Protocol | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | ---: | ---: |
| 10 | `logreg_abs_default` | LogisticRegression (Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`C=1.0`) | 70.91% | 0.6529 |
| 11 | `linear_svm_abs_default` | LinearSVM-Calibrated (Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`C=0.5`, Platt sigmoid) | 70.97% | 0.6671 |
| 12 | `rbf_svm_abs_default` | RBF-Kernel-SVM (Nystroem) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`gamma=0.01, n=300`) | 69.03% | 0.7082 |
| 13 | `rf_abs_default` | RandomForest (Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`200 trees, depth=12`) | 71.64% | 0.6511 |
| 14 | `lgbm_abs_default` | LightGBM (Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`300 trees, lr=0.05`) | 72.29% | 0.6194 |
| 15 | `xgb_abs_default` | XGBoost (Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`300 trees, lr=0.05`) | 72.35% | 0.6188 |

### Group C — Untuned Traditional ML: Z₃-Equivariant Frame, 243 features (4 models · [`experiments/step2_benchmark_baselines.py`](../experiments/step2_benchmark_baselines.py))

| # | `model_id` | Leaderboard Name | Model Definition | Tuning / Protocol | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | ---: | ---: |
| 16 | `logreg_z3_default` | LogisticRegression (Z3-Equiv Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`C=1.0`, Z₃ target) | 72.65% | 0.6175 |
| 17 | `rf_z3_default` | RandomForest (Z3-Equiv Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`200 trees`, Z₃ target) | 72.81% | 0.6272 |
| 18 | `lgbm_z3_default` | LightGBM (Z3-Equiv Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`300 trees`, Z₃ target) | 72.84% | 0.6081 |
| 19 | `xgb_z3_default` | XGBoost (Z3-Equiv Default) | [`src/traditional_ml.py`](../src/traditional_ml.py) (`make_default_traditional_models`) | Untuned (`300 trees`, Z₃ target) | 73.28% | 0.6057 |

### Group D — Tuned Traditional ML (6 models · [`experiments/step3_tune_and_train.py`](../experiments/step3_tune_and_train.py) `--part ml`)

| # | `model_id` | Leaderboard Name | Frame | Tuning Function ([`src/tuning.py`](../src/tuning.py)) | Search Budget & Protocol | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| 20 | `logreg_z3_tuned` | LogisticRegression (Z3-Tuned) | Z3-Equiv | `tune_logistic_regression` | 9-pt log `C` grid, 3-fold Dev Group CV | 72.66% | 0.6163 |
| 21 | `rf_z3_tuned` | RandomForest (Z3-Tuned) | Z3-Equiv | `tune_random_forest` | 12-pt `(depth, leaf, max_feat)` grid, 3-fold Dev CV | 72.28% | 0.6234 |
| 22 | `lgbm_abs_tuned` | LightGBM (Abs-Tuned) | Absolute | `tune_lightgbm_optuna` | Optuna TPE (20 Val trials; fixed config audited) | 72.86% | 0.6111 |
| 23 | `lgbm_z3_tuned` | **LightGBM (Z3-Tuned)** | Z3-Equiv | `tune_lightgbm_optuna` | Optuna TPE (30 Val trials + early stopping) | **73.23%** | **0.5996** |
| 24 | `xgb_abs_tuned` | XGBoost (Abs-Tuned) | Absolute | `tune_xgboost_optuna` | Optuna TPE (18 Val trials + early stopping) | 72.70% | 0.6105 |
| 25 | `xgb_z3_tuned` | **XGBoost (Z3-Tuned)** | Z3-Equiv | `tune_xgboost_optuna` | Optuna TPE (18 Val trials + early stopping) | **73.15%** | **0.6008** |

### Group E — PyTorch Deep Tabular & Full-Trajectory Causal Sequence Models (7 models · [`experiments/step3_tune_and_train.py`](../experiments/step3_tune_and_train.py) `--part dl`)

| # | `model_id` | Leaderboard Name | Frame | Model Architecture ([`src/deep_models.py`](../src/deep_models.py)) | Key Config ([`src/model_registry.py`](../src/model_registry.py)) | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| 26 | `resmlp_abs` | Residual-MLP (Absolute) | Absolute | `TabularResMLP` + `train_tabular_mlp` | `h=128, 2 blocks, drop=0.35, lr=1e-3` | 71.69% | 0.6336 |
| 27 | `resmlp_z3` | Residual-MLP (Z3-Equiv) | Z3-Equiv | `TabularResMLP` + `train_tabular_mlp` | `h=128, 2 blocks, drop=0.35, lr=1e-3` | 72.60% | 0.6174 |
| 28 | `causal_gru_abs` | **Causal-GRU (Absolute)** | Absolute | `CausalRNNModel` + `train_sequence_model` | `in=27, h=96, 2 layers, drop=0.25, lr=2e-3` | **72.07%** | **0.6242** |
| 29 | `causal_gru_z3` | Causal-GRU (Z3-Equiv) | Z3-Equiv | `CausalRNNModel` + `train_sequence_model` | `in=23, h=96, 2 layers, drop=0.25, lr=2e-3` | 71.27% | 0.6253 |
| 30 | `causal_lstm_z3` | Causal-LSTM (Z3-Equiv) | Z3-Equiv | `CausalRNNModel` + `train_sequence_model` | `in=23, h=96, 2 layers, drop=0.25, lr=2e-3` | 71.51% | 0.6282 |
| 31 | `causal_transformer_abs` | Causal-Transformer (Absolute) | Absolute | `CausalTransformerModel` + `train_sequence_model` | `in=27, d=64, 4 heads, 2 layers, ff=128` | 66.36% | 0.7318 |
| 32 | `causal_transformer_z3` | Causal-Transformer (Z3-Equiv) | Z3-Equiv | `CausalTransformerModel` + `train_sequence_model` | `in=23, d=64, 4 heads, 2 layers, ff=128` | 67.50% | 0.6963 |

### Group F — Multi-Family Ensembles & Online Adaptive Meta-Predictor (3 models)

| # | `model_id` | Leaderboard Name | Frame | Implementation | Optimization / Calibration | Ref Test Acc | Ref Test LL |
| :-: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| 33 | `ensemble_z3` | Multi-Family Ensemble (Z3) | Z3-Equiv | [`src/calibration.py`](../src/calibration.py) (`fit_simplex_ensemble`) | BFGS simplex weights on Val (6 Z₃ models) | 73.45% | 0.5968 |
| 34 | `ensemble_z3_tempcal` | **Multi-Family Ensemble (Z3+TempCal)** | Z3-Equiv | [`src/calibration.py`](../src/calibration.py) (`fit_temperature_scaling`) | Simplex ensemble + Val scalar temperature `T` | **73.45%** | **0.5963** |
| 35 | `fixed_share_meta` | **Fixed-Share Adaptive Meta (Ours)** | Z3+Online | [`src/innovation.py`](../src/innovation.py) (`run_fixed_share_meta_predictor`) | [`src/tuning.py`](../src/tuning.py) (`tune_fixed_share`: 5×3 Val grid) | **73.70%** | **0.5977** |

---

## Where Does Hyperparameter Tuning Happen?

All hyperparameter optimization lives in [`src/tuning.py`](../src/tuning.py) and is invoked in two modes:

1. **Audited fixed mode** (`--tuning-mode fixed`, used by `reproduce.py --mode main`): retrains every model from scratch using the audited parameters in [`configs/fixed_hyperparams.json`](../configs/fixed_hyperparams.json) — zero saved predictions are reused.
2. **Fresh search mode** (`--tuning-mode search`, used by `reproduce.py --mode full` or `train_model.py --mode search`): runs Optuna TPE and grid search from scratch strictly without touching the 37 held-out Test players, saving trial histories to `results/s3_*.csv`.
