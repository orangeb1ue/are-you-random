"""Canonical Registry of all 35 Benchmark Models & Hyperparameter Specifications.

Provides a single, transparent, machine-readable index mapping every one of the 35
models reported in the study to:
  - its CLI slug (`model_id`) and canonical leaderboard name (`display_name`),
  - its model family and coordinate frame (Absolute vs Z3-Equivariant vs Online),
  - the exact source file & symbol defining the model architecture,
  - the exact tuning routine & hyperparameter configuration, and
  - the pipeline step that runs it.

Used directly by:
  - `experiments/step2_benchmark_baselines.py` (19 baseline & default ML models)
  - `experiments/step3_tune_and_train.py`      (15 tuned ML, deep sequence & ensemble models)
  - `experiments/step5_online_meta_and_xai.py` (1 online Fixed-Share meta-predictor)
  - `scripts/train_model.py`                   (inspect or run any single model interactively)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and source-code pointers for one of the 35 benchmark models."""

    model_id: str
    display_name: str
    family: str
    frame: str
    pipeline_step: str
    definition_source: str
    tuning_source: str
    hyperparam_key: str | None
    description: str


@dataclass(frozen=True)
class TunedTabularSpec:
    """Declarative specification for each of the 6 tuned traditional ML models."""

    model_id: str
    display_name: str
    frame: str
    is_z3: bool
    estimator_type: str  # "lr" | "rf" | "lgbm" | "xgb"
    hyperparam_key: str
    history_csv: str
    checkpoint_file: str | None
    trial_config_key: str | None
    default_trials: int
    seed_offset: int
    early_stopping_rounds: int | None


@dataclass(frozen=True)
class NeuralModelSpec:
    """Declarative specification for each of the 7 PyTorch deep models."""

    model_id: str
    display_name: str
    family: str
    frame: str
    is_z3: bool
    arch_type: str  # "resmlp" | "gru" | "lstm" | "transformer"
    history_key: str
    checkpoint_file: str | None
    seed_offset: int
    arch_kwargs: dict[str, Any]
    lr: float
    weight_decay: float


# ---------------------------------------------------------------------------
# Declarative specs consumed directly by Step 3 (eliminates 6x + 7x boilerplate)
# ---------------------------------------------------------------------------
TUNED_TABULAR_SPECS: tuple[TunedTabularSpec, ...] = (
    TunedTabularSpec(
        model_id="logreg_z3_tuned",
        display_name="LogisticRegression (Z3-Tuned)",
        frame="Z3-Equiv",
        is_z3=True,
        estimator_type="lr",
        hyperparam_key="LogisticRegression_Z3",
        history_csv="s3_tune_lr_z3.csv",
        checkpoint_file="lr_z3_tuned.joblib",
        trial_config_key="lr_c_grid_size",
        default_trials=9,
        seed_offset=0,
        early_stopping_rounds=None,
    ),
    TunedTabularSpec(
        model_id="rf_z3_tuned",
        display_name="RandomForest (Z3-Tuned)",
        frame="Z3-Equiv",
        is_z3=True,
        estimator_type="rf",
        hyperparam_key="RandomForest_Z3",
        history_csv="s3_tune_rf_z3.csv",
        checkpoint_file=None,
        trial_config_key="rf_grid_size",
        default_trials=12,
        seed_offset=0,
        early_stopping_rounds=None,
    ),
    TunedTabularSpec(
        model_id="lgbm_abs_tuned",
        display_name="LightGBM (Abs-Tuned)",
        frame="Absolute",
        is_z3=False,
        estimator_type="lgbm",
        hyperparam_key="LightGBM_Abs",
        history_csv="s3_optuna_lgbm_abs.csv",
        checkpoint_file="lgbm_abs_tuned.joblib",
        trial_config_key="optuna_trials_lgbm_abs",
        default_trials=20,
        seed_offset=0,
        early_stopping_rounds=40,
    ),
    TunedTabularSpec(
        model_id="lgbm_z3_tuned",
        display_name="LightGBM (Z3-Tuned)",
        frame="Z3-Equiv",
        is_z3=True,
        estimator_type="lgbm",
        hyperparam_key="LightGBM_Z3",
        history_csv="s3_optuna_lgbm_z3.csv",
        checkpoint_file="lgbm_z3_tuned.joblib",
        trial_config_key="optuna_trials_lgbm_z3",
        default_trials=30,
        seed_offset=1,
        early_stopping_rounds=40,
    ),
    TunedTabularSpec(
        model_id="xgb_abs_tuned",
        display_name="XGBoost (Abs-Tuned)",
        frame="Absolute",
        is_z3=False,
        estimator_type="xgb",
        hyperparam_key="XGBoost_Abs",
        history_csv="s3_optuna_xgb_abs.csv",
        checkpoint_file="xgb_abs_tuned.joblib",
        trial_config_key="optuna_trials_xgb_abs",
        default_trials=18,
        seed_offset=0,
        early_stopping_rounds=40,
    ),
    TunedTabularSpec(
        model_id="xgb_z3_tuned",
        display_name="XGBoost (Z3-Tuned)",
        frame="Z3-Equiv",
        is_z3=True,
        estimator_type="xgb",
        hyperparam_key="XGBoost_Z3",
        history_csv="s3_optuna_xgb_z3.csv",
        checkpoint_file="xgb_z3_tuned.joblib",
        trial_config_key="optuna_trials_xgb_z3",
        default_trials=18,
        seed_offset=2,
        early_stopping_rounds=40,
    ),
)

NEURAL_MODEL_SPECS: tuple[NeuralModelSpec, ...] = (
    NeuralModelSpec(
        model_id="resmlp_abs",
        display_name="Residual-MLP (Absolute)",
        family="Deep-Tabular",
        frame="Absolute",
        is_z3=False,
        arch_type="resmlp",
        history_key="ResidualMLP_Abs",
        checkpoint_file=None,
        seed_offset=0,
        arch_kwargs={"hidden_dim": 128, "n_blocks": 2, "dropout": 0.35},
        lr=1e-3,
        weight_decay=2e-2,
    ),
    NeuralModelSpec(
        model_id="resmlp_z3",
        display_name="Residual-MLP (Z3-Equiv)",
        family="Deep-Tabular",
        frame="Z3-Equiv",
        is_z3=True,
        arch_type="resmlp",
        history_key="ResidualMLP_Z3",
        checkpoint_file=None,
        seed_offset=3,
        arch_kwargs={"hidden_dim": 128, "n_blocks": 2, "dropout": 0.35},
        lr=1e-3,
        weight_decay=2e-2,
    ),
    NeuralModelSpec(
        model_id="causal_gru_abs",
        display_name="Causal-GRU (Absolute)",
        family="Deep-Sequence",
        frame="Absolute",
        is_z3=False,
        arch_type="gru",
        history_key="CausalGRU_Abs",
        checkpoint_file="causal_gru_abs.pt",
        seed_offset=0,
        arch_kwargs={"in_dim": 27, "hidden_dim": 96, "num_layers": 2, "dropout": 0.25, "rnn_type": "gru"},
        lr=2e-3,
        weight_decay=1e-2,
    ),
    NeuralModelSpec(
        model_id="causal_gru_z3",
        display_name="Causal-GRU (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        is_z3=True,
        arch_type="gru",
        history_key="CausalGRU_Z3",
        checkpoint_file="causal_gru_z3.pt",
        seed_offset=1,
        arch_kwargs={"in_dim": 23, "hidden_dim": 96, "num_layers": 2, "dropout": 0.25, "rnn_type": "gru"},
        lr=2e-3,
        weight_decay=1e-2,
    ),
    NeuralModelSpec(
        model_id="causal_lstm_z3",
        display_name="Causal-LSTM (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        is_z3=True,
        arch_type="lstm",
        history_key="CausalLSTM_Z3",
        checkpoint_file="causal_lstm_z3.pt",
        seed_offset=2,
        arch_kwargs={"in_dim": 23, "hidden_dim": 96, "num_layers": 2, "dropout": 0.25, "rnn_type": "lstm"},
        lr=2e-3,
        weight_decay=1e-2,
    ),
    NeuralModelSpec(
        model_id="causal_transformer_abs",
        display_name="Causal-Transformer (Absolute)",
        family="Deep-Sequence",
        frame="Absolute",
        is_z3=False,
        arch_type="transformer",
        history_key="CausalTransformer_Abs",
        checkpoint_file="causal_transformer_abs.pt",
        seed_offset=3,
        arch_kwargs={"in_dim": 27, "d_model": 64, "nhead": 4, "num_layers": 2, "dim_feedforward": 128, "dropout": 0.20},
        lr=2e-3,
        weight_decay=1e-2,
    ),
    NeuralModelSpec(
        model_id="causal_transformer_z3",
        display_name="Causal-Transformer (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        is_z3=True,
        arch_type="transformer",
        history_key="CausalTransformer_Z3",
        checkpoint_file="causal_transformer_z3.pt",
        seed_offset=4,
        arch_kwargs={"in_dim": 23, "d_model": 64, "nhead": 4, "num_layers": 2, "dim_feedforward": 128, "dropout": 0.20},
        lr=2e-3,
        weight_decay=1e-2,
    ),
)

ENSEMBLE_MEMBER_NAMES: tuple[str, ...] = (
    "LightGBM (Z3-Tuned)",
    "XGBoost (Z3-Tuned)",
    "Residual-MLP (Z3-Equiv)",
    "Causal-GRU (Z3-Equiv)",
    "Causal-LSTM (Z3-Equiv)",
    "Causal-Transformer (Z3-Equiv)",
)

Z3_DEFAULT_SUBSET: tuple[str, ...] = (
    "LogisticRegression (Default)",
    "RandomForest (Default)",
    "LightGBM (Default)",
    "XGBoost (Default)",
)


# ---------------------------------------------------------------------------
# Complete 35-Model Registry (19 Step-2 + 15 Step-3 + 1 Step-5 = 35 models)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    # --- Group A: Baselines, Markov Chains & Online Individual (9 models, Step 2) ---
    ModelSpec(
        model_id="uniform",
        display_name="Uniform Random",
        family="Baseline",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:UniformBaseline",
        tuning_source="Analytical exact expectation (1/3, ln 3)",
        hyperparam_key=None,
        description="Exact Nash-equilibrium uniform random benchmark (Acc=1/3, LL=ln 3).",
    ),
    ModelSpec(
        model_id="global_prior",
        display_name="Global Empirical Prior",
        family="Baseline",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:GlobalPriorBaseline",
        tuning_source="Fixed Dirichlet alpha=1.0",
        hyperparam_key=None,
        description="Population marginal Rock/Paper/Scissors frequencies fit on Train players.",
    ),
    ModelSpec(
        model_id="player_online_freq",
        display_name="Player Online Frequency",
        family="Baseline",
        frame="Online",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:PlayerOnlineFreqBaseline",
        tuning_source="Fixed Dirichlet alpha=1.0",
        hyperparam_key=None,
        description="Causal per-player expanding marginal move frequency (rounds 1..t-1).",
    ),
    ModelSpec(
        model_id="wsls_rule",
        display_name="WSLS Heuristic Rule",
        family="Baseline",
        frame="Z3-Rule",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:WSLSRuleBaseline",
        tuning_source="Fixed Dirichlet alpha=1.0",
        hyperparam_key=None,
        description="Population Win-Stay / Lose-Shift transition probabilities P(delta | prev_outcome).",
    ),
    ModelSpec(
        model_id="markov1_own",
        display_name="Markov-1 (Own)",
        family="Markov",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:PopulationMarkovChain",
        tuning_source="order=1, include_opp=False, alpha=1.0",
        hyperparam_key=None,
        description="First-order population Markov chain conditioned on own previous move.",
    ),
    ModelSpec(
        model_id="markov1_joint",
        display_name="Markov-1 (Joint Own+Opp)",
        family="Markov",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:PopulationMarkovChain",
        tuning_source="order=1, include_opp=True, alpha=1.0",
        hyperparam_key=None,
        description="First-order population Markov chain conditioned on (own_{t-1}, opp_{t-1}).",
    ),
    ModelSpec(
        model_id="markov2_joint",
        display_name="Markov-2 (Joint Own+Opp)",
        family="Markov",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:PopulationMarkovChain",
        tuning_source="order=2, include_opp=True, alpha=2.0",
        hyperparam_key=None,
        description="Second-order joint Markov chain capturing 2-step own+opponent transitions (+19.62 pp phase transition).",
    ),
    ModelSpec(
        model_id="vmm_z3",
        display_name="Variable-Order Markov (VMM-Z3)",
        family="Markov",
        frame="Z3-Equiv",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:VariableOrderMarkovModel",
        tuning_source="Fixed backoff alpha=2.0",
        hyperparam_key=None,
        description="Population Z3-relative variable-order Markov backoff model (orders 3->2->1->0).",
    ),
    ModelSpec(
        model_id="online_vmm",
        display_name="Online Individual VMM",
        family="Online-Only",
        frame="Online-Z3",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/baselines.py:OnlineIndividualVMM",
        tuning_source="Fixed alpha=1.5 (zero training split needed)",
        hyperparam_key=None,
        description="Purely online per-player Z3 variable-order Markov learner adapting within one match.",
    ),
    # --- Group B: Untuned Traditional ML — Absolute Frame (6 models, Step 2) ---
    ModelSpec(
        model_id="logreg_abs_default",
        display_name="LogisticRegression (Default)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (C=1.0, 252 abs features)",
        hyperparam_key=None,
        description="StandardScaler + Multinomial Logistic Regression on 252 absolute causal features.",
    ),
    ModelSpec(
        model_id="linear_svm_abs_default",
        display_name="LinearSVM-Calibrated (Default)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (C=0.5, sigmoid CalibratedClassifierCV)",
        hyperparam_key=None,
        description="Platt-calibrated LinearSVC on 252 absolute causal features.",
    ),
    ModelSpec(
        model_id="rbf_svm_abs_default",
        display_name="RBF-Kernel-SVM (Nystroem)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (Nystroem RBF gamma=0.01, 300 comps)",
        hyperparam_key=None,
        description="Nystroem RBF kernel approximation + Logistic Regression on 252 absolute features.",
    ),
    ModelSpec(
        model_id="rf_abs_default",
        display_name="RandomForest (Default)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (200 trees, depth=12, leaf=10)",
        hyperparam_key=None,
        description="Default Random Forest classifier on 252 absolute causal features.",
    ),
    ModelSpec(
        model_id="lgbm_abs_default",
        display_name="LightGBM (Default)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (300 trees, lr=0.05, leaves=31)",
        hyperparam_key=None,
        description="Default LightGBM multiclass GBDT on 252 absolute causal features.",
    ),
    ModelSpec(
        model_id="xgb_abs_default",
        display_name="XGBoost (Default)",
        family="Traditional-ML",
        frame="Absolute",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (300 trees, lr=0.05, depth=6)",
        hyperparam_key=None,
        description="Default XGBoost hist GBDT on 252 absolute causal features.",
    ),
    # --- Group C: Untuned Traditional ML — Z3-Equivariant Frame (4 models, Step 2) ---
    ModelSpec(
        model_id="logreg_z3_default",
        display_name="LogisticRegression (Z3-Equiv Default)",
        family="Traditional-ML",
        frame="Z3-Equiv",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (C=1.0, 243 Z3 features)",
        hyperparam_key=None,
        description="Default Logistic Regression predicting Z3 relative shift delta_t.",
    ),
    ModelSpec(
        model_id="rf_z3_default",
        display_name="RandomForest (Z3-Equiv Default)",
        family="Traditional-ML",
        frame="Z3-Equiv",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (200 trees, depth=12, 243 Z3 features)",
        hyperparam_key=None,
        description="Default Random Forest predicting Z3 relative shift delta_t.",
    ),
    ModelSpec(
        model_id="lgbm_z3_default",
        display_name="LightGBM (Z3-Equiv Default)",
        family="Traditional-ML",
        frame="Z3-Equiv",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (300 trees, lr=0.05, 243 Z3 features)",
        hyperparam_key=None,
        description="Default LightGBM predicting Z3 relative shift delta_t.",
    ),
    ModelSpec(
        model_id="xgb_z3_default",
        display_name="XGBoost (Z3-Equiv Default)",
        family="Traditional-ML",
        frame="Z3-Equiv",
        pipeline_step="step2_benchmark_baselines",
        definition_source="src/traditional_ml.py:make_default_traditional_models",
        tuning_source="Untuned default (300 trees, lr=0.05, 243 Z3 features)",
        hyperparam_key=None,
        description="Default XGBoost predicting Z3 relative shift delta_t.",
    ),
    # --- Group D: Tuned Traditional ML (6 models, Step 3a) ---
    ModelSpec(
        model_id="logreg_z3_tuned",
        display_name="LogisticRegression (Z3-Tuned)",
        family="Tuned-ML",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="sklearn.linear_model.LogisticRegression (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_logistic_regression (9-pt C grid, 3-fold Dev CV)",
        hyperparam_key="LogisticRegression_Z3",
        description="L2-tuned Multinomial Logistic Regression on 243 Z3 features.",
    ),
    ModelSpec(
        model_id="rf_z3_tuned",
        display_name="RandomForest (Z3-Tuned)",
        family="Tuned-ML",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="sklearn.ensemble.RandomForestClassifier (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_random_forest (12-pt grid, 3-fold Dev CV)",
        hyperparam_key="RandomForest_Z3",
        description="Grid-tuned Random Forest on 243 Z3 features.",
    ),
    ModelSpec(
        model_id="lgbm_abs_tuned",
        display_name="LightGBM (Abs-Tuned)",
        family="Tuned-ML",
        frame="Absolute",
        pipeline_step="step3_tune_and_train",
        definition_source="lightgbm.LGBMClassifier (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_lightgbm_optuna (Optuna TPE, 20 trials)",
        hyperparam_key="LightGBM_Abs",
        description="Optuna-tuned LightGBM with Val early stopping on 252 absolute features.",
    ),
    ModelSpec(
        model_id="lgbm_z3_tuned",
        display_name="LightGBM (Z3-Tuned)",
        family="Tuned-ML",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="lightgbm.LGBMClassifier (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_lightgbm_optuna (Optuna TPE, 30 trials)",
        hyperparam_key="LightGBM_Z3",
        description="Best single model: Optuna-tuned LightGBM on 243 Z3 equivariant features.",
    ),
    ModelSpec(
        model_id="xgb_abs_tuned",
        display_name="XGBoost (Abs-Tuned)",
        family="Tuned-ML",
        frame="Absolute",
        pipeline_step="step3_tune_and_train",
        definition_source="xgboost.XGBClassifier (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_xgboost_optuna (Optuna TPE, 18 trials)",
        hyperparam_key="XGBoost_Abs",
        description="Optuna-tuned XGBoost with Val early stopping on 252 absolute features.",
    ),
    ModelSpec(
        model_id="xgb_z3_tuned",
        display_name="XGBoost (Z3-Tuned)",
        family="Tuned-ML",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="xgboost.XGBClassifier (via step3_tune_and_train.py)",
        tuning_source="src/tuning.py:tune_xgboost_optuna (Optuna TPE, 18 trials)",
        hyperparam_key="XGBoost_Z3",
        description="Optuna-tuned XGBoost on 243 Z3 equivariant features (top single-model calibration).",
    ),
    # --- Group E: PyTorch Deep Tabular & Causal Sequence Models (7 models, Step 3b) ---
    ModelSpec(
        model_id="resmlp_abs",
        display_name="Residual-MLP (Absolute)",
        family="Deep-Tabular",
        frame="Absolute",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:TabularResMLP",
        tuning_source="src/deep_models.py:train_tabular_mlp (CosineAnnealing + Val ES)",
        hyperparam_key="ResidualMLP_Abs",
        description="2-block LayerNorm+SiLU Residual MLP on 252 absolute features.",
    ),
    ModelSpec(
        model_id="resmlp_z3",
        display_name="Residual-MLP (Z3-Equiv)",
        family="Deep-Tabular",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:TabularResMLP",
        tuning_source="src/deep_models.py:train_tabular_mlp (CosineAnnealing + Val ES)",
        hyperparam_key="ResidualMLP_Z3",
        description="2-block LayerNorm+SiLU Residual MLP on 243 Z3 equivariant features.",
    ),
    ModelSpec(
        model_id="causal_gru_abs",
        display_name="Causal-GRU (Absolute)",
        family="Deep-Sequence",
        frame="Absolute",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:CausalRNNModel",
        tuning_source="src/deep_models.py:train_sequence_model (2-layer h=96, CosineAnnealing + Val ES)",
        hyperparam_key="CausalGRU_Abs",
        description="End-to-end 300-round causal GRU over raw 27-d step inputs (zero hand-crafted features).",
    ),
    ModelSpec(
        model_id="causal_gru_z3",
        display_name="Causal-GRU (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:CausalRNNModel",
        tuning_source="src/deep_models.py:train_sequence_model (2-layer h=96, CosineAnnealing + Val ES)",
        hyperparam_key="CausalGRU_Z3",
        description="End-to-end 300-round causal GRU over 23-d Z3 relative step inputs.",
    ),
    ModelSpec(
        model_id="causal_lstm_z3",
        display_name="Causal-LSTM (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:CausalRNNModel",
        tuning_source="src/deep_models.py:train_sequence_model (2-layer h=96, CosineAnnealing + Val ES)",
        hyperparam_key="CausalLSTM_Z3",
        description="End-to-end 300-round causal LSTM over 23-d Z3 relative step inputs.",
    ),
    ModelSpec(
        model_id="causal_transformer_abs",
        display_name="Causal-Transformer (Absolute)",
        family="Deep-Sequence",
        frame="Absolute",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:CausalTransformerModel",
        tuning_source="src/deep_models.py:train_sequence_model (2-layer Pre-LN d=64, 4 heads + Val ES)",
        hyperparam_key="CausalTransformer_Abs",
        description="Causal self-attention Transformer over raw 27-d absolute step trajectories.",
    ),
    ModelSpec(
        model_id="causal_transformer_z3",
        display_name="Causal-Transformer (Z3-Equiv)",
        family="Deep-Sequence",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/deep_models.py:CausalTransformerModel",
        tuning_source="src/deep_models.py:train_sequence_model (2-layer Pre-LN d=64, 4 heads + Val ES)",
        hyperparam_key="CausalTransformer_Z3",
        description="Causal self-attention Transformer over 23-d Z3 relative step trajectories.",
    ),
    # --- Group F: Multi-Family Ensemble & Online Adaptive Meta (3 models, Step 3b & Step 5) ---
    ModelSpec(
        model_id="ensemble_z3",
        display_name="Multi-Family Ensemble (Z3)",
        family="Ensemble",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/calibration.py:fit_simplex_ensemble",
        tuning_source="Simplex BFGS log-loss weights on Val over 6 Z3 models",
        hyperparam_key="ensemble_weights",
        description="Val-optimized convex blend of LGBM, XGB, ResMLP, GRU, LSTM, and Transformer (Z3).",
    ),
    ModelSpec(
        model_id="ensemble_z3_tempcal",
        display_name="Multi-Family Ensemble (Z3+TempCal)",
        family="Ensemble",
        frame="Z3-Equiv",
        pipeline_step="step3_tune_and_train",
        definition_source="src/calibration.py:fit_temperature_scaling",
        tuning_source="Simplex ensemble + Val scalar temperature calibration",
        hyperparam_key="temperatures.ensemble",
        description="Primary probability-optimal model (73.45% Acc, 0.5963 LL, ECE 0.0059).",
    ),
    ModelSpec(
        model_id="fixed_share_meta",
        display_name="Fixed-Share Adaptive Meta (Ours)",
        family="Online-Meta",
        frame="Z3+Online",
        pipeline_step="step5_online_meta_and_xai",
        definition_source="src/innovation.py:run_fixed_share_meta_predictor",
        tuning_source="src/tuning.py:tune_fixed_share (Val grid over eta x share_alpha)",
        hyperparam_key="fixed_share_best_cfg",
        description="Herbster-Warmuth online meta-predictor blending 3 population + 2 online experts per round.",
    ),
)

assert len(MODEL_REGISTRY) == 35, f"Expected 35 benchmark models, got {len(MODEL_REGISTRY)}"
assert len({m.model_id for m in MODEL_REGISTRY}) == 35
assert len({m.display_name for m in MODEL_REGISTRY}) == 35

_BY_ID: dict[str, ModelSpec] = {m.model_id: m for m in MODEL_REGISTRY}
_BY_NAME: dict[str, ModelSpec] = {m.display_name: m for m in MODEL_REGISTRY}


def get_model_spec(identifier: str) -> ModelSpec:
    """Look up a ModelSpec by its CLI `model_id` or canonical `display_name`."""
    if identifier in _BY_ID:
        return _BY_ID[identifier]
    if identifier in _BY_NAME:
        return _BY_NAME[identifier]
    raise KeyError(
        f"Unknown model '{identifier}'. Run `python scripts/train_model.py --list` to see all 35 model IDs."
    )


def list_models(
    family: str | None = None,
    frame: str | None = None,
    pipeline_step: str | None = None,
) -> list[ModelSpec]:
    """Filter the 35 registered models by family, frame, or pipeline step."""
    out = list(MODEL_REGISTRY)
    if family:
        out = [m for m in out if m.family.lower() == family.lower()]
    if frame:
        out = [m for m in out if m.frame.lower() == frame.lower()]
    if pipeline_step:
        out = [m for m in out if m.pipeline_step.lower() == pipeline_step.lower()]
    return out


def resolve_neural_model_specs(cfg: dict[str, Any] | None = None) -> tuple[NeuralModelSpec, ...]:
    """Return NEURAL_MODEL_SPECS with live overrides from configs/experiment_config.yaml['neural_models']."""
    if not cfg or "neural_models" not in cfg:
        return NEURAL_MODEL_SPECS
    nm_cfg = cfg["neural_models"]
    resolved: list[NeuralModelSpec] = []
    for spec in NEURAL_MODEL_SPECS:
        section_key = (
            "resmlp"
            if spec.arch_type == "resmlp"
            else ("causal_transformer" if spec.arch_type == "transformer" else "causal_rnn")
        )
        ov = nm_cfg.get(section_key, {})
        arch_kwargs = dict(spec.arch_kwargs)
        for k in list(arch_kwargs.keys()):
            if k in ov:
                arch_kwargs[k] = type(arch_kwargs[k])(ov[k])
        resolved.append(
            NeuralModelSpec(
                model_id=spec.model_id,
                display_name=spec.display_name,
                family=spec.family,
                frame=spec.frame,
                is_z3=spec.is_z3,
                arch_type=spec.arch_type,
                history_key=spec.history_key,
                checkpoint_file=spec.checkpoint_file,
                seed_offset=spec.seed_offset,
                arch_kwargs=arch_kwargs,
                lr=float(ov.get("lr", spec.lr)),
                weight_decay=float(ov.get("weight_decay", spec.weight_decay)),
            )
        )
    return tuple(resolved)


def format_model_table_plain(models: list[ModelSpec] | None = None) -> str:
    """Format a compact plain-text table for terminal display."""
    rows = models if models is not None else list(MODEL_REGISTRY)
    lines = [
        f"{'#':>2}  {'model_id':<24} {'family':<14} {'frame':<10} {'pipeline_step':<26} {'tuning_source'}",
        "-" * 118,
    ]
    for idx, m in enumerate(rows, start=1):
        lines.append(
            f"{idx:>2}  {m.model_id:<24} {m.family:<14} {m.frame:<10} {m.pipeline_step:<26} {m.tuning_source}"
        )
    return "\n".join(lines)
