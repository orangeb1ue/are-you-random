# Are You Really Random? Predicting Human Decisions in Rock-Paper-Scissors

[简体中文](README.zh-CN.md) · [Pipeline & Innovations](docs/PIPELINE.md) · [35-Model & Tuning Map](docs/MODELS.md) · [Research report (中文)](research/REPORT_zh.md) · [Full Results](#full-benchmark-results-protocols-strictly-separated) · [Reproduction](#reproducing-the-research) · [Local Arena](#running-the-local-full-python-arena)

## Study Overview

**Can a machine predict your next move in Rock-Paper-Scissors?**
Across **289 participants and 86,552 valid moves**, we investigate how personal preferences, sequential dependencies, and opponent strategies shape human predictability.

> **73.45% Human-vs-Bot Prediction** ｜ **38.54% Order-Shuffled Retrain Control** ｜ **49.12% Zero-Shot Human-vs-Human Transfer**

![Core Finding: Predictability across 7 bot complexity levels, Human-vs-Human zero-shot transfer, and the Rational Predictability Paradox (r = 0.792)](figures/fig06_rational_predictability_paradox.png)

### The Research Story at a Glance

| Experiment | Accuracy | What It Answers |
| :--- | ---: | :--- |
| Uniform random (theoretical) | **33.33%** | What does true randomness look like? |
| Player online frequency | **38.14%** | How much comes from marginal personal move bias alone? |
| Order-shuffled retrain (5× mean) | **38.54%** | How much signal remains once temporal order is destroyed? |
| 2nd-order joint Markov chain | **66.09%** | How much comes from short-range interactive history? |
| LightGBM-Z₃ (Optuna tuned) | **73.23%** | How much more do richer causal relative features capture? |
| Unseen bot strategy (7-fold LOSO) | **70.61%** | Does predictability generalize to never-seen opponent strategies? |
| Human-vs-Human zero-shot (53 dyads) | **49.12%** | Does a model trained only on bot games transfer to real humans? |

> **Interpreting accuracy** — Offline accuracy measures how often the model predicts the next move on recorded games. Live win rates also depend on how the bot responds and how the player adapts.

---

## Full Benchmark Results (Protocols Strictly Separated)

All numbers below are synchronized directly from audited aggregate files under [`results/reference/`](results/reference/). For the exact source file, tuning routine, and CLI ID of all 35 registered models, see **[`docs/MODELS.md`](docs/MODELS.md)** (backed by [`src/model_registry.py`](src/model_registry.py) and [`src/tuning.py`](src/tuning.py)). Full statistical tables and methodology audits live in [`research/REPORT_zh.md`](research/REPORT_zh.md) and [`research/AUDIT_AND_REPRODUCIBILITY.md`](research/AUDIT_AND_REPRODUCIBILITY.md).

| Evaluation Protocol | Model / Control | Eval Rounds | Accuracy | Log Loss | Key Protocol Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Primary Test (37 unseen players) | Uniform Random (theoretical) | 11,033 | 33.33% | 1.0986 | Exact analytical expectation (ln 3) |
| Primary Test (37 unseen players) | Player Online Frequency | 11,033 | 38.14% | 1.0678 | Marginal personal move counts only |
| Primary Test (37 unseen players) | Simple Shift+1 Rule (post-hoc ref) | 11,033 | 44.59% | — | `4,920 / 11,033` correct predictions |
| Primary Test (37 unseen players) | Markov-2 (Joint Own+Opp) | 11,033 | 66.09% | 0.7735 | `+19.62 pp` jump over Markov-1 (`46.47%`) |
| Primary Test (37 unseen players) | Causal-GRU (Absolute 27-d) | 11,033 | 72.07% | 0.6242 | Raw sequence only, zero hand-crafted features |
| Primary Test (37 unseen players) | LightGBM-Z₃ (Optuna Tuned) | 11,033 | 73.23% | 0.5996 | `8,079 / 11,033`, 243 causal relative features |
| Primary Test (37 unseen players) | **6-Model Calibrated Ensemble** | 11,033 | **73.45%** | **0.5963** | **Primary result**: `8,104 / 11,033`, `ECE 0.0174 → 0.0059` |
| Primary Test (37 unseen players) | Online Fixed-Share Meta (extension) | 11,033 | 73.70% | 0.5977 | `8,131 / 11,033`; paired test vs Ensemble `p = 0.707` (n.s.) |
| Order-Shuffled Retrain (5× mean) | LightGBM-Z₃ (same counts, shuffled) | 11,033 | 38.54% | 1.0633 | Same single model retrained from scratch; IID retrain = `33.61%` |
| Across players (183, 5 folds) | LightGBM-Z₃ (inner selection and stopping) | 54,600 | 71.16% | 0.6360 | Player-level 95% CI 68.78%–73.52%. Historical fixed-parameter estimate 71.25% |
| Unseen Bot Strategy (7-fold LOSO) | LightGBM-Z₃ (inner validation) | 54,600 | 70.61% | 0.6448 | 0.55 pp below the nested player estimate |
| Human-vs-Human Zero-Shot (53 dyads) | Player Online Frequency / Online VMM | 31,669 | 35.99% / 47.30% | 1.1007 / 1.0338 | External dataset `rps-dyads` (106 humans) |
| Human-vs-Human Zero-Shot (53 dyads) | **LightGBM-Z₃ (Zero-Shot)** | 31,669 | **49.12%** | **1.0068** | Trained only on bot data (`+13.13 pp` over personal frequency) |
| Human-vs-Human 5-Fold CV (53 dyads) | LightGBM-Z₃ (In-Domain CV) | 31,669 | 49.34% | 1.0078 | Separate dyad-grouped CV protocol (not claimed statistically equivalent) |

---

## Research and Arena protocols

| Dimension | Offline research (`experiments/`) | Local Arena (`arena/`) |
| :--- | :--- | :--- |
| **Runtime** | Modular `step1`–`step7` Python pipeline (`src/`, `experiments/`, `scripts/`) | Local Flask server (`arena/server.py`, English & Chinese UI, keys `1/2/3` or optional webcam) |
| **Models** | 35 registered models ([`docs/MODELS.md`](docs/MODELS.md)): Markov, 243/252-d GBDTs, ResMLP, Causal-GRU/LSTM/Transformer, calibrated ensemble & Fixed-Share | 5 full pretrained models (LightGBM-Z₃, XGBoost-Z₃, ResMLP-Z₃, dual Causal-GRU) + live personal LightGBM fine-tuning + 6-expert Fixed-Share |
| **Data & Split** | Player-grouped `109 / 37 / 37` (`hm_rps_public`, 54,600 eval rounds) & dyad-grouped 53 pairs (`rps-dyads`, 31,669 rounds); scored `t >= 2` | Combined 289 humans (`82/18` player/dyad-grouped split); 5 interactive modes scored from Round 1 |
| **Scope** | Next-move prediction on recorded games | Classroom demo, direct duel, learn-then-fight, 6-model gauntlet, randomness checkup, optional WASM hand-gesture input |

---

## Installation & Quick Start

Python `>= 3.10` is recommended. Dependencies are cross-platform (Windows / Linux / macOS) and include `pyarrow` for Parquet I/O:

```bash
# Core research dependencies (GPU users may install CUDA PyTorch first)
pip install -r requirements.txt

# Or lightweight dependencies for the local Python Arena only
pip install -r requirements-arena.txt
```

---

## Inspecting & Running Models (35-Model Registry)

You do **not** have to run the entire multi-stage pipeline to explore the models or Optuna tuning code. **All 35 models are indexed** in [`src/model_registry.py`](src/model_registry.py) and all tuning routines live in [`src/tuning.py`](src/tuning.py). Via [`scripts/train_model.py`](scripts/train_model.py), all **35 models can be inspected** (`--list` / `--info`), **32 base models run standalone**, and the **3 multi-model combinators** (2 ensembles + Fixed-Share meta-predictor) run through their pipeline stages (`step3` / `step5`):

```bash
# List all 35 models with their IDs, families, and tuning locations
python scripts/train_model.py --list
python scripts/train_model.py --list --family Tuned-ML

# Inspect source code pointers, audited hyperparameters, and reference metrics
python scripts/train_model.py --info lgbm_z3_tuned

# Run a standalone base model on processed real data (fixed hyperparams OR fresh Optuna search)
python scripts/train_model.py --model lgbm_z3_tuned --mode fixed
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 10

# Quick synthetic test without external data (a few seconds for baselines/trees; longer for CPU sequence models)
python scripts/train_model.py --model lgbm_z3_tuned --mode search --trials 3 --synthetic
python scripts/train_model.py --model causal_gru_z3 --synthetic --epochs 5
```

---

## Reproducing the Research

Raw participant logs are never redistributed in this repository; `scripts/download_data.py` fetches exact pinned upstream commits (`hm_rps_public@77edd3a54741` and `rps-dyads@a628d10631cd`) and checks SHA-256 hashes (see [`data/README.md`](data/README.md)).

```bash
# 1. Smoke test (zero external data or weights needed, ~10 seconds)
python scripts/reproduce.py --mode smoke

# 2. Fetch pinned upstream datasets & verify SHA-256 checksums
python scripts/download_data.py

# 3. Baseline reproduction (Step 1 cleaning/splits/features + Step 2 19 baselines)
python scripts/reproduce.py --mode baseline

# 4. Main reproduction (Steps 1–3: retrains all tuned ML & PyTorch deep models from scratch
#    with audited fixed hyperparameters, re-fits Val ensemble & calibration, evaluates Test)
python scripts/reproduce.py --mode main
python scripts/verify_results.py --mode main

# 5. Full research reproduction (Steps 1–7 with fresh Optuna search, ablations, XAI, LOSO, controls, figures)
python scripts/reproduce.py --mode full --resume
python scripts/verify_results.py --mode full
```

`--resume` checks code, arguments, environment and output hashes. Switching from `main` to `full` can reuse compatible Step 1 and Step 2 runs. Step 3 runs a fresh search and downstream steps rerun. Search results can differ slightly from the reference table.

With both research and Arena dependencies installed, run the tests without datasets or weights:

```bash
python -m pip install pytest
python -m pytest -q
```

---

## Running the Local Full Python Arena

![are-you-random Local Full Python AI Arena (English UI)](figures/arena_preview_en.png)

The Arena scores a win as +1, a tie as 0 and a loss as −1. If the predicted probabilities for Rock, Paper and Scissors are 24%, 37% and 39%, playing Scissors yields an expected net score of +0.13 compared with +0.02 for Rock.

Pretrained arena weights (`models/arena/`) are excluded from Git and trained cleanly from the pinned public datasets:

```bash
# 1. Fetch pinned public datasets (if not already done)
python scripts/download_data.py

# 2. Train all 5 full local arena models + cohort prior into models/arena/
python arena/train_arena_models.py

# 3. Verify arena unit & API tests
python tests/test_arena_v6.py

# 4. Start the local server (manual play via keys 1/2/3 or mouse requires NO camera)
python arena/server.py --host 127.0.0.1 --port 8765
# Open http://127.0.0.1:8765/?lang=en  (or ?mode=classroom&lang=en)
```

On Windows PowerShell you can also launch with `.\start_arena.ps1 -Port 8765`. Optional webcam hand-gesture recognition (Apache-2.0 MediaPipe WASM) is fetched only on demand via `python scripts/fetch_vision_assets.py`. For server-side detection, also run `python -m pip install ".[vision]"`. Keyboard and mouse play work without the vision packages.

Peeking marks the current round as revealed even if you turn Peek off or switch models before playing. Match outcomes include all rounds. Model rankings and blind scores include only unrevealed rounds.

---

## Repository Structure

```text
.
├── README.md                     # English entry point
├── README.zh-CN.md               # Chinese entry point
├── docs/
│   ├── PIPELINE.md               # End-to-end 7-step flow, YAML parameter console & Step 4–6 innovations
│   └── MODELS.md                 # Complete 35-model directory & hyperparameter tuning map
├── LICENSE                       # MIT License (Copyright (c) 2026 orangeblue)
├── CITATION.cff                  # Citation metadata
├── THIRD_PARTY_NOTICES.md        # Upstream data & third-party runtime attributions
├── pyproject.toml                # Installable package & optional dependency groups
├── configs/                      # Experiment config, pinned data manifest, audited fixed hyperparams
├── src/                          # Core library:
│   ├── data_loader.py            #   Dataset cleaning & RPS payoff rules
│   ├── splits.py                 #   Strict player-grouped & dyad-grouped splitting
│   ├── features.py               #   Strictly causal 252-d absolute & 243-d Z3 equivariant features
│   ├── baselines.py              #   9 analytical, Markov & online individual baselines
│   ├── traditional_ml.py         #   Default ML factories, tabular fitting & grouped CV
│   ├── deep_models.py            #   Residual-MLP, Causal-GRU/LSTM, Causal-Transformer
│   ├── innovation.py             #   Fixed-Share online meta-predictor, changepoints, info theory, clustering
│   ├── tuning.py                 #   ALL hyperparameter optimization (Grid + Optuna TPE + Fixed-Share)
│   ├── calibration.py            #   Temperature scaling & simplex ensembling (shared by research & Arena)
│   ├── model_registry.py         #   Canonical 35-model registry & declarative Step-3 specs
│   ├── dataset_io.py             #   Shared benchmark loading, split masks & evaluation formatting
│   └── metrics.py / viz_style.py #   Cluster bootstrap CIs, Holm tests & publication plot styling
├── experiments/                  # Clean 7-step reproducible research pipeline:
│   ├── step1_prepare_data.py             # Cleaning, splits, causal & Z3 features, EDA
│   ├── step2_benchmark_baselines.py      # 19 baseline, Markov & default ML models
│   ├── step3_tune_and_train.py           # 6 tuned ML + 7 PyTorch DL + 2 ensembles (15 models)
│   ├── step4_ablations_and_stats.py      # Controls, ablations, nested OOF, dyads, Holm tests
│   ├── step5_online_meta_and_xai.py      # Fixed-Share (#35), sample efficiency, Aha!, clusters, TreeSHAP
│   ├── step6_generalization_deepening.py # 7-fold LOSO, moderation, retrained controls, matched DiD
│   └── step7_plot_figures.py             # All 13 publication figures (--group core|deepening|all)
├── scripts/                      # train_model.py, download_data.py, reproduce.py, verify_results.py
├── tests/                        # Unit, registry/tuning, regression & Arena V6 acceptance tests
├── data/README.md                # Pinned commits, SHA-256 checksums, acquisition guide
├── results/reference/            # Sanitized aggregate reference tables (zero player UUIDs)
├── figures/                      # Rebuildable research figures (PNG & SVG) + live Arena previews
├── research/                     # Full report (ZH) and audit/reproducibility specification
├── arena/                        # Full local Flask RPS AI Arena (bilingual EN/ZH UI) & training pipeline
└── .github/workflows/ci.yml      # Automated CI test & smoke-check workflow
```

---

## Limitations, License & Data Attribution

- **Experimental incentives & sample**: Both upstream datasets come from UCSD SONA participants using an asymmetric `+3 / 0 / −1` payoff matrix (preserving the uniform Nash equilibrium but potentially increasing risk-taking). The 37-player held-out test set limits statistical power for tiny differences (`< 0.3 pp`).
- **License**: Released under the [MIT License](LICENSE) (`Copyright (c) 2026 orangeblue`).
- **Data credits**: Human-vs-bot data from Brockbank & Vul (2024, *Cognitive Psychology*) and Cross et al. (2025, *CCN*, `erik-brockbank/hm_rps_public`); human-vs-human data from Brockbank & Vul (2021, *Games*, `erik-brockbank/rps-dyads`). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`CITATION.cff`](CITATION.cff).
