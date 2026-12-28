# are-you-random (Are You Really Random?)

**100 Rocks, 100 Papers, 100 Scissors—yet the next move can still be highly predictable.**  
*Strictly causal sequential machine learning, Mod-3 (Z₃) cyclic relative encoding, and a full-strength local Python human-vs-AI Arena for studying predictability and strategic adaptation in Rock-Paper-Scissors.*

[中文文档 (简体中文)](README.zh-CN.md) · [Core Results](#core-results-protocols-strictly-separated) · [Reproduce Research](#reproducing-the-research) · [Run Local Full Arena](#running-the-local-full-python-arena) · [MIT License](LICENSE)

[Download the Player A demo](https://github.com/orangeb1ue/are-you-random/releases/download/v1.0.1/player-a.html) and open `player-a.html` in your browser. Guess the 21st move in this offline, Chinese-language example. Live AI matches require the local Arena below.

![are-you-random Local Full Python AI Arena (English UI)](figures/arena_preview_en.png)

---

## Core Question & Two Project Components

Humans struggle to generate independent random sequences even when their marginal counts look nearly uniform (`1.525 / 1.585 bits` in human-vs-bot play; `1.565 bits` in human-vs-human play). Across two public behavioral datasets (**289 real humans, 86,552 valid moves**), this repository isolates how much predictability comes from marginal bias, sequential inertia, and strategic adaptation—combining a fully reproducible offline ML benchmark with a full-strength local Python interactive arena:

| Dimension | A. Offline Research Pipeline (`experiments/`) | B. Local Full Python AI Arena (`arena/`) |
| :--- | :--- | :--- |
| **Runtime** | Reproducible Python S1–S9 scripts (`src/`, `experiments/`, `scripts/`) | Local Flask server (`arena/server.py`, English & Chinese UI, keys `1/2/3` or optional webcam) |
| **Models** | 35 benchmark models: Markov, 243/252-d GBDTs, ResMLP, Causal-GRU/LSTM/Transformer, 6-model calibrated ensemble, Fixed-Share | 5 full pretrained models (LightGBM-Z₃, XGBoost-Z₃, ResMLP-Z₃, dual Causal-GRU) + live personal LightGBM fine-tuning + 6-expert Fixed-Share |
| **Data & Split** | Player-grouped `109 / 37 / 37` (`hm_rps_public`, 54,600 eval rounds) & dyad-grouped 53 pairs (`rps-dyads`, 31,669 rounds); scored `t >= 2` | Combined 289 humans (`82/18` player/dyad-grouped split); 5 interactive modes scored from Round 1 |
| **Scope** | Next-move prediction on recorded games | Classroom demo, direct duel, learn-then-fight, 6-model gauntlet, randomness checkup, optional WASM hand-gesture input |

> **Important boundary**: Offline replay accuracy (`73.45%` / `49.12%`) is NOT live adversarial win rate. Live humans counter-adapt when predicted, and expected-net-score decision making (`+1` win / `0` tie / `-1` loss) can rationally play a move that predicts accurately yet ties (e.g., at `P(R,P,S) = [24%, 37%, 39%]`, Scissors yields highest EV `+0.13` vs. Rock `+0.02`).

---

## Core Results (Protocols Strictly Separated)

All numbers below are synchronized directly from audited aggregate files under [`results/reference/`](results/reference/). Full 35-model tables, statistical tests, and methodology audits live in [`research/REPORT_zh.md`](research/REPORT_zh.md) and [`research/AUDIT_AND_REPRODUCIBILITY.md`](research/AUDIT_AND_REPRODUCIBILITY.md).

| Evaluation Protocol | Model / Control | Eval Rounds | Accuracy | Log Loss | Key Protocol Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Primary Test (37 unseen players) | Uniform Random (theoretical) | 11,033 | 33.33% | 1.0986 | Exact analytical expectation (ln 3) |
| Primary Test (37 unseen players) | Player Online Frequency | 11,033 | 38.14% | 1.0678 | Marginal personal move counts only |
| Primary Test (37 unseen players) | Simple Shift+1 Rule (post-hoc ref) | 11,033 | 44.59% | — | `4,920 / 11,033` (teaching reference; `295/299` on Val case Player A) |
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

## Installation & Quick Start

Python `>= 3.10` is recommended. Dependencies are cross-platform (Windows / Linux / macOS) and include `pyarrow` for Parquet I/O:

```bash
# Core research dependencies (GPU users may install CUDA PyTorch first)
pip install -r requirements.txt

# Or lightweight dependencies for the local Python Arena only
pip install -r requirements-arena.txt
```

---

## Reproducing the Research

Raw participant logs are never redistributed in this repository; `scripts/download_data.py` fetches exact pinned upstream commits (`hm_rps_public@77edd3a54741` and `rps-dyads@a628d10631cd`) and checks SHA-256 hashes (see [`data/README.md`](data/README.md)).

```bash
# 1. Smoke test (zero external data or weights needed, ~10 seconds)
python scripts/reproduce.py --mode smoke

# 2. Fetch pinned upstream datasets & verify SHA-256 checksums
python scripts/download_data.py

# 3. Baseline reproduction (S1 cleaning/splits/features + S2 19 baselines)
python scripts/reproduce.py --mode baseline

# 4. Main reproduction (S1-S3: retrains all tuned ML & PyTorch deep models from scratch
#    with audited fixed hyperparameters, re-fits Val ensemble & calibration, evaluates Test)
python scripts/reproduce.py --mode main
python scripts/verify_results.py --mode main

# 5. Full research reproduction (S1-S9 with fresh Optuna search, ablations, XAI, LOSO, controls, figures)
python scripts/reproduce.py --mode full --resume
python scripts/verify_results.py --mode full
```

`--resume` checks code, arguments, environment and output hashes. Switching from `main` to `full` can reuse compatible S1 and S2 runs. S3 runs a fresh search and downstream stages rerun. Search results can differ slightly from the reference table.

With both research and Arena dependencies installed, run the tests without datasets or weights.

```bash
python -m pip install pytest
python -m pytest -q
```

---

## Running the Local Full Python Arena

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
├── LICENSE                       # MIT License (Copyright (c) 2026 orangeblue)
├── CITATION.cff                  # Citation metadata
├── THIRD_PARTY_NOTICES.md        # Upstream data & third-party runtime attributions
├── pyproject.toml                # Installable package & optional dependency groups
├── configs/                      # Synchronized experiment config, pinned data manifest, fixed hyperparams
├── src/                          # Data cleaning, group splits, causal & Z3 features, models, metrics
├── experiments/                  # S1–S6, S9 scientific experiment scripts & integrity verification
├── scripts/                      # download_data.py, reproduce.py, verify_results.py, fetch_vision_assets.py
├── tests/                        # Research pipeline unit tests & Arena V6 acceptance tests
├── data/README.md                # Pinned commits, SHA-256 checksums, acquisition guide
├── results/reference/            # Sanitized aggregate reference tables (zero player UUIDs)
├── figures/                      # Rebuildable research figures (PNG & SVG) + live Arena previews (EN/ZH)
├── research/                     # Full report (ZH) and audit/reproducibility specification
├── arena/                        # Full local Flask RPS AI Arena (bilingual EN/ZH UI) & training pipeline
└── .github/workflows/ci.yml      # Automated CI test & smoke-check workflow
```

---

## Limitations, License & Data Attribution

- **Experimental incentives & sample**: Both upstream datasets come from UCSD SONA participants using an asymmetric `+3 / 0 / −1` payoff matrix (preserving the uniform Nash equilibrium but potentially increasing risk-taking). The 37-player held-out test set limits statistical power for tiny differences (`< 0.3 pp`).
- **License**: Released under the [MIT License](LICENSE) (`Copyright (c) 2026 orangeblue`).
- **Data credits**: Human-vs-bot data from Brockbank & Vul (2024, *Cognitive Psychology*) and Cross et al. (2025, *CCN*, `erik-brockbank/hm_rps_public`); human-vs-human data from Brockbank & Vul (2021, *Games*, `erik-brockbank/rps-dyads`). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`CITATION.cff`](CITATION.cff).
