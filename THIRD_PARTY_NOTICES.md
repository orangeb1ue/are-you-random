# Third-Party Notices & Data Attribution

This repository contains original research code, the local Python AI Arena source code, and sanitized aggregate summary statistics. Raw human experiment logs and third-party binary runtimes are **not redistributed** inside this repository and are fetched directly from their upstream sources on demand.

## 1. Upstream Human Behavior Datasets (Fetched via `scripts/download_data.py`)

1. **`hm_rps_public`** (`erik-brockbank/hm_rps_public`, pinned commit `77edd3a54741433e550a68bd5c9248086b05e676`)
   - Upstream repository software license: **MIT License** (`Copyright (c) 2019 Cognitive Tools Lab`).
   - Human trial data originally collected and published by Brockbank & Vul (2024), *Cognitive Psychology*, 151, 101654, and hosted in `hm_rps_public` with authors' permission (Cross et al., CCN 2025).
   - Please cite both papers when using these data.

2. **`rps-dyads`** (`erik-brockbank/rps-dyads`, pinned commit `a628d10631cd3d9bdcaf929d7ae97d0e1f60dbc3`)
   - Associated publication: Brockbank & Vul (2021), *Formalizing Opponent Modeling with the Rock, Paper, Scissors Game*, *Games*, 12(3), 70.
   - Upstream repository does not include a separate `LICENSE` file; therefore raw CSVs are never redistributed here and are fetched directly from upstream for local research reproduction only.

## 2. Optional Third-Party Computer Vision Runtime (Fetched on demand via `scripts/fetch_vision_assets.py`)

- **Google MediaPipe Tasks Vision (`@mediapipe/tasks-vision@0.10.14`)** and **MediaPipe Hand Landmarker (`hand_landmarker.task`)**
  - License: **Apache License 2.0** (`Copyright Google LLC`).
  - Only required if a local user explicitly opts into webcam hand-gesture recognition in the local Python Arena. Manual input (mouse, touch, keyboard `1/2/3`) does not require or load MediaPipe.

## 3. Core Open-Source Python Libraries

This project relies on standard open-source scientific libraries including NumPy, pandas, PyArrow, SciPy, scikit-learn, LightGBM, XGBoost, PyTorch, Optuna, SHAP, statsmodels, Matplotlib, Seaborn, and Flask under their respective open-source licenses.
