# Stacked-Ensemble Geomagnetic Storm Forecasting (OMNI & Aditya-L1)

Multi-horizon (**+6 h** and **+12 h**) machine-learning forecasting of the planetary **$K_p$** and equatorial ring-current **$Dst$ (SYM-H)** indices using 15 years of NASA OMNI near-Earth L1 data and ISRO's indigenous **Aditya-L1** magnetometer (MAG) stream.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Models](https://img.shields.io/badge/Models-XGB%20%7C%20LGB%20%7C%20CatBoost%20%7C%20HGB%20%7C%20ET-green.svg)](#architecture-overview)
[![Preprint DOI](https://img.shields.io/badge/DOI-10.22541%2Fessoar.15014471%2Fv1-orange.svg)](https://essopenarchive.org/doi/full/10.22541/essoar.15014471/v1)

---

## Overview

Geomagnetic storms driven by solar-wind transients disrupt GNSS/NavIC positioning, satellite drag, HF aviation communications, and power grids. This repository implements an operational, leakage-free forecasting pipeline built around two **strictly separated** forecasters to prevent temporal distribution shift and inter-instrument calibration bias:

- **Model A — OMNI (15-Year Baseline):** Trained on 2010–2024 NASA OMNI 1-min data and tested on the **Oct 2024 – Dec 2025 solar maximum**.
- **Model B — Aditya-L1-Native:** Trained and evaluated strictly within the **May 2024 – Dec 2025 Aditya-L1 era**, using ISRO's Aditya-L1 MAG L2 vectors as the primary IMF source.

For a full technical deep dive into the methodology, physics-informed feature design, conformal uncertainty, and ablation findings, see [docs/APPROACH_AND_ARCHITECTURE.md](docs/APPROACH_AND_ARCHITECTURE.md).

---

## Key Results (Solar-Maximum Hold-Out)

All evaluations use strict chronological splits (zero shuffling) and predict the operational future-window extreme ($\max K_p$ / $\min Dst$ over $(t, t+h]$), benchmarked against persistence:

### Model A — OMNI 15-Year (Test: Oct 2024 – Dec 2025)

| Target | Horizon | Corr. ($r$) | $R^2$ | MAE | Persistence $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$K_p$** | **+6 h** | **0.898** | **0.800** | **0.445** | 0.819 |
| **$K_p$** | **+12 h** | **0.878** | **0.769** | **0.460** | 0.732 |
| **$Dst$** | **+6 h** | **0.928** | **0.861** | **6.03 nT** | 0.871 |
| **$Dst$** | **+12 h** | **0.890** | **0.787** | **8.22 nT** | 0.770 |

### Model B — Aditya-L1-Native (Test: Aug – Dec 2025)

| Target | Horizon | Corr. ($r$) | $R^2$ | MAE | Persistence $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$K_p$** | **+6 h** | **0.866** | **0.740** | **0.503** | 0.828 |
| **$K_p$** | **+12 h** | **0.823** | **0.670** | **0.555** | 0.734 |
| **$Dst$** | **+6 h** | **0.910** | **0.806** | **7.17 nT** | 0.853 |
| **$Dst$** | **+12 h** | **0.827** | **0.672** | **8.29 nT** | 0.757 |

*(Values match Table II of [docs/paper.pdf](docs/paper.pdf), reporting the top-performing ensemble/model per target and horizon; full per-learner and Ridge-stack metrics are in [outputs/results/all_model_metrics.csv](outputs/results/all_model_metrics.csv) and `outputs/models*/baseline_results.json`.)*

- **Full-Cycle Walk-Forward CV (8 annual folds, 2017–2024/25):** $K_p$ +6h $r = 0.891 \pm 0.007$; $Dst$ +6h $r = 0.902 \pm 0.013$.
- **Calibrated 80% Uncertainty (Conformalized Quantile Regression):** Achieves $0.809$ / $0.802$ empirical test coverage on $Dst$ (+6h / +12h) and $0.770$ / $0.769$ on $K_p$.

---

## Architecture Overview

1. **Multi-Source Ingestion (`src/loaders/`):** Parses NASA OMNI 1-min HRO, GFZ Potsdam $K_p$/$A_p$/$F_{10.7}$, WDC Kyoto $Dst$, ISRO Aditya-L1 MAG L2, NOAA DSCOVR (`m1m`/`f1m`), and GOES-16 proton flux.
2. **Intra-Hour Extreme Preservation (`src/pipeline/merge_v2.py`):** Computes rectified southward coupling (`vBs`, `Ey`) at 1-min resolution before 1-h resampling, preserving `Bz_GSM_hmin`, `vBs_hmax`, `Vsw_hmax`, and standard deviations.
3. **Physics + Autoregressive Feature Engineering (`src/features/engineer.py`):** Combines lagged $K_p$/$Dst$ dynamics, solar-wind coupling (`vBs`, Newell, Borovsky, clock angle, $P_{dyn}$, $V_A$), Burton–McPherron integrated energy & exponential ring-current decay projections ($\tau \in \{7, 10\}\text{ h}$), and Russell–McPherron seasonal terms.
4. **Storm-Weighted Stacked Ensemble (`src/models/`):** Optuna-tuned **XGBoost**, **LightGBM**, **CatBoost**, **HistGradientBoosting**, and bagging **ExtraTrees** combined via a **non-negative Ridge meta-learner**.
5. **Evaluation & Explainability (`src/evaluation/`):** Expanding-window walk-forward CV, Conformalized Quantile Regression, and SHAP attribution.

---

## Project Structure

```text
├── build_omni.py               # Model A (OMNI 15-year) end-to-end training & evaluation
├── build_aditya_era.py         # Model B (Aditya-L1-native) end-to-end training & evaluation
├── run_pipeline.py             # Full pipeline (EDA, training, stacking, evaluation, SHAP XAI)
├── retrain_stack.py            # Retrain base models & fit Ridge stack on existing features
├── tune_and_train.py           # Feature regeneration, Optuna tuning, retraining & stacking
├── ablation_aditya.py          # Controlled ablation study isolating Aditya-L1 MAG impact
├── src/
│   ├── loaders/                # Source-specific parsers (OMNI, MAG, GFZ, Kyoto, DSCOVR, GOES)
│   ├── pipeline/               # Hourly master alignment & intra-hour extremes
│   ├── features/               # Physics-informed & autoregressive feature engineering
│   ├── dataset/                # Time-ordered splits, window targets & storm weighting
│   ├── models/                 # Optuna tuning, 5 base learners, Ridge stacking
│   └── evaluation/             # Metrics, walk-forward CV, CQR uncertainty, SHAP, EDA
├── docs/
│   ├── APPROACH_AND_ARCHITECTURE.md
│   └── paper.pdf
├── outputs/
│   ├── models/                 # Model A metrics JSONs & SHAP CSVs
│   ├── models_aditya/          # Model B metrics JSON
│   ├── results/                # Aggregated metrics, CV & CQR JSONs, storm reports
│   └── plots/                  # Benchmark & EDA figures
└── requirements.txt
```

*(Note: Raw/processed datasets in `data/` and large `.pkl` model binaries are excluded from version control and regenerated locally via the scripts below.)*

---

## Getting Started

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Placement

Download the source archives into `data/geostormgpt/`:
- **NASA OMNIWeb:** 1-min HRO (`2010–2025`)
- **GFZ Potsdam:** Definitive/nowcast $K_p$, $A_p$, $F_{10.7}$, sunspot number
- **WDC Kyoto:** Monthly final $Dst$ files (for `SYM-H` cross-validation)
- **ISRO PRADAN:** Aditya-L1 MAG Level-2 NetCDF files (`May 2024 – Dec 2025`)
- **NOAA DSCOVR & GOES-16:** `m1m`/`f1m` and SGPS NetCDF files (optional cross-validation/proton flux)

### 3. Training & Evaluation

```bash
# Train and evaluate Model A (OMNI 15-year forecaster)
python build_omni.py

# Train and evaluate Model B (Aditya-L1-native forecaster)
python build_aditya_era.py

# Run full evaluation suite, plots, and SHAP explainability
python run_pipeline.py

# Optional robustness & uncertainty checks
python -m src.evaluation.walk_forward
python -m src.evaluation.uncertainty
```

---

## Manuscript

- **Published Preprint (ESS Open Archive):** https://essopenarchive.org/doi/full/10.22541/essoar.15014471/v1
- **Local PDF Copy:** [docs/paper.pdf](docs/paper.pdf)
