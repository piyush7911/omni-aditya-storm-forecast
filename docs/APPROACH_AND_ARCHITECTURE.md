# Research Approach & System Architecture

> **Stacked-Ensemble Forecasting of Geomagnetic Storms Using OMNI and Aditya-L1 Data**

This document details the scientific motivation, data engineering pipeline, physics-informed feature design, model architecture, evaluation methodology, and empirical findings of the project.

---

## 1. Problem Formulation & Forecasting Objectives

Geomagnetic storms are large-scale disturbances of Earth's magnetosphere driven by solar-wind transients (interplanetary coronal mass ejections and corotating interaction regions). Accurate multi-hour lead forecasting is critical for satellite drag management, GNSS/NavIC positioning accuracy, power-grid geomagnetically induced current (GIC) mitigation, and HF aviation communications.

### 1.1 Targets and Lead Horizons

We forecast two standard, complementary geomagnetic indices at **+6 h** and **+12 h** lead times:

| Target | Physical Meaning | Operational Window Target (`t+1 .. t+h`) | Derived Operational Labels |
| :--- | :--- | :--- | :--- |
| **$K_p$ index** ($0$–$9$) | Global planetary geomagnetic disturbance index (3-hourly cadence) | $\max_{\tau \in [1, h]} K_p(t+\tau)$ (peak disturbance in next $h$ hours) | NOAA G-scale (`G_class` $0$–$5$), storm flag (`storm_binary` $K_p \ge 5$), infrastructure `risk_tier` ($0$–$3$) |
| **$Dst$ / SYM-H** ($\text{nT}$) | Equatorial ring-current intensity (negative values = stronger storm) | $\min_{\tau \in [1, h]} Dst(t+\tau)$ (deepest depression in next $h$ hours) | `Dst_severity` ($0$–$4$ at $-30, -50, -100, -200\text{ nT}$) |

**Why future-window extremes?** From an operational alerting perspective, knowing whether a storm will peak within $(t, t+h]$ is directly actionable and avoids penalizing minor phase-timing errors of $\pm 1\text{–}2\text{ h}$ in solar-wind arrival. Beyond $+12\text{ h}$, L1-only forecasting hits a physical observability boundary: at typical solar-wind speeds ($400\text{–}600\text{ km/s}$), plasma at L1 is only $30\text{–}60\text{ min}$ upstream of Earth's magnetopause, meaning the solar wind driving activity $>12\text{ h}$ out has not yet arrived at L1.

---

## 2. Dual-Model Design: Avoiding Distribution Shift

A central methodological finding of this research is that **folding Aditya-L1 MAG data directly into a 15-year OMNI dataset degrades forecast skill** (`src/pipeline/merge_v2.py`). Specifically:

1. **Temporal distribution shift:** Aditya-L1 MAG observations begin in May 2024, so a combined 2010–2025 feature set has Aditya-L1 absent across ~14 years of training and suddenly present at test time (2024–2025).
2. **Inter-instrument calibration offset:** Cross-comparison shows a ~0.9 nT offset between Aditya-L1 MAG and OMNI IMF measurements.

To preserve scientific rigor and isolate the value of each data stream without source mixing, we construct **two completely independent forecasters**:

- **Model A — OMNI (15-year baseline, `build_omni.py`):** Uses NASA OMNI 1-min HRO as the solar-wind and IMF backbone across **2010–2025** (`include_aditya=False`), outputting to `data/processed/` and `outputs/models/`.
- **Model B — Aditya-L1-Native (`build_aditya_era.py`):** Trains and tests strictly within the **Aditya-L1 era (May 2024 – Dec 2025)** (`include_aditya=True`), using ISRO's Aditya-L1 MAG as the primary IMF source across both train and test with zero distribution shift, outputting to `data/processed_aditya/` and `outputs/models_aditya/`.

---

## 3. End-to-End Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          1. MULTI-SOURCE INGESTION                           │
│                               (src/loaders/)                                 │
│  OMNI 1-min │ GFZ Kp/F10.7 │ Kyoto Dst │ Aditya-L1 MAG │ DSCOVR │ GOES-16   │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                 2. MASTER HOURLY ASSEMBLY & INTRA-HOUR EXTREMES              │
│                        (src/pipeline/merge_v2.py)                            │
│  • 1-min coupling precomputation (vBs_1m, Ey_1m) before 1-h resampling       │
│  • Preserves intra-hour spikes: Bz_GSM_hmin, vBs_hmax, Vsw_hmax, std devs    │
│  • Authoritative ground truth: GFZ Kp & OMNI SYM-H (cross-checked w/ Kyoto)  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   3. PHYSICS + AUTOREGRESSIVE FEATURE ENGINE                 │
│                        (src/features/engineer.py)                            │
│  1. Autoregressive Kp/Dst lags (1..48h), rolling stats, trends, accel        │
│  2. Coupling functions: vBs, Ey, Newell, Borovsky, Pdyn, Va, clock angle     │
│  3. Burton–McPherron integrated coupling & exponential decay priors (τ=7,10h)│
│  4. Solar cycle & seasonal: F10.7 (27d), Russell–McPherron equinox proximity │
│  5. Multi-scale backward rolling stats (3h, 6h, 12h, 24h) & rates of change  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│               4. STRICT TIME-ORDERED & STORM-WEIGHTED SPLITS                 │
│                        (src/dataset/constructor.py)                          │
│  • Chronological splits (zero shuffling / zero autocorrelation leakage)      │
│  • StandardScaler fit on training split only                                 │
│  • Storm sample weighting: Kp (10× for G1+, 5× for Kp>=4); Dst depth-scaled  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    5. DIVERSE 5-MODEL STACKED ENSEMBLE                       │
│               (src/models/tune.py, baseline.py, ensemble.py)                 │
│                                                                              │
│   ┌───────────┬───────────┬───────────┬──────────────────┬──────────────┐    │
│   │  XGBoost  │ LightGBM  │ CatBoost  │ HistGradientBoost│  ExtraTrees  │    │
│   │ (boosting)│ (Optuna)  │ (Optuna)  │    (boosting)    │  (bagging)   │    │
│   └─────┬─────┴─────┬─────┴─────┬─────┴────────┬─────────┴──────┬───────┘    │
│         └───────────┴───────────┴──────────────┴────────────────┘            │
│                                       │  validation predictions              │
│                                       ▼                                      │
│                  Non-Negative Ridge Meta-Learner (Stacking)                  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   6. VALIDATION, UNCERTAINTY & EXPLAINABILITY                │
│                         (src/evaluation/)                                    │
│  • Walk-forward expanding CV (8 folds, 2017–2025 full solar cycle)           │
│  • Conformalized Quantile Regression (CQR) calibrated 80% intervals          │
│  • XGBoost/SHAP feature attribution & storm-event verification               │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Data Sources & Ingestion (`src/loaders/`)

Each data source has a dedicated parser in `src/loaders/` handling instrument cadence, coordinate systems (GSM/GSE), fill-value masking, and quality flags:

| Loader | Source | Coverage | Key Variables & Processing |
| :--- | :--- | :--- | :--- |
| `omni_loader.py` | NASA SPDF OMNI 1-min HRO & OMNI2 | 2010–2025 | `Bz_GSM`, `By_GSM`, `Bx`, `Vsw`, `Density`, `SYM_H`, `AE`; fixed-column parse, fill-value masking |
| `gfz_kp_loader.py` | GFZ Potsdam | 1932–2026 | Official 3-hourly `Kp_gfz`, `Ap_gfz`, `F107`, `SN` expanded to hourly grid |
| `kyoto_dst_loader.py` | WDC for Geomagnetism, Kyoto | 2000–2020 | Monthly `dstYYMM` final Dst parsed for cross-validating `SYM_H` |
| `mag_loader.py` | ISRO Aditya-L1 MAG L2 (PRADAN) | May 2024–Dec 2025 | 10-s NetCDF IMF vectors (`Bx`, `By`, `Bz` GSM/GSE), quality-flag filtered, hourly resampled |
| `dscovr_loader.py` | NOAA DSCOVR (`m1m` + `f1m`) | 2024–2025 | Real-time L1 IMF and solar-wind plasma; gz-NetCDF decompression & quality filtering |
| `goes_loader.py` | NOAA GOES-16 SGPS | 2024 | Integral energetic proton flux averaged across telescopes, $\log_{10}$-transformed |

### Intra-Hour Extreme Preservation (`src/pipeline/merge_v2.py`)

Geomagnetic storms are often triggered by brief, intense southward turnings of IMF $B_z$ that hourly averaging smooths out. Before resampling OMNI 1-min data to the common 1-hour grid:
- Instantaneous coupling terms `vBs_1m` $= V_{sw} \cdot \max(-B_z, 0) \times 10^{-3}$ and `Ey_1m` $= -V_{sw} B_z \times 10^{-3}$ are computed at **native 1-minute resolution**.
- Aggregation retains both hourly means and intra-hour extremes: `Bz_GSM_hmin`, `Bz_GSM_hstd`, `Vsw_hmax`, `Vsw_hstd`, `Density_hmax`, `vBs_hmax`, `vBs_hstd`, `Ey_hmax`, and `Ey_hmin`.
- Short telemetry gaps are forward-filled up to 3 hours (`ffill(limit=3)`).
- Ground-truth labels use official **GFZ $K_p$** (`Kp_label`) and **OMNI `SYM_H`** (`Dst_label`, fallback to `Dst_kyoto`) because `SYM_H` provides uninterrupted 2010–2025 coverage.

---

## 5. Physics-Informed Feature Engineering (`src/features/engineer.py`)

The feature pipeline transforms the hourly master frame into **277 features for Model A** and **300 features for Model B** (which additionally includes Aditya-L1 vector components), spanning five leakage-free groups:

1. **Autoregressive Geomagnetic State (Primary Accuracy Driver):**
   - $K_p$ at current hour (`Kp_now`) and lags `[1, 3, 6, 9, 12, 24, 48]` hours; rolling max/mean/std over 6h, 12h, 24h; 3h/6h/12h trends; second-order acceleration (`Kp_accel_3h`, `Kp_accel_6h`); active storm indicator (`Kp >= 5`); interaction `Kp_x_vBs`.
   - $Dst$ (`SYM_H`) at current hour (`Dst_now`) and lags `[1, 3, 6, 12, 24]` hours; rolling min/mean; 3h/6h trends; acceleration; 6h recovery rate; clipped negative ring-current depression (`Dst_neg`).
2. **Solar-Wind–Magnetosphere Coupling Functions:**
   - Rectified southward electric field `vBs` ($V_{sw}\max(-B_z, 0)\times 10^{-3}$), merging field `Ey`, dynamic pressure $P_{dyn} = 1.67\times 10^{-6} n_p V_{sw}^2$, Alfvén speed $V_A = 21.8 B / \sqrt{n_p}$.
   - Transverse IMF $B_\perp = \sqrt{B_y^2 + B_z^2}$, IMF clock angle $\theta = \operatorname{atan2}(|B_y|, B_z)$, $\sin(\theta/2)$, **Newell** universal coupling ($V_{sw}^{4/3} B_T^{2/3} |\sin(\theta/2)|^{8/3}$), **Borovsky** reconnection coupling, and consecutive southward-$B_z$ duration (`Bz_south_hours`).
3. **Burton–McPherron Integrated Coupling & Decay Priors:**
   - Accumulated energy injection: rolling sums of `vBs` over 3h, 6h, 12h, 24h and `Newell` over 6h, 12h, plus `vBs_accel_3h`.
   - Ring-current exponential-decay projections:
     $$Dst_{\text{decay}}(t + \Delta t) = Dst(t) \cdot \exp(-\Delta t / \tau), \quad \Delta t \in \{6, 12\}\text{ h},\ \tau \in \{7, 10\}\text{ h}$$
     alongside a net injection-minus-decay tendency proxy (`Dst_BM_tendency`), encoding the physical relaxation law directly as a prior for $+12\text{ h}$ $Dst$ regression.
4. **Solar Cycle & Seasonal Modulation:**
   - $F_{10.7}$ current value, 27-day solar-rotation rolling mean, and 24h trend.
   - Cyclical day-of-year and UTC hour encodings, plus **Russell–McPherron equinox proximity** $\exp(-d_{\text{eq}}/30)$ peaking near days 80 and 264.
5. **Multi-Scale Rolling Statistics & Rates of Change:**
   - Backward-looking `mean`, `std`, `min`, and `max` over `[3h, 6h, 12h, 24h]` windows for key IMF and plasma drivers, plus 1h, 3h, and 6h finite differences.

---

## 6. Dataset Construction & Splitting (`src/dataset/constructor.py`)

To eliminate temporal data leakage from autocorrelated hourly observations, **all splits are strictly chronological (no random shuffling)**:

| Model | Train Window | Validation Window | Test Window |
| :--- | :--- | :--- | :--- |
| **Model A (OMNI 15-year)** | `2010-01-01` – `2024-06-30` | `2024-07-01` – `2024-09-30` | `2024-10-01` – `2025-12` (Solar Maximum) |
| **Model B (Aditya-L1-native)** | `2024-05-09` – `2025-05-31` | `2025-06-01` – `2025-07-31` | `2025-08-01` – `2025-12` (Solar Maximum) |

- **Leakage guards:** Raw target/ground-truth columns (`Kp_label`, `Dst_label`, `Kp_gfz`, `Dst_kyoto`, `Kp_definitive`, and derived classification labels) are stripped before feature matrix assembly; `StandardScaler` is fitted exclusively on `X_train`.
- **Storm-aware sample weighting:** Operational utility depends on capturing rare storms rather than minimizing error on quiet hours:
  - For $K_p$: `10×` weight for $K_p \ge 5$ (G1+ storms), `5×` for $4 \le K_p < 5$, `1×` for quiet hours.
  - For $Dst$: $w = 1 + \text{clip}(-Dst, 0, 300) / 30$.

---

## 7. Model Architecture & Stacking (`src/models/`)

Rather than relying on a single estimator or deep sequence model, we combine **algorithmic diversity** across five tree learners with a constrained linear meta-learner:

### 7.1 Base Learners (`src/models/baseline.py`)
1. **XGBoost (`xgb`)** — histogram gradient boosting (`max_depth=8`, `lr=0.03`, MAE loss, early stopping).
2. **LightGBM (`lgb`)** — leaf-wise gradient boosting, tuned per `(target, horizon)` via Optuna.
3. **CatBoost (`cat`)** — oblivious-tree gradient boosting (`MAE` loss), tuned for $Dst$ `+6h` and `+12h` via Optuna.
4. **HistGradientBoosting (`hgb`)** — scikit-learn histogram GBDT (`max_leaf_nodes=63`, internal early stopping).
5. **ExtraTrees (`et`)** — randomized bagging ensemble (`n_estimators=400`, `max_depth=24`, `max_features=0.5`), deliberately decorrelated from boosting to reduce variance in the stack.

### 7.2 Per-(Target, Horizon) Hyperparameter Optimization (`src/models/tune.py`)
Optuna searches 6 `(model, target, horizon)` configurations (`lgb` for $K_p$/$Dst$ at `+6h`/`+12h`; `cat` for $Dst$ at `+6h`/`+12h`), minimizing storm/depth-weighted MAE on the chronological validation split (`best_{model}_{target}_h{h}.json`).

### 7.3 Non-Negative Ridge Meta-Learner (`src/models/ensemble.py`)
Out-of-sample predictions from all five base learners on the validation window (`oof_predictions.pkl`) are passed to a constrained meta-learner:
$$\hat{y}_{\text{stack}} = \arg\min_{w \ge 0,\ b} \left\| y_{\text{val}} - (\hat{Y}_{\text{val}} w + b) \right\|_2^2 + \alpha \|w\|_2^2 \quad (\alpha = 1.0)$$
Enforcing $w \ge 0$ guarantees a physically sensible convex-like blend across diverse tree families. For $K_p$, final predictions are clipped to $[0, 9]$.

---

## 8. Validation, Uncertainty & Explainability (`src/evaluation/`)

### 8.1 Test-Set Performance (Solar Maximum Hold-Out)

All models are evaluated against a **Persistence Baseline** ($\hat{y}(t+h) = y(t)$) on the solar-maximum test sets:

**Model A — OMNI (15-year, Test: Oct 2024 – Dec 2025):**

| Target | Horizon | Corr. | $R^2$ | MAE | Persistence Corr. | Persistence $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$K_p$** | **+6 h** | **0.898** | **0.800** | **0.445** | 0.819 | 0.513 |
| **$K_p$** | **+12 h** | **0.878** | **0.769** | **0.460** | 0.732 | 0.101 |
| **$Dst$** | **+6 h** | **0.928** | **0.861** | **6.03 nT** | 0.871 | 0.702 |
| **$Dst$** | **+12 h** | **0.890** | **0.787** | **8.22 nT** | 0.770 | 0.459 |

**Model B — Aditya-L1-Native (2024–2025 Era, Test: Aug – Dec 2025):**

| Target | Horizon | Corr. | $R^2$ | MAE | Persistence Corr. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **$K_p$** | **+6 h** | **0.866** | **0.740** | **0.503** | 0.828 |
| **$K_p$** | **+12 h** | **0.823** | **0.670** | **0.555** | 0.734 |
| **$Dst$** | **+6 h** | **0.910** | **0.806** | **7.17 nT** | 0.853 |
| **$Dst$** | **+12 h** | **0.827** | **0.672** | **8.29 nT** | 0.757 |

*(Values match Table II of `docs/paper.pdf`, reporting the top-correlation model/ensemble per cell as selected by `build_omni.py` and `build_aditya_era.py`; complete per-model and Ridge-stack metrics are stored in `outputs/results/all_model_metrics.csv` and `outputs/models*/baseline_results.json`.)*

### 8.2 Walk-Forward Cross-Validation (`src/evaluation/walk_forward.py`)
Expanding-window CV across **8 annual folds (2017–2024/2025)** spanning solar minimum (2019–2020) through solar maximum (2023–2024) confirms cross-cycle stability (representative storm-weighted LightGBM):
- **$K_p$ +6h:** Corr $0.891 \pm 0.007$ (range $0.882\text{–}0.903$), RMSE $0.564$
- **$K_p$ +12h:** Corr $0.869 \pm 0.006$ (range $0.856\text{–}0.878$), RMSE $0.616$
- **$Dst$ +6h:** Corr $0.902 \pm 0.013$ (range $0.882\text{–}0.923$), RMSE $7.04\text{ nT}$
- **$Dst$ +12h:** Corr $0.855 \pm 0.014$ (range $0.835\text{–}0.880$), RMSE $9.07\text{ nT}$

### 8.3 Conformalized Quantile Regression (`src/evaluation/uncertainty.py`)
Distribution-free 80% prediction intervals are generated by training LightGBM quantile regressors ($q = 0.1, 0.9$) and calibrating residual non-conformity scores on the held-out validation split (`outputs/results/uncertainty_results.json`):
- **$Dst$ +6h:** Conformal PICP **0.809** (raw `0.707`), mean width `19.96 nT`
- **$Dst$ +12h:** Conformal PICP **0.802** (raw `0.674`), mean width `24.31 nT`
- **$K_p$ +6h:** Conformal PICP **0.770** (raw `0.759`), mean width `1.51`
- **$K_p$ +12h:** Conformal PICP **0.769** (raw `0.712`), mean width `1.60`

### 8.4 Explainability (`src/evaluation/xai.py`)
TreeSHAP and XGBoost gain attribution (`outputs/models/shap_importance_h6.csv`, `shap_importance_h12.csv`) verify physical consistency: autoregressive state (`Kp`, `Ap_gfz`, `Kp_now`, `Kp_storm_active`) combines with multi-hour IMF drivers (`Bz_24h_mean`, `Bperp_12h_min`, `clock_angle`, `Bperp_3h_std`) and ring-current decay priors.

---

## 9. Repository Layout & Reproducibility

```text
.
├── build_omni.py               # End-to-end Model A (OMNI 15-year) pipeline
├── build_aditya_era.py         # End-to-end Model B (Aditya-L1-native) pipeline
├── run_pipeline.py             # Full training, stacking, evaluation, and XAI runner
├── tune_and_train.py           # Feature regeneration, Optuna tuning, retraining & stacking
├── retrain_stack.py            # Rebuild splits, retrain base models & fit Ridge stack
├── ablation_aditya.py          # Controlled ablation isolating Aditya-L1 MAG gain
├── src/
│   ├── loaders/                # OMNI, GFZ Kp, Kyoto Dst, Aditya-L1 MAG, DSCOVR, GOES
│   ├── pipeline/merge_v2.py    # 1-min extreme preservation & hourly grid alignment
│   ├── features/engineer.py    # Autoregressive, coupling, Burton–McPherron & seasonal features
│   ├── dataset/constructor.py  # Chronological splits, future-window targets, storm weights
│   ├── models/                 # Optuna tuning, 5 base regressors, Ridge stacking
│   └── evaluation/             # Metrics, EDA, walk-forward CV, CQR uncertainty, SHAP XAI
├── outputs/
│   ├── models/                 # Model A metrics JSONs & SHAP CSVs
│   ├── models_aditya/          # Model B metrics JSON
│   ├── results/                # Combined metrics CSV, walk-forward & CQR JSONs, storm reports
│   └── plots/                  # Publication & EDA figures
└── docs/                       # Approach & architecture documentation + paper PDF
```

### Running the Pipelines

Place raw datasets (OMNI, GFZ Kp, Kyoto Dst, Aditya-L1 MAG, DSCOVR, GOES-16) under `data/geostormgpt/`, install dependencies from `requirements.txt`, and run:

```bash
# 1. Build & evaluate Model A (OMNI 15-year forecaster)
python build_omni.py

# 2. Build & evaluate Model B (Aditya-L1-native forecaster)
python build_aditya_era.py

# 3. Full evaluation, plots, and SHAP explainability
python run_pipeline.py
```
