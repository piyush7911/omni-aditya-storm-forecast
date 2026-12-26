#!/usr/bin/env python
"""
Full End-to-End Geomagnetic Storm Forecasting Pipeline (Model A — OMNI 15-Year)
15-year dataset (2010–2025) | GFZ Kp + OMNI SYM-H ground truth

Phases:
  1. Data Loading + Hourly Merge (with intra-hour extremes)
  2. Exploratory Data Analysis (EDA)
  3. Physics + Autoregressive Feature Engineering
  4. Chronological Train / Val / Test Dataset Construction
  5. 5-Model Training + Non-Negative Ridge Stacking
  6. Evaluation Metrics & Comparison Plots
  7. SHAP Explainability & Storm Reports

Usage: python run_pipeline.py
"""

import logging
import sys
import time
from pathlib import Path

ROOT        = Path(__file__).parent
DATA_DIR    = str(ROOT / "data" / "geostormgpt")
PROCESSED   = ROOT / "data" / "processed"
MODELS_DIR  = str(ROOT / "outputs" / "models")
PLOTS_DIR   = str(ROOT / "outputs" / "plots")
RESULTS_DIR = str(ROOT / "outputs" / "results")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "run_pipeline.log", mode="a"),
    ],
)
log = logging.getLogger("run_pipeline")
sys.path.insert(0, str(ROOT))

FEATURES_FILE = "features_hourly_v2.parquet"


def banner(phase: str, name: str):
    log.info("")
    log.info("=" * 70)
    log.info(f"  {phase}: {name}")
    log.info("=" * 70)


t0 = time.time()
import pandas as pd

# ── Phase 1: Master data ──────────────────────────────────────────────────────
banner("PHASE 1", "Data Loading + Merge")
master_path = PROCESSED / "master_hourly_v2.parquet"
if not master_path.exists():
    from src.pipeline.merge_v2 import build_master_v2
    master = build_master_v2(DATA_DIR, str(master_path))
else:
    master = pd.read_parquet(master_path)
    log.info(f"Master loaded: {len(master):,} rows")

# ── Phase 2: EDA ──────────────────────────────────────────────────────────────
banner("PHASE 2", "EDA")
try:
    from src.evaluation.eda import run_eda
    feats_for_eda = pd.read_parquet(PROCESSED / FEATURES_FILE) if (PROCESSED / FEATURES_FILE).exists() else master
    run_eda(master, feats_for_eda, PLOTS_DIR)
except Exception as e:
    log.warning(f"EDA: {e}")

# ── Phase 3: Feature Engineering ─────────────────────────────────────────────
banner("PHASE 3", "Feature Engineering")
feats_path = PROCESSED / FEATURES_FILE
if not feats_path.exists():
    from src.features.engineer import engineer_features
    features = engineer_features(master)
    features.to_parquet(feats_path)
else:
    features = pd.read_parquet(feats_path)
    log.info(f"Features loaded: {len(features):,} rows × {features.shape[1]} cols")

# ── Phase 4: Dataset Construction ────────────────────────────────────────────
banner("PHASE 4", "Dataset Construction (baseline parquet splits)")
from src.dataset.constructor import build_baseline_splits, load_baseline_splits

meta_path = PROCESSED / "meta.pkl"
if not meta_path.exists():
    build_baseline_splits(features, str(PROCESSED))
splits = load_baseline_splits(str(PROCESSED))
log.info(f"Train: {splits['X_train'].shape} | Val: {splits['X_val'].shape} | Test: {splits['X_test'].shape}")

# ── Phase 5: 5-Model Base Learners + Ridge Stacking ─────────────────────────
banner("PHASE 5", "Base Models + Ridge Stacking")
baseline_path = Path(MODELS_DIR) / "baseline_results.json"
if not baseline_path.exists():
    from src.models.baseline import train_baselines
    from src.models.ensemble import build_stack
    train_baselines(splits, MODELS_DIR)
    build_stack(MODELS_DIR)
else:
    log.info("Baseline results exist, skipping")

# ── Phase 6: Evaluation ───────────────────────────────────────────────────────
banner("PHASE 6", "Evaluation — Plots + Metrics Table")
from src.evaluation.metrics import run_full_evaluation
run_full_evaluation(MODELS_DIR, PLOTS_DIR, RESULTS_DIR)

# ── Phase 7: XAI ─────────────────────────────────────────────────────────────
banner("PHASE 7", "XAI — Feature Importance + Storm Reports")
try:
    from src.evaluation.xai import run_xai_pipeline
    run_xai_pipeline(splits, MODELS_DIR, PLOTS_DIR, RESULTS_DIR)
except Exception as e:
    log.warning(f"XAI: {e}")

elapsed = time.time() - t0
log.info("")
log.info("=" * 70)
log.info(f"  PIPELINE COMPLETE in {elapsed/60:.1f} minutes")
log.info(f"  Results saved under {ROOT}/outputs/")
log.info("=" * 70)
