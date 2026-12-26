#!/usr/bin/env python
"""
Optuna Hyperparameter Tuning, Retraining, and Ridge Stacking (Model A — OMNI):
  features (with Burton-McPherron) -> splits -> tune 6 configs -> retrain -> stack -> report
"""
import sys, logging, json, math
from pathlib import Path
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("tune_and_train.log", mode="w")])
log = logging.getLogger("tune_and_train")

import pandas as pd
from src.features.engineer import engineer_features
from src.dataset.constructor import build_baseline_splits, load_baseline_splits
from src.models.tune import tune_all
from src.models.baseline import train_baselines
from src.models.ensemble import build_stack

PROC, MODELS = "data/processed", "outputs/models"

log.info("STEP 1: regenerate features + splits")
master = pd.read_parquet(f"{PROC}/master_hourly_v2.parquet")
feats = engineer_features(master)
feats.to_parquet(f"{PROC}/features_hourly_v2.parquet")
log.info(f"Features: {feats.shape[1]} cols")
build_baseline_splits(feats, PROC)
splits = load_baseline_splits(PROC)

log.info("STEP 2: Optuna tuning (6 configs x 20 trials)")
tune_all(splits, MODELS, n_trials=20)

log.info("STEP 3: retrain with tuned params")
train_baselines(splits, MODELS)

log.info("STEP 4: stack")
build_stack(MODELS)

r = json.load(open(f"{MODELS}/baseline_results.json"))
print("\n" + "=" * 66)
print("  TUNE & TRAIN FINAL | max-window target | test 2024-2025")
print("=" * 66)
for tag in ["Kp", "Dst"]:
    for h in [6, 12]:
        best_c, best_m = 0, None
        for m in ["xgb", "lgb", "cat", "hgb", "et", "ens", "stack"]:
            c = r.get(f"{m}_h{h}_{tag}_CORR")
            if c and c > best_c:
                best_c, best_m = c, m
        pc = r.get(f"persist_h{h}_{tag}_CORR", float('nan'))
        mark = " <== 0.90+" if best_c >= 0.90 else ""
        print(f"  {tag} +{h:>2}h:  best={best_m:<5} corr={best_c:.4f}  (persist={pc:.3f}){mark}")
print("=" * 66)
print("TUNE AND TRAIN DONE")
