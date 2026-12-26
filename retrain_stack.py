#!/usr/bin/env python
"""
Retrain and Stack Pipeline (Model A — OMNI):
  Rebuild future-window splits -> retrain 5 base models (using tuned params) -> Ridge stack -> report.
"""
import sys, logging, json, math
from pathlib import Path
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("retrain_stack")

import pandas as pd
from src.features.engineer import engineer_features
from src.dataset.constructor import build_baseline_splits, load_baseline_splits
from src.models.baseline import train_baselines
from src.models.ensemble import build_stack

PROC = "data/processed"
MODELS = "outputs/models"

# Rebuild splits with future-window extreme targets
feats = pd.read_parquet(f"{PROC}/features_hourly_v2.parquet")
build_baseline_splits(feats, PROC)
splits = load_baseline_splits(PROC)

# Train (uses Optuna-tuned LGB params if best_lgb_params.json exists)
train_baselines(splits, MODELS)

# Learned stacking on top
build_stack(MODELS)

# ── Report ──
r = json.load(open(f"{MODELS}/baseline_results.json"))
print("\n" + "=" * 64)
print("  FINAL RESULTS — future-window target | test 2024-2025")
print("=" * 64)
for tag in ["Kp", "Dst"]:
    print(f"\n{tag}:")
    print(f"  {'model':<10} {'+6h R2':>8} {'+6h corr':>9} {'+12h R2':>9} {'+12h corr':>10}")
    for m in ["persist", "xgb", "lgb", "cat", "ens", "stack"]:
        r6 = r.get(f"{m}_h6_{tag}_R2"); r12 = r.get(f"{m}_h12_{tag}_R2")
        if r6 is None and r12 is None:
            continue
        c6 = math.sqrt(max(r6, 0)) if r6 is not None else float("nan")
        c12 = math.sqrt(max(r12, 0)) if r12 is not None else float("nan")
        print(f"  {m:<10} {r6 if r6 else float('nan'):>8.3f} {c6:>9.3f} "
              f"{r12 if r12 else float('nan'):>9.3f} {c12:>10.3f}")
print("=" * 64)
print("RETRAIN AND STACK DONE")
