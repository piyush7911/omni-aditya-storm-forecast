#!/usr/bin/env python
"""
Aditya-L1-NATIVE forecaster: train AND test within the Aditya era (2024-05 .. 2025-12),
with Aditya-L1 MAG as the primary IMF source. Because Aditya is present in both train
and test at the same rate, there is NO train/test distribution shift (the issue that
sank the blended 15-year model).

Outputs to outputs/models_aditya/ and data/processed_aditya/ so the OMNI-only
production model is untouched.

Split (time-ordered, within era):
  Train: 2024-05 .. 2025-05   (~13 months)
  Val:   2025-06 .. 2025-07
  Test:  2025-08 .. 2025-12   (solar maximum)
"""
import sys, logging, json
from pathlib import Path
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("build_aditya_era.log", mode="w")])
log = logging.getLogger("aditya_era")

import pandas as pd
from src.pipeline.merge_v2 import build_master_v2
from src.features.engineer import engineer_features
from src.dataset.constructor import build_baseline_splits, load_baseline_splits
from src.models.baseline import train_baselines
from src.models.ensemble import build_stack

PROC = "data/processed_aditya"
MODELS = "outputs/models_aditya"
ERA_START = "2024-05-09"
TRAIN_END = "2025-05-31"
VAL_END   = "2025-07-31"
Path(PROC).mkdir(parents=True, exist_ok=True)
Path(MODELS).mkdir(parents=True, exist_ok=True)

log.info("STEP 1: build master WITH Aditya-L1, restrict to Aditya era")
master = build_master_v2("data/geostormgpt", f"{PROC}/master.parquet", include_aditya=True)
master = master[master.index >= ERA_START]
log.info(f"Aditya-era master: {master.shape}  {master.index.min()} -> {master.index.max()}")
# Confirm Aditya present across the whole era (no shift)
bz_present = master["Bz"].notna() if "Bz" in master.columns else None
if bz_present is not None:
    tr = master[master.index <= TRAIN_END]; te = master[master.index > VAL_END]
    log.info(f"Aditya Bz present — train: {100*tr['Bz'].notna().mean():.0f}%  test: {100*te['Bz'].notna().mean():.0f}%")

log.info("STEP 2: engineer features")
feats = engineer_features(master)
feats.to_parquet(f"{PROC}/features.parquet")
log.info(f"Features: {feats.shape}")

log.info("STEP 3: build splits (Aditya-era dates)")
build_baseline_splits(feats, PROC, train_end=TRAIN_END, val_end=VAL_END)
splits = load_baseline_splits(PROC)

log.info("STEP 4: train 5-model stack + stack")
train_baselines(splits, MODELS)
build_stack(MODELS)

r = json.load(open(f"{MODELS}/baseline_results.json"))
print("\n" + "=" * 70)
print("  ADITYA-L1-NATIVE FORECASTER  | train+test within 2024-2025 era")
print("  (Aditya-L1 MAG is the primary IMF source; no distribution shift)")
print("=" * 70)
for tag in ["Kp", "Dst"]:
    for h in [6, 12]:
        best_c, best_m = 0, None
        for m in ["xgb", "lgb", "cat", "hgb", "et", "ens", "stack"]:
            c = r.get(f"{m}_h{h}_{tag}_CORR")
            if c and c > best_c:
                best_c, best_m = c, m
        r2 = r.get(f"{best_m}_h{h}_{tag}_R2"); mae = r.get(f"{best_m}_h{h}_{tag}_MAE")
        pc = r.get(f"persist_h{h}_{tag}_CORR", float('nan'))
        mark = "  <== 0.90+" if best_c >= 0.90 else ""
        print(f"  {tag} +{h:>2}h:  best={best_m:<5} corr={best_c:.4f}  R2={r2:.3f}  MAE={mae:.3f}  (persist={pc:.3f}){mark}")
print("=" * 70)
print("ADITYA-ERA DONE")
