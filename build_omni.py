#!/usr/bin/env python
"""
Build the OMNI-only forecaster (no Aditya-L1 anywhere): master -> features ->
splits -> train 5-model stack (reusing tuned params) -> stack -> report.
"""
import sys, logging, json
from pathlib import Path
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler("build_omni.log", mode="w")])
log = logging.getLogger("omni")

import pandas as pd
from src.pipeline.merge_v2 import build_master_v2
from src.features.engineer import engineer_features
from src.dataset.constructor import build_baseline_splits, load_baseline_splits
from src.models.baseline import train_baselines
from src.models.ensemble import build_stack

PROC, MODELS = "data/processed", "outputs/models"

log.info("STEP 1: build OMNI-only master (include_aditya=False)")
master = build_master_v2("data/geostormgpt", f"{PROC}/master_hourly_v2.parquet", include_aditya=False)
log.info(f"Master: {master.shape}")

log.info("STEP 2: engineer features")
feats = engineer_features(master)
feats.to_parquet(f"{PROC}/features_hourly_v2.parquet")
log.info(f"Features: {feats.shape[1]} cols")

log.info("STEP 3: build splits")
build_baseline_splits(feats, PROC)
splits = load_baseline_splits(PROC)

log.info("STEP 4: train 5-model stack (reusing per-config tuned params)")
train_baselines(splits, MODELS)
build_stack(MODELS)

r = json.load(open(f"{MODELS}/baseline_results.json"))
print("\n" + "=" * 66)
print("  OMNI-ONLY FORECASTER | no Aditya-L1 | HARD test 2024-2025")
print("=" * 66)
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
print("=" * 66)
print("OMNI BUILD DONE")
