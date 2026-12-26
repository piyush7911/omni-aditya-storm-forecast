#!/usr/bin/env python
"""
Aditya-L1 value-add ablation.

Question: on the 2024-2025 test period, does ISRO Aditya-L1's magnetic-field
measurement improve Kp/Dst forecasts over using NASA OMNI alone?

Two arms, identical pipeline & model (LightGBM, fixed params, storm-weighted),
evaluated on the SAME hard test window:
  WITH    : Bz_best sources from Aditya-L1 MAG (current setup)
  WITHOUT : Aditya-L1 columns dropped; Bz_best = OMNI Bz only

The delta in correlation / MAE is Aditya-L1's measurable contribution.
"""
import sys, logging
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
logging.basicConfig(level=logging.WARNING)

from src.features.engineer import engineer_features
from src.dataset.constructor import (build_baseline_splits, load_baseline_splits,
                                      storm_sample_weights)
import lightgbm as lgb
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

ADITYA_COLS = ["Bx", "By", "Bz", "Bx_gse", "By_gse", "Bz_gse", "B_mag_mag_al1"]
LGB = dict(n_estimators=700, max_depth=9, num_leaves=80, learning_rate=0.03,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
           min_child_samples=30, reg_lambda=1.0, verbose=-1, random_state=42)
HORIZONS = [6, 12]


def make_master(with_aditya: bool):
    m = pd.read_parquet("data/processed/master_hourly_v2.parquet")
    if with_aditya:
        return m
    # Drop Aditya-L1 columns and rebuild Bz_best from OMNI only
    m = m.drop(columns=[c for c in ADITYA_COLS if c in m.columns])
    if "Bz_OMNI" in m.columns:
        m["Bz_best"] = m["Bz_OMNI"]          # no Aditya → OMNI is the L1 Bz
    return m


def evaluate(with_aditya: bool, tmp_dir: str) -> dict:
    master = make_master(with_aditya)
    feats = engineer_features(master)
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    build_baseline_splits(feats, tmp_dir)
    s = load_baseline_splits(tmp_dir)

    out = {}
    for tag, target in [("Kp", "Kp_label"), ("Dst", "Dst_label")]:
        for h in HORIZONS:
            ytr = s["y_train"][h][target].values
            yte = s["y_test"][h][target].values
            mtr, mte = ~np.isnan(ytr), ~np.isnan(yte)
            w = (storm_sample_weights(ytr[mtr]) if tag == "Kp"
                 else 1.0 + np.clip(-ytr[mtr], 0, 300) / 30.0)
            m = lgb.LGBMRegressor(**LGB)
            m.fit(s["X_train"][mtr], ytr[mtr], sample_weight=w)
            p = m.predict(s["X_test"])
            if tag == "Kp":
                p = np.clip(p, 0, 9)
            yt, yp = yte[mte], p[mte]
            out[f"{tag}_h{h}"] = {
                "corr": float(pearsonr(yt, yp)[0]),
                "mae": float(mean_absolute_error(yt, yp)),
                "r2": float(r2_score(yt, yp)),
            }
    return out


print("Running WITHOUT Aditya-L1 ...")
without = evaluate(False, "data/processed/_ablation_without")
print("Running WITH Aditya-L1 ...")
with_a = evaluate(True, "data/processed/_ablation_with")

print("\n" + "=" * 72)
print("  ADITYA-L1 VALUE-ADD ABLATION  (LightGBM, hard test 2024-2025)")
print("=" * 72)
print(f"  {'target':<9} {'metric':<5} {'OMNI only':>10} {'+Aditya-L1':>11} {'Δ (gain)':>10}")
for key in ["Kp_h6", "Kp_h12", "Dst_h6", "Dst_h12"]:
    wo, wa = without[key], with_a[key]
    dc = wa["corr"] - wo["corr"]
    dm = wo["mae"] - wa["mae"]   # positive = Aditya reduces error
    print(f"  {key:<9} {'corr':<5} {wo['corr']:>10.4f} {wa['corr']:>11.4f} {dc:>+10.4f}")
    print(f"  {'':<9} {'MAE':<5} {wo['mae']:>10.4f} {wa['mae']:>11.4f} {dm:>+10.4f}")
print("=" * 72)
print("ABLATION DONE")
