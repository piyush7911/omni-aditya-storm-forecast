"""
Walk-forward (expanding-window) cross-validation — robustness check for the
OMNI forecaster across the FULL solar cycle (2017-2025).

This is reported ALONGSIDE the hard solar-max headline, not instead of it. Each
fold trains on all years up to Y-1 and tests on year(s) Y — strict, no leakage.
Reporting mean ± std across folds proves the ~0.90 result is not a lucky window.

Target: future-window peak (max Kp / min Dst over next h hours), matching the
production model. Representative model: LightGBM (strong, fast), storm-weighted.
"""

import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.dataset.constructor import _feature_cols, storm_sample_weights

log = logging.getLogger(__name__)

HORIZONS = [6, 12]
# Expanding-window folds: (test-start, test-end). Train = everything before test-start.
FOLDS = [
    ("2017-01-01", "2017-12-31"), ("2018-01-01", "2018-12-31"),
    ("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-12-31"),
    ("2021-01-01", "2021-12-31"), ("2022-01-01", "2022-12-31"),
    ("2023-01-01", "2023-12-31"), ("2024-10-01", "2025-12-31"),  # final = solar-max headline window
]
LGB = dict(n_estimators=700, max_depth=9, num_leaves=80, learning_rate=0.03,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
           min_child_samples=30, reg_lambda=1.0, verbose=-1, random_state=42)


def _fwd_max(s, h):
    return pd.concat([s.shift(-k) for k in range(1, h + 1)], axis=1).max(axis=1)


def _fwd_min(s, h):
    return pd.concat([s.shift(-k) for k in range(1, h + 1)], axis=1).min(axis=1)


def run_walk_forward(features_path: str, out_dir: str) -> dict:
    df = pd.read_parquet(features_path)
    feat = _feature_cols(df)
    log.info(f"Walk-forward CV | {len(feat)} features | {len(FOLDS)} folds")

    acc = {f"{t}_h{h}": {"corr": [], "rmse": [], "years": []}
           for t in ["Kp", "Dst"] for h in HORIZONS}

    for ts, te in FOLDS:
        tr = df[df.index < ts]
        test = df[(df.index >= ts) & (df.index <= te)]
        if len(tr) < 5000 or len(test) < 300:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(tr[feat].fillna(0))
        Xte = sc.transform(test[feat].fillna(0))

        for tag, src in [("Kp", "Kp_label"), ("Dst", "Dst_label")]:
            if src not in df.columns:
                continue
            for h in HORIZONS:
                ytr = (_fwd_max(tr[src], h) if tag == "Kp" else _fwd_min(tr[src], h)).values
                yte = (_fwd_max(test[src], h) if tag == "Kp" else _fwd_min(test[src], h)).values
                mtr, mte = ~np.isnan(ytr), ~np.isnan(yte)
                if mtr.sum() < 2000 or mte.sum() < 200:
                    continue
                w = (storm_sample_weights(ytr[mtr]) if tag == "Kp"
                     else 1.0 + np.clip(-ytr[mtr], 0, 300) / 30.0)
                m = lgb.LGBMRegressor(**LGB)
                m.fit(Xtr[mtr], ytr[mtr], sample_weight=w)
                p = m.predict(Xte)
                if tag == "Kp":
                    p = np.clip(p, 0, 9)
                yt, yp = yte[mte], p[mte]
                k = f"{tag}_h{h}"
                acc[k]["corr"].append(float(pearsonr(yt, yp)[0]))
                acc[k]["rmse"].append(float(np.sqrt(mean_squared_error(yt, yp))))
                acc[k]["years"].append(ts[:4])
        log.info(f"  fold test {ts[:7]}..{te[:7]} done (train n={mtr.sum():,})")

    summary = {}
    for k, v in acc.items():
        if v["corr"]:
            summary[k] = {
                "corr_mean": float(np.mean(v["corr"])), "corr_std": float(np.std(v["corr"])),
                "corr_min": float(np.min(v["corr"])), "corr_max": float(np.max(v["corr"])),
                "rmse_mean": float(np.mean(v["rmse"])),
                "per_fold": dict(zip(v["years"], [round(c, 3) for c in v["corr"]])),
            }

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "walk_forward_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("  WALK-FORWARD CROSS-VALIDATION (8 folds, 2017-2025, full solar cycle)")
    print("=" * 72)
    for tag in ["Kp", "Dst"]:
        for h in HORIZONS:
            k = f"{tag}_h{h}"
            if k in summary:
                s = summary[k]
                print(f"  {tag} +{h:>2}h:  corr = {s['corr_mean']:.3f} ± {s['corr_std']:.3f}"
                      f"   (range {s['corr_min']:.3f}–{s['corr_max']:.3f})   RMSE = {s['rmse_mean']:.3f}")
    print("=" * 72)
    print("  Per-fold Kp+6h:", summary.get("Kp_h6", {}).get("per_fold", {}))
    print("  Per-fold Dst+6h:", summary.get("Dst_h6", {}).get("per_fold", {}))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    root = Path(__file__).parent.parent.parent
    run_walk_forward(str(root / "data/processed/features_hourly_v2.parquet"),
                     str(root / "outputs/results"))
    print("WALK FORWARD DONE")
