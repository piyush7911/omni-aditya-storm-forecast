"""
Construct ML dataset from the feature-engineered hourly DataFrame.

Tree models only (XGBoost / LightGBM / CatBoost). Each sample = one hour of
features; autoregressive + rolling features already encode temporal history.

TARGETS are FUTURE-WINDOW aggregates (operationally meaningful):
  Kp_label  = max Kp over (t+1 .. t+h)   "will a storm occur in next h hours?"
  Dst_label = min Dst over (t+1 .. t+h)  "worst ring-current depression"
  Classification targets derived from those peaks.

Horizons: 6h and 12h only (beyond 12h is limited by absence of upstream
solar observations — the driving solar wind hasn't reached L1 yet).

Time-series split:
  Train: 2010-01-01 – 2024-06-30   (~14 years)
  Val:   2024-07-01 – 2024-09-30
  Test:  2024-10-01 – end
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
from sklearn.preprocessing import StandardScaler
import pickle

log = logging.getLogger(__name__)

HORIZONS  = [6, 12]
TRAIN_END = "2024-06-30"
VAL_END   = "2024-09-30"

REG_TARGETS = ["Kp_label", "Dst_label"]
CLF_TARGETS = ["G_class", "storm_binary", "risk_tier", "Dst_severity"]
ALL_TARGETS = REG_TARGETS + CLF_TARGETS

# Columns that must never be used as features (targets / raw label sources)
_EXCLUDE = set(ALL_TARGETS + ["Kp_gfz", "Dst_kyoto", "Kp_definitive"])


def _feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns
            if c not in _EXCLUDE
            and df[c].dtype in [np.float64, np.float32, np.int32, np.int64]]


def _gscale(kp):
    g = pd.Series(0, index=kp.index, dtype=int)
    g[kp >= 5] = 1; g[kp >= 6] = 2; g[kp >= 7] = 3; g[kp >= 8] = 4; g[kp >= 9] = 5
    return g


def _dst_sev(dst):
    s = pd.Series(0, index=dst.index, dtype=int)
    s[dst <= -30] = 1; s[dst <= -50] = 2; s[dst <= -100] = 3; s[dst <= -200] = 4
    return s


def _risk(kp):
    r = pd.Series(0, index=kp.index, dtype=int)
    r[kp >= 5] = 1; r[kp >= 7] = 2; r[kp >= 8] = 3
    return r


def _forward_max(s: pd.Series, h: int) -> pd.Series:
    """max over (t+1 .. t+h)."""
    return pd.concat([s.shift(-k) for k in range(1, h + 1)], axis=1).max(axis=1)


def _forward_min(s: pd.Series, h: int) -> pd.Series:
    """min over (t+1 .. t+h)."""
    return pd.concat([s.shift(-k) for k in range(1, h + 1)], axis=1).min(axis=1)


def _build_targets(split_df: pd.DataFrame) -> dict:
    """
    Build per-horizon operational future-window targets over (t+1 .. t+h]:
      - Kp_label: max Kp in the next h hours ("will a storm occur?")
      - Dst_label: min Dst in the next h hours ("worst ring-current depression")
      - Classification labels (G_class, storm_binary, risk_tier, Dst_severity)
        derived from those future-window extremes.
    """
    targets = {}
    kp  = split_df["Kp_label"]  if "Kp_label"  in split_df.columns else None
    dst = split_df["Dst_label"] if "Dst_label" in split_df.columns else None
    for h in HORIZONS:
        cols = {}
        if kp is not None:
            peak_kp  = _forward_max(kp, h)      # max over (t+1..t+h): "will a storm occur"
            cols["Kp_label"]    = peak_kp
            cols["G_class"]     = _gscale(peak_kp)
            cols["storm_binary"] = (peak_kp >= 5).astype(float)
            cols["risk_tier"]   = _risk(peak_kp)
        if dst is not None:
            cols["Dst_label"]    = _forward_min(dst, h)  # worst (most negative) Dst in window
            cols["Dst_severity"] = _dst_sev(_forward_min(dst, h))
        targets[h] = pd.DataFrame(cols, index=split_df.index)
    return targets


def build_baseline_splits(df: pd.DataFrame, out_dir: str,
                          train_end: str = None, val_end: str = None) -> dict:
    """Tree-model dataset: per-hour features + future-window targets, saved as parquet.
    train_end / val_end override the default split boundaries (for the Aditya-era model)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr_end = train_end or TRAIN_END
    va_end = val_end or VAL_END

    feat_cols = _feature_cols(df)
    log.info(f"Features: {len(feat_cols)} columns | split: train<={tr_end}, val<={va_end}")

    train = df[df.index <= tr_end]
    val   = df[(df.index > tr_end) & (df.index <= va_end)]
    test  = df[df.index > va_end]
    log.info(f"Rows — train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[feat_cols].fillna(0))
    val_scaled   = scaler.transform(val[feat_cols].fillna(0))
    test_scaled  = scaler.transform(test[feat_cols].fillna(0))

    y_train = _build_targets(train)
    y_val   = _build_targets(val)
    y_test  = _build_targets(test)

    pd.DataFrame(train_scaled, columns=feat_cols, index=train.index).to_parquet(out / "X_train.parquet")
    pd.DataFrame(val_scaled,   columns=feat_cols, index=val.index).to_parquet(out / "X_val.parquet")
    pd.DataFrame(test_scaled,  columns=feat_cols, index=test.index).to_parquet(out / "X_test.parquet")

    for h in HORIZONS:
        y_train[h].to_parquet(out / f"y_train_h{h}.parquet")
        y_val[h].to_parquet(out / f"y_val_h{h}.parquet")
        y_test[h].to_parquet(out / f"y_test_h{h}.parquet")

    with open(out / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    meta = {
        "feature_cols": feat_cols, "horizons": HORIZONS,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "type": "baseline",
    }
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    log.info("Baseline splits saved")
    return meta


def load_baseline_splits(out_dir: str) -> dict:
    out = Path(out_dir)
    with open(out / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    with open(out / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    splits = {
        "X_train": pd.read_parquet(out / "X_train.parquet").values,
        "X_val":   pd.read_parquet(out / "X_val.parquet").values,
        "X_test":  pd.read_parquet(out / "X_test.parquet").values,
        "y_train": {h: pd.read_parquet(out / f"y_train_h{h}.parquet") for h in HORIZONS},
        "y_val":   {h: pd.read_parquet(out / f"y_val_h{h}.parquet")   for h in HORIZONS},
        "y_test":  {h: pd.read_parquet(out / f"y_test_h{h}.parquet")  for h in HORIZONS},
        "feature_cols": meta["feature_cols"],
        "horizons": HORIZONS,
        "scaler": scaler,
        **meta,
    }
    splits["X_train_flat"] = splits["X_train"]
    splits["X_val_flat"]   = splits["X_val"]
    splits["X_test_flat"]  = splits["X_test"]
    return splits


def storm_sample_weights(kp_target: np.ndarray) -> np.ndarray:
    """Up-weight storm hours: model cares 10x more about G1+ and 5x about active times."""
    w = np.ones_like(kp_target, dtype=float)
    w += 9.0 * (kp_target >= 5)        # G1+ storms
    w += 4.0 * ((kp_target >= 4) & (kp_target < 5))  # elevated activity
    return w


def split_dataset(df: pd.DataFrame, out_dir: str) -> dict:
    build_baseline_splits(df, out_dir)
    return load_baseline_splits(out_dir)
