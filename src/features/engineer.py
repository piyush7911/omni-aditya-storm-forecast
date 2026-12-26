"""
Feature engineering for GeoStormGPT — high-accuracy 6h/12h Kp & Dst forecasting.

Design principles (from operational space-weather forecasting practice):
  1. AUTOREGRESSIVE FEATURES (biggest win): current + lagged Kp/Dst. Geomagnetic
     indices are highly persistent — the single strongest predictor of Kp(t+6)
     is Kp(t). These are legitimate features (known at prediction time t).
  2. PHYSICS COUPLING: vBs, Borovsky, Newell, clock angle — solar-wind→magnetosphere
     energy-coupling functions cited throughout the literature.
  3. SOLAR CYCLE & SEASONAL: F10.7 (activity level), Russell-McPherron equinox effect.
  4. ROLLING STATISTICS: backward-looking windows of solar-wind drivers.

Targets (built in dataset/constructor.py): max Kp and min Dst over the FUTURE
window — operationally what matters (will a storm occur?), and more stable than
a single instantaneous value.
"""

import pandas as pd
import numpy as np
import logging

log = logging.getLogger(__name__)

# Kp lags in hours (Kp is 3-hourly, forward-filled to hourly)
KP_LAGS = [1, 3, 6, 9, 12, 24, 48]
DST_LAGS = [1, 3, 6, 12, 24]


def kp_to_gscale(kp: pd.Series) -> pd.Series:
    """Map Kp value to NOAA G-scale integer (0=quiet, 1-5=G1-G5)."""
    g = pd.Series(0, index=kp.index, dtype=int)
    g[kp >= 5] = 1
    g[kp >= 6] = 2
    g[kp >= 7] = 3
    g[kp >= 8] = 4
    g[kp >= 9] = 5
    return g


def dst_severity(dst: pd.Series) -> pd.Series:
    """Map Dst to severity integer (0=quiet .. 4=super storm)."""
    s = pd.Series(0, index=dst.index, dtype=int)
    s[dst <= -30] = 1
    s[dst <= -50] = 2
    s[dst <= -100] = 3
    s[dst <= -200] = 4
    return s


def _pick(df: pd.DataFrame, *candidates: str) -> pd.Series | None:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return None


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Input: hourly master DataFrame. Output: feature-rich DataFrame + targets."""
    out = df.copy()

    bz = _pick(out, "Bz_best", "Bz", "Bz_OMNI", "Bz_GSM")
    by = _pick(out, "By_best", "By", "By_GSM", "By_GSE")
    vsw = _pick(out, "Vsw_best", "Vsw")
    density = _pick(out, "Density", "Density_dscovr")
    b_mag = _pick(out, "B_mag", "B_magnitude", "Bt_dscovr")
    kp = _pick(out, "Kp_label", "Kp_gfz", "Kp")
    # SYM-H first: it is the 1-min Dst-equivalent and covers all years (2010-2025).
    # Kyoto Dst (authoritative but only 2000-2020) is used for cross-validation, not as the target.
    dst = _pick(out, "SYM_H", "Dst_label", "Dst_kyoto", "Dst")
    f107 = _pick(out, "F107")

    # ════════════════════════════════════════════════════════════════
    # 1. AUTOREGRESSIVE FEATURES — current & lagged Kp/Dst (THE big win)
    # ════════════════════════════════════════════════════════════════
    if kp is not None:
        out["Kp_now"] = kp
        for lag in KP_LAGS:
            out[f"Kp_lag_{lag}h"] = kp.shift(lag)
        # Backward-looking rolling stats (known at time t)
        out["Kp_roll_max_6h"]  = kp.rolling(6,  min_periods=1).max()
        out["Kp_roll_max_12h"] = kp.rolling(12, min_periods=1).max()
        out["Kp_roll_max_24h"] = kp.rolling(24, min_periods=1).max()
        out["Kp_roll_mean_6h"]  = kp.rolling(6,  min_periods=1).mean()
        out["Kp_roll_mean_12h"] = kp.rolling(12, min_periods=1).mean()
        out["Kp_roll_mean_24h"] = kp.rolling(24, min_periods=1).mean()
        out["Kp_roll_std_12h"]  = kp.rolling(12, min_periods=1).std()
        # Trend: rising vs falling storm
        out["Kp_trend_3h"]  = kp - kp.shift(3)
        out["Kp_trend_6h"]  = kp - kp.shift(6)
        out["Kp_trend_12h"] = kp - kp.shift(12)
        # Hours since last storm onset (Kp >= 5)
        storm = (kp >= 5).astype(int)
        out["Kp_storm_active"] = storm

    if dst is not None:
        out["Dst_now"] = dst
        for lag in DST_LAGS:
            out[f"Dst_lag_{lag}h"] = dst.shift(lag)
        out["Dst_roll_min_6h"]  = dst.rolling(6,  min_periods=1).min()
        out["Dst_roll_min_12h"] = dst.rolling(12, min_periods=1).min()
        out["Dst_roll_min_24h"] = dst.rolling(24, min_periods=1).min()
        out["Dst_roll_mean_12h"] = dst.rolling(12, min_periods=1).mean()
        out["Dst_trend_3h"] = dst - dst.shift(3)
        out["Dst_trend_6h"] = dst - dst.shift(6)
        # Ring-current energy proxy: cumulative depression while in storm
        out["Dst_neg"] = dst.clip(upper=0)

    # ════════════════════════════════════════════════════════════════
    # 2. PHYSICS COUPLING FUNCTIONS
    # ════════════════════════════════════════════════════════════════
    if bz is not None and vsw is not None:
        # vBs — rectified southward electric field (most important coupling term)
        bs = (-bz).clip(lower=0)            # southward component magnitude
        out["vBs"] = vsw * bs * 1e-3         # mV/m
        # Standard merging electric field Ey
        out["Ey"] = -vsw * bz * 1e-3

    if density is not None and vsw is not None:
        out["Pdyn"] = 1.67e-6 * density * vsw**2   # dynamic pressure, nPa

    if b_mag is not None and density is not None:
        out["Va"] = 21.8 * b_mag / np.sqrt(density.clip(lower=0.01))

    if bz is not None and by is not None:
        bperp = np.sqrt(by**2 + bz**2)
        out["Bperp"] = bperp
        # IMF clock angle (rad): 0 = northward, pi = southward
        out["clock_angle"] = np.arctan2(by.abs(), bz)
        out["sin_half_clock"] = np.sin(out["clock_angle"] / 2)

        if vsw is not None and b_mag is not None:
            bt = b_mag.clip(lower=1e-3)
            theta = np.arctan2(bperp, bz)
            # Newell universal coupling function
            out["Newell"] = vsw**(4/3) * bt**(2/3) * np.sin(theta / 2).abs()**(8/3)
            # Borovsky coupling function (reconnection-rate based)
            out["Borovsky"] = vsw * bperp / (1.0 + (bt / bperp.clip(lower=1e-3)))

    # ── Southward Bz duration ──
    if bz is not None:
        out["Bz_south"] = (bz < 0).astype(float)
        grp = (out["Bz_south"] != out["Bz_south"].shift()).cumsum()
        out["Bz_south_hours"] = out.groupby(grp)["Bz_south"].cumsum()

    # ════════════════════════════════════════════════════════════════
    # 2b. INTEGRATED COUPLING (Burton-McPherron physics: storms are driven
    #     by ACCUMULATED energy input, not the instantaneous value)
    # ════════════════════════════════════════════════════════════════
    if "vBs" in out.columns:
        # Cumulative southward-electric-field injection over recent windows
        out["vBs_int_3h"]  = out["vBs"].rolling(3,  min_periods=1).sum()
        out["vBs_int_6h"]  = out["vBs"].rolling(6,  min_periods=1).sum()
        out["vBs_int_12h"] = out["vBs"].rolling(12, min_periods=1).sum()
        out["vBs_int_24h"] = out["vBs"].rolling(24, min_periods=1).sum()
        # Acceleration of energy input (storm onset is a sharp rise)
        out["vBs_accel_3h"] = out["vBs"] - 2 * out["vBs"].shift(3) + out["vBs"].shift(6)
    if "Newell" in out.columns:
        out["Newell_int_6h"]  = out["Newell"].rolling(6,  min_periods=1).sum()
        out["Newell_int_12h"] = out["Newell"].rolling(12, min_periods=1).sum()
    # Kp acceleration (2nd derivative — captures storm onset vs recovery)
    if kp is not None:
        out["Kp_accel_3h"] = kp - 2 * kp.shift(3) + kp.shift(6)
        out["Kp_accel_6h"] = kp - 2 * kp.shift(6) + kp.shift(12)
        # Coupling × current-state interaction
        if "vBs" in out.columns:
            out["Kp_x_vBs"] = out["Kp_now"] * out["vBs"]
    # SYM-H / Dst dynamics (acceleration captures sudden commencement)
    if dst is not None:
        out["Dst_accel_3h"] = dst - 2 * dst.shift(3) + dst.shift(6)
        out["Dst_accel_6h"] = dst - 2 * dst.shift(6) + dst.shift(12)
        out["Dst_recovery_rate"] = (dst - dst.shift(1)).rolling(6, min_periods=1).mean()

        # Burton-McPherron projection: if no new driving, Dst decays exponentially
        # toward quiet (~0) with ring-current decay time tau. Project current Dst
        # forward 6h and 12h — a strong physics prior for the regressors.
        for tau in (7.0, 10.0):                       # two plausible decay times (hours)
            out[f"Dst_decay6_tau{int(tau)}"]  = dst * np.exp(-6.0 / tau)
            out[f"Dst_decay12_tau{int(tau)}"] = dst * np.exp(-12.0 / tau)
        # Add the injection term Q(vBs) integrated over the forecast window proxy
        if "vBs" in out.columns:
            # recent net injection minus decay — proxy for near-future Dst tendency
            out["Dst_BM_tendency"] = -out["vBs"].rolling(6, min_periods=1).mean() * 6.0 \
                                      - dst / 8.0

    # ════════════════════════════════════════════════════════════════
    # 3. SOLAR CYCLE & SEASONAL (Russell-McPherron)
    # ════════════════════════════════════════════════════════════════
    if f107 is not None:
        out["F107_now"] = f107
        out["F107_roll_mean_27d"] = f107.rolling(27 * 24, min_periods=24).mean()  # solar rotation
        out["F107_trend_24h"] = f107 - f107.shift(24)

    doy = out.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["hour_sin"] = np.sin(2 * np.pi * out.index.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out.index.hour / 24)
    # Russell-McPherron: storm coupling peaks near equinoxes (day 80 & 264)
    days_from_mar_eq = np.minimum(np.abs(doy - 80), 365 - np.abs(doy - 80))
    days_from_sep_eq = np.minimum(np.abs(doy - 264), 365 - np.abs(doy - 264))
    out["equinox_proximity"] = np.exp(-np.minimum(days_from_mar_eq, days_from_sep_eq) / 30.0)

    # ════════════════════════════════════════════════════════════════
    # 4. ROLLING STATISTICS of solar-wind drivers (backward-looking)
    # ════════════════════════════════════════════════════════════════
    windows = {"3h": 3, "6h": 6, "12h": 12, "24h": 24}
    roll_cols = [c for c in ["Bz_best", "Bz", "Vsw_best", "Vsw", "Density",
                             "vBs", "Ey", "Pdyn", "B_mag", "Newell", "Bperp"]
                 if c in out.columns]
    new_cols = {}
    for win_name, win_h in windows.items():
        for col in roll_cols:
            roll = out[col].rolling(win_h, min_periods=max(1, win_h // 2))
            new_cols[f"{col}_{win_name}_mean"] = roll.mean()
            new_cols[f"{col}_{win_name}_std"]  = roll.std()
            new_cols[f"{col}_{win_name}_min"]  = roll.min()
            new_cols[f"{col}_{win_name}_max"]  = roll.max()
    # Concat all rolling features at once (avoids DataFrame fragmentation)
    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)

    # Rate of change of solar wind
    roc_cols = {}
    for col in ["Bz_best", "Vsw_best", "Density", "vBs"]:
        if col in out.columns:
            roc_cols[f"d{col}_1h"] = out[col].diff(1)
            roc_cols[f"d{col}_3h"] = out[col].diff(3)
            roc_cols[f"d{col}_6h"] = out[col].diff(6)
    out = pd.concat([out, pd.DataFrame(roc_cols, index=out.index)], axis=1)

    # ════════════════════════════════════════════════════════════════
    # 5. TARGET LABELS (point values; constructor builds future windows)
    # ════════════════════════════════════════════════════════════════
    if kp is not None:
        out["Kp_label"] = kp
        out["G_class"] = kp_to_gscale(kp)
        out["storm_binary"] = (kp >= 5).astype(int)
        risk = pd.Series(0, index=out.index, dtype=int)
        risk[kp >= 5] = 1
        risk[kp >= 7] = 2
        risk[kp >= 8] = 3
        out["risk_tier"] = risk

    if dst is not None:
        out["Dst_label"] = dst
        out["Dst_severity"] = dst_severity(dst)

    out = out.copy()  # de-fragment
    log.info(f"Features engineered: {out.shape[1]} columns, {len(out):,} rows")
    return out


if __name__ == "__main__":
    from pathlib import Path
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    master = pd.read_parquet(root / "data" / "processed" / "master_hourly_v2.parquet")
    feats = engineer_features(master)
    feats.to_parquet(root / "data" / "processed" / "features_hourly_v2.parquet")
    log.info("Saved features_hourly_v2.parquet")
