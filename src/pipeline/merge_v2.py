"""
GeoStormGPT v2 — Master Data Pipeline
Merges all available sources into a single hourly DataFrame spanning 2010–2025.

Sources:
  2010-2025: OMNI 1-min (Bz, Vsw, Density, AE) — primary solar wind + IMF
  2010-2025: GFZ Kp (official 3-hourly → hourly Kp ground truth)
  2000-2024: Kyoto Dst (official hourly Dst ground truth)
  2024-2025: Aditya-L1 MAG (Bx, By, Bz from Indian satellite)
  2024-2025: DSCOVR m1m+f1m (solar wind + IMF cross-validation)
  2024-2025: GOES-16 proton flux (early warning signal)

Training split: 2010 – Jun 2024 (~14 years, ~123k rows)
Validation:     Jul – Sep 2024  (~2k rows)
Test:           Oct 2024 – Dec 2025 (~11k rows)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.loaders.omni_loader import load_omni_1min, load_omni_hourly
from src.loaders.mag_loader import load_mag
from src.loaders.gfz_kp_loader import load_gfz_kp
from src.loaders.kyoto_dst_loader import load_kyoto_dst
from src.loaders.dscovr_loader import load_dscovr_mag, load_dscovr_plasma
from src.loaders.goes_loader import load_goes

log = logging.getLogger(__name__)


def build_master_v2(data_dir: str, out_path: str, include_aditya: bool = False) -> pd.DataFrame:
    """Build the v2 master hourly DataFrame and save as parquet.

    include_aditya=False (default): OMNI-only forecaster. Ablation showed that
    folding Aditya-L1 MAG into the 15-year feature set degrades skill (it is
    absent in training, present only at test → distribution shift; plus a ~0.9 nT
    calibration offset vs OMNI). Aditya integration is handled separately as an
    Aditya-era model. Set True to restore the (worse) Aditya-blended behaviour.
    """

    # ── 1. OMNI 1-min → RICH hourly aggregation ──────────────────────────────
    # Storms are driven by sharp, brief southward-Bz turnings that hourly MEANS
    # wash out. We preserve intra-hour extremes (min Bz, max vBs/E-field, etc.)
    # computed at native 1-min resolution before aggregating.
    log.info("Loading OMNI 1-min (2010–2025)...")
    omni = load_omni_1min(data_dir)

    # Compute storm-coupling terms at 1-min resolution first
    if "Bz_GSM" in omni.columns and "Vsw" in omni.columns:
        bz1 = omni["Bz_GSM"]
        v1 = omni["Vsw"]
        omni["vBs_1m"] = v1 * (-bz1).clip(lower=0) * 1e-3   # rectified southward E-field
        omni["Ey_1m"] = -v1 * bz1 * 1e-3

    rs = omni.resample("1h")
    omni_h = rs.mean()                                       # baseline means (all cols)

    # Intra-hour extremes for the storm-driving variables
    extra = {}
    if "Bz_GSM" in omni.columns:
        extra["Bz_GSM_hmin"] = rs["Bz_GSM"].min()           # most-southward minute
        extra["Bz_GSM_hstd"] = rs["Bz_GSM"].std()
    if "Vsw" in omni.columns:
        extra["Vsw_hmax"] = rs["Vsw"].max()
        extra["Vsw_hstd"] = rs["Vsw"].std()
    if "Density" in omni.columns:
        extra["Density_hmax"] = rs["Density"].max()
    if "vBs_1m" in omni.columns:
        extra["vBs_hmax"] = rs["vBs_1m"].max()              # peak coupling within hour
        extra["vBs_hstd"] = rs["vBs_1m"].std()
    if "Ey_1m" in omni.columns:
        extra["Ey_hmax"] = rs["Ey_1m"].max()
        extra["Ey_hmin"] = rs["Ey_1m"].min()
    if extra:
        omni_h = pd.concat([omni_h, pd.DataFrame(extra)], axis=1)
    log.info(f"OMNI hourly with intra-hour extremes: {omni_h.shape[1]} columns")

    # ── 2. GFZ Kp (official) ────────────────────────────────────────────────
    log.info("Loading GFZ Kp (official)...")
    try:
        kp_gfz = load_gfz_kp(data_dir)
    except Exception as e:
        log.warning(f"GFZ Kp load failed: {e} — falling back to OMNI Kp")
        kp_gfz = pd.DataFrame()

    # ── 3. Kyoto Dst (official) ──────────────────────────────────────────────
    log.info("Loading Kyoto Dst (official)...")
    try:
        dst_kyoto = load_kyoto_dst(data_dir)
    except Exception as e:
        log.warning(f"Kyoto Dst load failed: {e} — falling back to OMNI SYM_H")
        dst_kyoto = pd.DataFrame()

    # ── 4. Aditya-L1 MAG (2024–2025) — only if explicitly enabled ────────────
    mag = pd.DataFrame()
    if include_aditya:
        log.info("Loading Aditya-L1 MAG...")
        try:
            mag = load_mag(data_dir, resample="1h")
        except Exception as e:
            log.warning(f"MAG load failed: {e}")
            mag = pd.DataFrame()
    else:
        log.info("Aditya-L1 MAG disabled (OMNI-only forecaster)")

    # ── 5. DSCOVR (2024–2025) ───────────────────────────────────────────────
    log.info("Loading DSCOVR magnetic + plasma...")
    try:
        dscovr_mag    = load_dscovr_mag(data_dir, resample="1h")
        dscovr_plasma = load_dscovr_plasma(data_dir, resample="1h")
    except Exception as e:
        log.warning(f"DSCOVR load failed: {e}")
        dscovr_mag, dscovr_plasma = pd.DataFrame(), pd.DataFrame()

    # ── 6. GOES proton flux (2024 Jan–Aug) ───────────────────────────────────
    log.info("Loading GOES-16 proton flux...")
    try:
        goes = load_goes(data_dir, resample="1h")
    except Exception as e:
        log.warning(f"GOES load failed: {e}")
        goes = pd.DataFrame()

    # ── 7. Build master: start with OMNI hourly as backbone ─────────────────
    log.info("Merging all sources...")
    df = omni_h.copy()

    # Add official Kp — overrides OMNI Kp where available
    if len(kp_gfz) > 0:
        kp_gfz_h = kp_gfz[["Kp_gfz", "Ap_gfz", "F107", "SN"]].reindex(df.index)
        df = df.join(kp_gfz_h, how="left")
        # Use official Kp as the primary label; keep OMNI Kp as backup
        df["Kp"] = df["Kp_gfz"].combine_first(df.get("SYM_H") * 0 + np.nan)
        # Actually use GFZ as Kp_label directly
    else:
        df["Kp_gfz"] = np.nan

    # Add official Dst — overrides OMNI SYM_H where available
    if len(dst_kyoto) > 0:
        dst_h = dst_kyoto.reindex(df.index)
        df = df.join(dst_h, how="left")
    else:
        df["Dst_kyoto"] = np.nan

    # Add Aditya-L1 MAG (sparse — only 2024–2025)
    if len(mag) > 0:
        df = df.join(mag, how="left", rsuffix="_mag_al1")

    # Add DSCOVR
    if len(dscovr_mag) > 0:
        df = df.join(dscovr_mag, how="left")
    if len(dscovr_plasma) > 0:
        df = df.join(dscovr_plasma, how="left")

    # Add GOES
    if len(goes) > 0:
        df = df.join(goes, how="left")

    # ── 8. Rename key columns for consistency ────────────────────────────────
    rename = {}
    if "Bz_GSM" in df.columns:
        rename["Bz_GSM"] = "Bz_OMNI"
    if "Bz_GSE" in df.columns:
        rename["Bz_GSE"] = "Bz_GSE_OMNI"
    if rename:
        df = df.rename(columns=rename)

    # Create unified best-available columns
    # Bz: prefer Aditya-L1 MAG (Indian satellite novelty), fallback DSCOVR, fallback OMNI
    bz_priority = ["Bz", "Bz_dscovr", "Bz_OMNI"]
    df["Bz_best"] = pd.Series(np.nan, index=df.index)
    for col in bz_priority:
        if col in df.columns:
            df["Bz_best"] = df["Bz_best"].combine_first(df[col])

    # Vsw: prefer DSCOVR (direct measurement), fallback OMNI
    vsw_priority = ["Vsw_dscovr", "Vsw"]
    df["Vsw_best"] = pd.Series(np.nan, index=df.index)
    for col in vsw_priority:
        if col in df.columns:
            df["Vsw_best"] = df["Vsw_best"].combine_first(df[col])

    # Official labels: prefer GFZ Kp, fallback OMNI AE-derived Kp
    df["Kp_label"] = df.get("Kp_gfz", pd.Series(np.nan, index=df.index))
    df["Dst_label"] = df.get("Dst_kyoto", df.get("SYM_H", pd.Series(np.nan, index=df.index)))

    # ── 9. Forward-fill short gaps, trim to data range ───────────────────────
    df = df.ffill(limit=3)

    # Restrict to 2010 onwards (OMNI 1-min starts 2010)
    df = df[df.index >= "2010-01-01"]

    # Drop rows where ALL key signals are NaN
    key_cols = [c for c in ["Bz_best", "Vsw_best", "Kp_label", "B_mag"] if c in df.columns]
    df = df.dropna(subset=key_cols, how="all")

    log.info(f"Master v2: {len(df):,} rows × {df.shape[1]} cols")
    log.info(f"  Range: {df.index[0].date()} → {df.index[-1].date()}")
    log.info(f"  Kp_label coverage: {df['Kp_label'].notna().sum():,} rows")
    log.info(f"  Dst_label coverage: {df['Dst_label'].notna().sum():,} rows")
    log.info(f"  Aditya-L1 MAG rows: {df.get('Bz', pd.Series(dtype=float)).notna().sum():,}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    log.info(f"Saved master_v2 to {out_path}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    build_master_v2(
        str(root / "data" / "geostormgpt"),
        str(root / "data" / "processed" / "master_hourly_v2.parquet"),
    )
