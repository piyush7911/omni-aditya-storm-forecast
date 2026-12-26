"""
Loads GOES-16 SGPS (Solar and Galactic Proton Sensor) Level-2 1-min proton flux.
File: sci_sgps-l2-avg1m_g16_d{YYYYMMDD}_v3-0-2.nc
Key variables:
  AvgIntProtonFlux: shape (1440, 2, 7) — integral flux >1,>5,>10,>30,>50,>100,>500 MeV
  AvgDiffProtonFlux: shape (1440, 2, 13) — differential channels
We use integral flux channels: >10 MeV and >100 MeV (standard storm precursors).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

log = logging.getLogger(__name__)

# Integral energy thresholds in MeV (from SGPS documentation)
INT_THRESHOLDS_MEV = [1, 5, 10, 30, 50, 100, 500]


def _load_one_goes(path: Path) -> pd.DataFrame | None:
    try:
        import netCDF4 as nc
    except ImportError:
        raise ImportError("netCDF4 not installed")

    try:
        ds = nc.Dataset(str(path), "r")
        # Time: seconds since 2000-01-01 12:00:00 (J2000)
        time_raw = ds.variables["time"][:].astype(float)
        j2000_epoch = pd.Timestamp("2000-01-01 12:00:00")
        timestamps = j2000_epoch + pd.to_timedelta(time_raw, unit="s")

        flux = ds.variables["AvgIntProtonFlux"][:]   # (1440, 2, 7) — 2 telescopes, 7 channels
        ds.close()
    except Exception as e:
        log.debug(f"Skipping {path.name}: {e}")
        return None

    # Average across two telescopes (axis=1)
    flux_mean = np.ma.mean(flux, axis=1).data.astype(float)   # (1440, 7)
    flux_mean[flux_mean > 1e30] = np.nan

    data = {"timestamp": timestamps}
    for i, mev in enumerate(INT_THRESHOLDS_MEV):
        col = f"p{mev}MeV"   # e.g. p10MeV, p100MeV
        if i < flux_mean.shape[1]:
            data[col] = flux_mean[:, i]

    df = pd.DataFrame(data).set_index("timestamp")
    return df


def load_goes(data_dir: str, resample: str = "1h") -> pd.DataFrame:
    """Load all GOES-16 SGPS files → hourly integral proton flux."""
    base = Path(data_dir) / "goes"
    files = sorted(base.rglob("sci_sgps-l2-avg1m*.nc"))
    if not files:
        log.warning(f"No GOES SGPS files found under {base}")
        return pd.DataFrame()

    log.info(f"Loading {len(files)} GOES-16 SGPS files...")
    frames = []
    for f in files:
        df = _load_one_goes(f)
        if df is not None and len(df) > 0:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="mean")]

    # Log-transform fluxes (span many orders of magnitude)
    for col in full.columns:
        full[col] = np.where(full[col] > 0, np.log10(full[col] + 1e-10), np.nan)
        full = full.rename(columns={col: f"log_{col}"})

    resampled = full.resample(resample).mean()
    log.info(f"GOES: {len(resampled):,} rows at {resample}, "
             f"{resampled.index[0].date()} → {resampled.index[-1].date()}")
    return resampled
