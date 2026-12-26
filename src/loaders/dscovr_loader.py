"""
Loads NOAA DSCOVR real-time L1 solar wind + IMF data.
- m1m: magnetometer 1-min → Bx, By, Bz GSM (fill quality flag)
- f1m: Faraday cup 1-min  → proton_speed, proton_density, proton_temperature
Files are gzipped NetCDF: oe_{m1m|f1m}_dscovr_s{YYYYMMDD}*.nc.gz
Time: milliseconds since 1970-01-01T00:00:00Z
"""

import gzip
import shutil
import tempfile
import os
import numpy as np
import pandas as pd
from pathlib import Path
import logging

log = logging.getLogger(__name__)

FILL = 9.969209968386869e+36   # standard NetCDF fill value


def _load_gz_nc(path: Path, vars_to_read: list) -> pd.DataFrame:
    """Decompress a .nc.gz file and read selected variables."""
    try:
        import netCDF4 as nc
    except ImportError:
        raise ImportError("netCDF4 not installed")

    with gzip.open(str(path), "rb") as gz_in:
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            shutil.copyfileobj(gz_in, tmp)
            tmp_path = tmp.name

    try:
        ds = nc.Dataset(tmp_path, "r")
        time_ms = ds.variables["time"][:].astype(float)
        timestamps = pd.to_datetime(time_ms, unit="ms", utc=False)
        data = {"timestamp": timestamps}
        for v in vars_to_read:
            if v in ds.variables:
                arr = ds.variables[v][:].astype(float)
                # Mask fill values
                arr[np.abs(arr) > 1e30] = np.nan
                data[v] = arr
        ds.close()
    finally:
        os.unlink(tmp_path)

    df = pd.DataFrame(data).set_index("timestamp")
    return df


def load_dscovr_mag(data_dir: str, resample: str = "1h") -> pd.DataFrame:
    """Load DSCOVR m1m magnetometer files → Bx, By, Bz GSM."""
    base = Path(data_dir) / "l1_proxy" / "dscovr" / "m1m"
    files = sorted(base.rglob("*.gz"))
    if not files:
        log.warning(f"No DSCOVR m1m files found in {base}")
        return pd.DataFrame()

    log.info(f"Loading {len(files)} DSCOVR m1m (magnetic) files...")
    frames = []
    for f in files:
        try:
            df = _load_gz_nc(f, ["bx_gsm", "by_gsm", "bz_gsm", "bt", "overall_quality"])
            if len(df) > 0:
                # Keep only good quality (overall_quality == 0)
                if "overall_quality" in df.columns:
                    bad = df["overall_quality"] > 0
                    for col in ["bx_gsm", "by_gsm", "bz_gsm", "bt"]:
                        if col in df.columns:
                            df.loc[bad, col] = np.nan
                frames.append(df[["bx_gsm", "by_gsm", "bz_gsm", "bt"]])
        except Exception as e:
            log.debug(f"Skipping {f.name}: {e}")

    if not frames:
        return pd.DataFrame()

    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="mean")]
    full = full.rename(columns={
        "bx_gsm": "Bx_dscovr", "by_gsm": "By_dscovr",
        "bz_gsm": "Bz_dscovr", "bt": "Bt_dscovr",
    })

    resampled = full.resample(resample).mean()
    log.info(f"DSCOVR MAG: {len(resampled):,} rows at {resample}, "
             f"{resampled.index[0].date()} → {resampled.index[-1].date()}")
    return resampled


def load_dscovr_plasma(data_dir: str, resample: str = "1h") -> pd.DataFrame:
    """Load DSCOVR f1m Faraday cup files → Vsw, density, temperature."""
    base = Path(data_dir) / "l1_proxy" / "dscovr" / "f1m"
    files = sorted(base.rglob("*.gz"))
    if not files:
        log.warning(f"No DSCOVR f1m files found in {base}")
        return pd.DataFrame()

    log.info(f"Loading {len(files)} DSCOVR f1m (plasma) files...")
    frames = []
    for f in files:
        try:
            df = _load_gz_nc(f, ["proton_speed", "proton_density",
                                  "proton_temperature", "overall_quality"])
            if len(df) > 0:
                if "overall_quality" in df.columns:
                    bad = df["overall_quality"] > 0
                    for col in ["proton_speed", "proton_density", "proton_temperature"]:
                        if col in df.columns:
                            df.loc[bad, col] = np.nan
                frames.append(df[["proton_speed", "proton_density", "proton_temperature"]])
        except Exception as e:
            log.debug(f"Skipping {f.name}: {e}")

    if not frames:
        return pd.DataFrame()

    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="mean")]
    full = full.rename(columns={
        "proton_speed": "Vsw_dscovr",
        "proton_density": "Density_dscovr",
        "proton_temperature": "Temp_dscovr",
    })

    resampled = full.resample(resample).mean()
    log.info(f"DSCOVR Plasma: {len(resampled):,} rows at {resample}, "
             f"{resampled.index[0].date()} → {resampled.index[-1].date()}")
    return resampled
