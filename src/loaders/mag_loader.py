"""
Loads Aditya-L1 MAG Level-2 NetCDF files.

File format (confirmed from actual PRADAN files):
  Variables: time (Unix seconds), Bx_gse, By_gse, Bz_gse, Bx_gsm, By_gsm, Bz_gsm
  Cadence: 10 seconds (8640 points/day)
  Time units: Seconds (UNIX time)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

log = logging.getLogger(__name__)


def _load_one_mag_file(path: Path) -> pd.DataFrame | None:
    try:
        import netCDF4 as nc
    except ImportError:
        raise ImportError("netCDF4 not installed")

    try:
        ds = nc.Dataset(str(path), "r")
    except Exception as e:
        log.warning(f"Cannot open {path.name}: {e}")
        return None

    try:
        # Time: Unix seconds
        raw_time = ds.variables["time"][:]
        timestamps = pd.to_datetime(raw_time.astype(float), unit="s", utc=False)

        data = {"timestamp": timestamps}

        # GSM components (preferred for geomagnetic storm analysis)
        for varname, colname in [
            ("Bx_gsm", "Bx"), ("By_gsm", "By"), ("Bz_gsm", "Bz"),
            ("Bx_gse", "Bx_gse"), ("By_gse", "By_gse"), ("Bz_gse", "Bz_gse"),
        ]:
            if varname in ds.variables:
                arr = ds.variables[varname][:].astype(float)
                # Check for fill values (very large floats)
                arr[np.abs(arr) > 1e30] = np.nan
                data[colname] = arr

        # Compute |B| from GSM components
        if all(c in data for c in ["Bx", "By", "Bz"]):
            b2 = data["Bx"]**2 + data["By"]**2 + data["Bz"]**2
            data["B_mag"] = np.sqrt(np.where(b2 >= 0, b2, np.nan))

        # Quality flag: keep only quality == 1 (use tolerance for float comparison)
        if "Quality_flag_10s_data" in ds.variables:
            qflag = ds.variables["Quality_flag_10s_data"][:].astype(float)
            bad = np.abs(qflag - 1.0) > 0.5  # flag is 1 (good) or 0 (bad)
            for col in ["Bx", "By", "Bz", "Bx_gse", "By_gse", "Bz_gse", "B_mag"]:
                if col in data and isinstance(data[col], np.ndarray):
                    data[col] = np.where(bad, np.nan, data[col])

        df = pd.DataFrame(data).set_index("timestamp").sort_index()
        df = df[~df.index.duplicated(keep="first")]
        return df

    except Exception as e:
        log.warning(f"Error reading {path.name}: {e}")
        return None
    finally:
        ds.close()


def load_mag(data_dir: str, resample: str = "1h") -> pd.DataFrame:
    """
    Load all MAG NetCDF files and resample to given frequency.
    resample: pandas offset alias, e.g. '1h', '5min'
    """
    base = Path(data_dir) / "aditya_l1" / "pradan"
    nc_files = sorted(base.rglob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found under {base}")

    log.info(f"Found {len(nc_files)} MAG files, loading...")
    frames = []
    for i, f in enumerate(nc_files):
        df = _load_one_mag_file(f)
        if df is not None and len(df) > 0:
            frames.append(df)
        if (i + 1) % 50 == 0:
            log.info(f"  Loaded {i+1}/{len(nc_files)} files...")

    if not frames:
        raise RuntimeError("No MAG data could be loaded from any file")

    log.info(f"Concatenating {len(frames)} files...")
    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="first")]

    # Resample to target frequency
    numeric = full.select_dtypes(include="number")
    resampled = numeric.resample(resample).mean()

    log.info(
        f"MAG loaded: {len(resampled):,} rows at {resample}, "
        f"{resampled.index[0]} → {resampled.index[-1]}"
    )
    return resampled
