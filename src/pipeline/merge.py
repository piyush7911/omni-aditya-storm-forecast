"""
Merge MAG + OMNI into a single hourly master DataFrame and save as parquet.
"""

import pandas as pd
from pathlib import Path
import logging
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.loaders.omni_loader import load_omni_1min, load_omni_hourly
from src.loaders.mag_loader import load_mag

log = logging.getLogger(__name__)


def build_master(data_dir: str, out_path: str, hourly: bool = True) -> pd.DataFrame:
    """
    Build the master DataFrame:
      - MAG: resampled to 1H (mean of Bx, By, Bz, B_mag)
      - OMNI 1-min: resampled to 1H
      - OMNI hourly: Kp, Dst
    Align on common hourly index, forward-fill small gaps (≤ 3h).
    """
    freq = "1h" if hourly else "5min"

    # Load each source
    log.info("Loading MAG data...")
    mag = load_mag(data_dir, resample=freq if not hourly else "1min")
    if hourly:
        mag = mag.resample("1h").mean()

    log.info("Loading OMNI 1-min data...")
    omni1 = load_omni_1min(data_dir)
    omni1_h = omni1.resample("1h").mean() if hourly else omni1.resample(freq).mean()

    log.info("Loading OMNI hourly (Kp/Dst)...")
    omni_hr = load_omni_hourly(data_dir)  # already hourly
    # AE is already in OMNI 1-min; only take Kp and Dst from hourly to avoid overlap
    omni_hr = omni_hr[[c for c in ["Kp", "Dst"] if c in omni_hr.columns]]

    # Merge on common index
    df = omni1_h.join(mag, how="outer", rsuffix="_mag")
    df = df.join(omni_hr, how="left")

    # Keep only the overlap window where we have Aditya-L1 MAG
    mag_start = mag.index.min()
    mag_end = mag.index.max()
    df = df.loc[mag_start:mag_end]

    # Rename OMNI-sourced Bz to distinguish from MAG Bz
    if "Bz_GSM" in df.columns and "Bz" in df.columns:
        df = df.rename(columns={"Bz_GSM": "Bz_OMNI", "Bz_GSE": "Bz_GSE_OMNI"})

    # Forward-fill short gaps (≤ 3 hours) then drop remaining NaN rows
    df = df.ffill(limit=3)

    # Drop rows where all key signals are NaN
    key = [c for c in ["Bz", "Bz_OMNI", "Vsw", "Density", "Kp"] if c in df.columns]
    df = df.dropna(subset=key, how="all")

    log.info(
        f"Master DataFrame: {len(df):,} rows, {df.shape[1]} cols, "
        f"{df.index[0]} → {df.index[-1]}"
    )
    log.info(f"Columns: {list(df.columns)}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    log.info(f"Saved to {out_path}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    data_dir = str(root / "data" / "geostormgpt")
    out_path = str(root / "data" / "processed" / "master_hourly.parquet")
    build_master(data_dir, out_path)
