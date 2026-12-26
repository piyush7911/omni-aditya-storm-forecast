"""
Loads NASA OMNI high-resolution (1-min) and low-resolution (hourly) data.

OMNI 1-min column layout (from hroformat.txt):
  0  Year   1  Day   2  Hour   3  Minute
  4  IMF_SC_ID   5  SW_SC_ID   6  N_IMF   7  N_Plasma   8  Pct_interp
  9  Timeshift  10  RMS_timeshift  11  RMS_phase_front  12  DBOT
 13  B_mag   14  Bx_GSE  15  By_GSE  16  Bz_GSE  17  By_GSM  18  Bz_GSM
 19  RMS_B_scalar  20  RMS_B_vector
 21  Vsw   22  Vx   23  Vy   24  Vz
 25  Density  26  Temperature  27  Flow_pressure  28  Electric_field
 29  Plasma_beta  30  Alfven_mach
 31  X_GSE  32  Y_GSE  33  Z_GSE  34  BSN_X  35  BSN_Y  36  BSN_Z
 37  AE   38  AL   39  AU   40  SYM_D  41  SYM_H(=Dst)  42  ASY_D  43  ASY_H
 44  PC_N  45  Mach_magnetosonic
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

log = logging.getLogger(__name__)

FILL_FLOAT = {
    "B_mag": 9999.99,
    "Bx_GSE": 9999.99,
    "By_GSE": 9999.99,
    "Bz_GSE": 9999.99,
    "By_GSM": 9999.99,
    "Bz_GSM": 9999.99,
    "RMS_B_scalar": 9999.99,
    "RMS_B_vector": 9999.99,
    "Vsw": 99999.9,
    "Vx": 99999.9,
    "Vy": 99999.9,
    "Vz": 99999.9,
    "Density": 999.99,
    "Temperature": 9999999.0,
    "Flow_pressure": 99.99,
    "Electric_field": 999.99,
    "Plasma_beta": 999.99,
    "Alfven_mach": 999.9,
    "PC_N": 999.99,
    "Mach_magnetosonic": 99.9,
}

FILL_INT = {
    "AE": 99999,
    "AL": 99999,
    "AU": 99999,
    "SYM_D": 99999,
    "SYM_H": 99999,
    "ASY_D": 99999,
    "ASY_H": 99999,
}

COLS_1MIN = [
    "Year", "Day", "Hour", "Minute",
    "IMF_SC_ID", "SW_SC_ID", "N_IMF", "N_Plasma", "Pct_interp",
    "Timeshift", "RMS_timeshift", "RMS_phase_front", "DBOT",
    "B_mag", "Bx_GSE", "By_GSE", "Bz_GSE", "By_GSM", "Bz_GSM",
    "RMS_B_scalar", "RMS_B_vector",
    "Vsw", "Vx", "Vy", "Vz",
    "Density", "Temperature", "Flow_pressure", "Electric_field",
    "Plasma_beta", "Alfven_mach",
    "X_GSE", "Y_GSE", "Z_GSE", "BSN_X", "BSN_Y", "BSN_Z",
    "AE", "AL", "AU", "SYM_D", "SYM_H", "ASY_D", "ASY_H",
    "PC_N", "Mach_magnetosonic",
]

KEEP_COLS = [
    "B_mag", "Bx_GSE", "By_GSE", "Bz_GSE", "Bz_GSM",
    "Vsw", "Vx", "Vy", "Vz", "Density", "Temperature",
    "Flow_pressure", "Electric_field", "Plasma_beta", "Alfven_mach",
    "AE", "AL", "AU", "SYM_H",
]


def _parse_omni_1min(path: Path) -> pd.DataFrame:
    log.info(f"Reading OMNI 1-min: {path.name}")
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=COLS_1MIN,
        low_memory=False,
    )
    # Build datetime index
    df["timestamp"] = pd.to_datetime(
        df["Year"].astype(str) + df["Day"].astype(str).str.zfill(3),
        format="%Y%j",
    ) + pd.to_timedelta(df["Hour"], unit="h") + pd.to_timedelta(df["Minute"], unit="m")
    df = df.set_index("timestamp").sort_index()

    # Replace fill values with NaN
    for col, fill in FILL_FLOAT.items():
        if col in df.columns:
            df[col] = df[col].replace(fill, np.nan)
            # Also catch slightly-off fill values
            df.loc[df[col] > fill * 0.99, col] = np.nan
    for col, fill in FILL_INT.items():
        if col in df.columns:
            df[col] = df[col].replace(fill, np.nan)

    return df[KEEP_COLS]


def load_omni_1min(data_dir: str) -> pd.DataFrame:
    """Load and concat all OMNI 1-min .asc files from high_res/ subfolder."""
    base = Path(data_dir) / "omni" / "high_res"
    files = sorted(base.glob("omni_min*.asc"))
    if not files:
        raise FileNotFoundError(f"No OMNI 1-min files found in {base}")
    frames = [_parse_omni_1min(f) for f in files]
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    log.info(f"OMNI 1-min: {len(df):,} rows, {df.index[0]} → {df.index[-1]}")
    return df


# ──────────────────────────── low-res (hourly) ────────────────────────────
OMNI2_COLS = [
    "Year", "Day", "Hour",
    "Bartels_rotation", "IMF_SC_ID", "SW_SC_ID",
    "N_IMF_pts", "N_plasma_pts",
    "B_avg_scalar", "B_avg_vector",
    "Bz_north", "Bz_phase", "Bz_GSEGSM",
    "By_equator", "By_GSM", "Bz_GSM",
    "Sigma_phi_B", "Sigma_theta_B", "Sigma_B_scalar", "Sigma_B_vector",
    "Proton_flow_speed", "Phi_V_GSE", "Theta_V_GSE",
    "Na_Np", "Proton_density", "Proton_temperature",
    "Flow_pressure", "Sigma_V", "Sigma_phi_V", "Sigma_theta_V",
    "Sigma_Na_Np", "Sigma_Np", "Sigma_T",
    "Electric_field", "Plasma_beta", "Alfven_mach", "Kp",
    "R_sunspot", "Dst", "AE",
    "Flux_1MeV", "Flux_2MeV", "Flux_4MeV", "Flux_10MeV", "Flux_30MeV", "Flux_60MeV",
    "Flux_flag", "AP", "f107", "PC_N", "AL", "AU",
    "Magnetosonic_mach",
]


def load_omni_hourly(data_dir: str) -> pd.DataFrame:
    """Load OMNI2 hourly data for Kp and Dst ground truth."""
    base = Path(data_dir) / "omni" / "low_res"
    files = sorted(base.glob("omni2_*.dat"))
    if not files:
        raise FileNotFoundError(f"No OMNI hourly files found in {base}")
    frames = []
    for f in files:
        log.info(f"Reading OMNI hourly: {f.name}")
        df = pd.read_csv(f, sep=r"\s+", header=None, low_memory=False)
        # Assign known columns up to available
        n = min(len(OMNI2_COLS), df.shape[1])
        df.columns = list(OMNI2_COLS[:n]) + [f"extra_{i}" for i in range(df.shape[1] - n)]
        df["timestamp"] = pd.to_datetime(
            df["Year"].astype(str) + df["Day"].astype(str).str.zfill(3),
            format="%Y%j",
        ) + pd.to_timedelta(df["Hour"], unit="h")
        df = df.set_index("timestamp")
        frames.append(df)
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]

    # Keep key columns, handle fills
    keep = []
    if "Kp" in out.columns:
        out["Kp"] = out["Kp"].replace(99, np.nan) / 10.0  # OMNI2 stores Kp * 10
        keep.append("Kp")
    if "Dst" in out.columns:
        out["Dst"] = out["Dst"].replace(99999, np.nan)
        keep.append("Dst")
    if "AE" in out.columns:
        out["AE"] = out["AE"].replace(9999, np.nan)
        keep.append("AE")

    log.info(f"OMNI hourly: {len(out):,} rows, cols={keep}")
    return out[keep]
