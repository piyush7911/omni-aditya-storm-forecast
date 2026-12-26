"""
Loads official Kp index from GFZ Potsdam.
File: Kp_ap_Ap_SN_F107_since_1932.txt
Format (space-separated, # lines are comments):
  Year Month Day DOY DOY+0.5 Bartels Day_in_Bartels Kp1..Kp8 ap1..ap8 Ap SN F107_obs F107_adj D
  8 Kp values are 3-hourly (0-3h, 3-6h, ..., 21-24h UT)
  D=0 definitive, 1=provisional, 2=quicklook
Output: hourly Kp Series (each 3-h value forward-filled to 3 rows)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

log = logging.getLogger(__name__)

KP_COLS = [
    "Year", "Month", "Day", "DOY_int", "DOY_float",
    "Bartels_rot", "Day_in_Bartels",
    "Kp1", "Kp2", "Kp3", "Kp4", "Kp5", "Kp6", "Kp7", "Kp8",
    "ap1", "ap2", "ap3", "ap4", "ap5", "ap6", "ap7", "ap8",
    "Ap", "SN", "F107_obs", "F107_adj", "D_flag",
]

KP_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]


def load_gfz_kp(data_dir: str) -> pd.DataFrame:
    """
    Load GFZ Kp and return hourly DataFrame with columns:
      Kp (hourly, forward-filled from 3h), Ap (daily), F107 (daily), SN (daily)
    """
    fpath = Path(data_dir) / "indices" / "gfz_kp" / "Kp_ap_Ap_SN_F107_since_1932.txt"
    if not fpath.exists():
        raise FileNotFoundError(f"GFZ Kp file not found: {fpath}")

    log.info(f"Loading GFZ Kp from {fpath.name}...")

    rows = []
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 28:
                continue
            rows.append(parts[:28])

    df_raw = pd.DataFrame(rows, columns=KP_COLS[:len(rows[0])])
    df_raw = df_raw.apply(pd.to_numeric, errors="coerce")

    # Expand 8 three-hourly Kp values to hourly rows
    records = []
    for _, row in df_raw.iterrows():
        try:
            date = pd.Timestamp(
                year=int(row["Year"]), month=int(row["Month"]), day=int(row["Day"])
            )
        except Exception:
            continue

        for i, start_h in enumerate(KP_HOURS):
            kp_col = f"Kp{i+1}"
            kp_val = row[kp_col] if kp_col in df_raw.columns else np.nan
            # Forward-fill each 3-h Kp over 3 hourly timestamps
            for h in range(start_h, start_h + 3):
                records.append({
                    "timestamp": date + pd.Timedelta(hours=h),
                    "Kp_gfz": float(kp_val) if not pd.isna(kp_val) else np.nan,
                    "Ap_gfz": float(row.get("Ap", np.nan)),
                    "F107": float(row.get("F107_obs", np.nan)),
                    "SN": float(row.get("SN", np.nan)),
                    "Kp_definitive": int(row.get("D_flag", 2)) == 0,
                })

    out = pd.DataFrame(records).set_index("timestamp").sort_index()
    out = out[~out.index.duplicated(keep="first")]

    # Replace GFZ fill value (-1.0 for F107/SN in old data)
    out["F107"] = out["F107"].replace(-1.0, np.nan)
    out["SN"] = out["SN"].replace(-1.0, np.nan)

    log.info(f"GFZ Kp loaded: {len(out):,} hourly rows, "
             f"{out.index[0].date()} → {out.index[-1].date()}")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    df = load_gfz_kp(str(root / "data" / "geostormgpt"))
    print(df.head())
    print(df.tail())
