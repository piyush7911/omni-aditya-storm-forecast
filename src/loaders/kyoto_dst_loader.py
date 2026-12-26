"""
Loads official hourly Dst index from World Data Center for Geomagnetism, Kyoto.
Files: dst{YY}{MM}.for.request  (one file per month)
Format per line: DSTYYMM*DD  XBBB   0   val_h00 ... val_h23   val_daily
  YY = 2-digit year (00=2000, 10=2010, 24=2024)
  MM = month (01-12)
  DD = day (01-31)
  XBBB = base value (not used for hourly Dst)
  val_h00..val_h23 = 24 hourly Dst values (nT)
  val_daily = daily mean Dst
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import re

log = logging.getLogger(__name__)


def _parse_dst_file(path: Path) -> pd.DataFrame:
    """Parse one monthly Kyoto Dst file into hourly DataFrame."""
    # Extract YYMM from filename: dst{YY}{MM}.for.request
    m = re.search(r"dst(\d{2})(\d{2})", path.name)
    if not m:
        return pd.DataFrame()
    yy, mm = int(m.group(1)), int(m.group(2))
    year = 2000 + yy if yy <= 30 else 1900 + yy  # 00-30 → 2000-2030, 31-99 → 1931-1999

    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("DST"):
                continue
            # Parse: DST{YY}{MM}*{DD}  X{base}   0   h00 h01 ... h23   daily
            parts = line.split()
            if len(parts) < 27:
                continue
            try:
                day = int(parts[0][-2:])  # last 2 chars of 'DST1001*01'
                # cols 3 to 26 are hourly values (24 values); col 27 is daily
                hourly = [int(parts[i]) for i in range(3, 27)]
                for h, val in enumerate(hourly):
                    records.append({
                        "timestamp": pd.Timestamp(year=year, month=mm, day=day, hour=h),
                        "Dst_kyoto": float(val) if abs(val) < 9999 else np.nan,
                    })
            except (ValueError, IndexError):
                continue

    return pd.DataFrame(records).set_index("timestamp") if records else pd.DataFrame()


def load_kyoto_dst(data_dir: str) -> pd.DataFrame:
    """Load all Kyoto Dst monthly files and return hourly DataFrame."""
    base = Path(data_dir) / "indices" / "kyoto_dst" / "dst_final"
    files = sorted(base.glob("dst*.for.request"))
    if not files:
        raise FileNotFoundError(f"No Kyoto Dst files found in {base}")

    log.info(f"Loading {len(files)} Kyoto Dst monthly files...")
    frames = [_parse_dst_file(f) for f in files]
    frames = [f for f in frames if len(f) > 0]

    if not frames:
        raise RuntimeError("No Kyoto Dst data parsed")

    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    log.info(f"Kyoto Dst loaded: {len(out):,} hourly rows, "
             f"{out.index[0].date()} → {out.index[-1].date()}")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    df = load_kyoto_dst(str(root / "data" / "geostormgpt"))
    print(df.head())
    print(df.tail())
