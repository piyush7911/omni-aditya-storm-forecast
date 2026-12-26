"""
Exploratory Data Analysis: generates overview, distribution, and correlation
plots across OMNI, Aditya-L1 MAG, and engineered feature sets.
Saves plots to outputs/plots/eda/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import logging
from pathlib import Path

log = logging.getLogger(__name__)

DATE_FMT = "%b %Y"
plt.style.use("seaborn-v0_8-whitegrid")


def eda_omni(df_1min: pd.DataFrame, out_dir: str):
    """EDA on OMNI 1-min data."""
    out = Path(out_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    # Downsample for plotting
    df = df_1min.resample("1h").mean()

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("OMNI Solar Wind Data — 2024–2025 (Hourly)", fontsize=13)

    plot_cfg = [
        ("Vsw",    "Solar Wind Speed (km/s)", "steelblue"),
        ("Density","Proton Density (n/cc)",   "darkorange"),
        ("Bz_GSM", "Bz GSM (nT)",            "crimson"),
        ("SYM_H",  "SYM/H — Dst proxy (nT)", "purple"),
    ]
    for ax, (col, label, color) in zip(axes, plot_cfg):
        if col not in df.columns:
            continue
        ax.plot(df.index, df[col], lw=0.6, color=color, alpha=0.8)
        ax.set_ylabel(label, fontsize=9)
        ax.axhline(0, color="black", lw=0.5, ls="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(DATE_FMT))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out / "omni_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved omni_overview.png")

    # Distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("OMNI — Variable Distributions", fontsize=12)
    dist_cols = ["Vsw", "Density", "Bz_GSM", "SYM_H", "AE", "Electric_field"]
    for ax, col in zip(axes.flat, dist_cols):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        data = df[col].dropna()
        ax.hist(data, bins=60, alpha=0.7, color="steelblue", edgecolor="none")
        ax.axvline(data.mean(), color="red", lw=1.5, ls="--", label=f"Mean={data.mean():.1f}")
        ax.set_title(col)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / "omni_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved omni_distributions.png")


def eda_mag(df_mag: pd.DataFrame, out_dir: str):
    """EDA on Aditya-L1 MAG data."""
    out = Path(out_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    # Check available mag columns
    mag_cols = [c for c in ["Bx", "By", "Bz", "B_mag"] if c in df_mag.columns]
    if not mag_cols:
        log.warning("No MAG columns found for EDA")
        return

    df = df_mag[mag_cols].resample("1h").mean()

    fig, axes = plt.subplots(len(mag_cols), 1, figsize=(16, 3 * len(mag_cols)), sharex=True)
    if len(mag_cols) == 1:
        axes = [axes]
    fig.suptitle("Aditya-L1 MAG — Magnetic Field (Hourly)", fontsize=13)

    colors = {"Bx": "steelblue", "By": "darkorange", "Bz": "crimson", "B_mag": "darkgreen"}
    for ax, col in zip(axes, mag_cols):
        ax.plot(df.index, df[col], lw=0.7, color=colors.get(col, "gray"), alpha=0.85)
        ax.set_ylabel(f"{col} (nT)", fontsize=9)
        ax.axhline(0, color="black", lw=0.5, ls="--", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(DATE_FMT))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out / "mag_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved mag_overview.png")


def eda_kp_distribution(df_hourly: pd.DataFrame, out_dir: str):
    """Kp and storm class distribution plots."""
    out = Path(out_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    if "Kp_label" not in df_hourly.columns:
        log.warning("Kp_label not in dataframe, skipping Kp EDA")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Kp Index & Storm Class Distribution", fontsize=12)

    # Kp histogram
    kp = df_hourly["Kp_label"].dropna()
    axes[0].hist(kp, bins=40, color="steelblue", alpha=0.8, edgecolor="none")
    axes[0].axvline(5, color="red", lw=2, ls="--", label="G1 threshold (Kp=5)")
    axes[0].set_xlabel("Kp Index")
    axes[0].set_ylabel("Count (hours)")
    axes[0].set_title("Kp Distribution")
    axes[0].legend()
    axes[0].spines[["top", "right"]].set_visible(False)

    # G-scale distribution as a horizontal bar chart (log scale) — storms are
    # extremely rare, so a pie chart's small slices are unreadable.
    if "G_class" in df_hourly.columns:
        g_counts = df_hourly["G_class"].value_counts().sort_index()
        g_labels_map = {0: "G0 (Quiet)", 1: "G1", 2: "G2", 3: "G3", 4: "G4", 5: "G5"}
        labels = [g_labels_map.get(int(i), str(i)) for i in g_counts.index]
        colors_bar = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad", "#2c3e50"]
        total = g_counts.sum()
        ypos = range(len(g_counts))
        bars = axes[1].barh(list(ypos), g_counts.values,
                            color=colors_bar[:len(g_counts)], alpha=0.9)
        axes[1].set_yticks(list(ypos))
        axes[1].set_yticklabels(labels, fontsize=9)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Count (hours, log scale)")
        axes[1].set_title("Storm Class Distribution")
        axes[1].invert_yaxis()
        for bar, v in zip(bars, g_counts.values):
            axes[1].text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2,
                         f"{v:,} ({100*v/total:.2f}%)", va="center", fontsize=8)
        axes[1].set_xlim(right=total * 4)
        axes[1].spines[["top", "right"]].set_visible(False)

    # Kp time series with storm events highlighted
    kp_ts = df_hourly["Kp_label"].resample("1D").mean().dropna()
    axes[2].fill_between(kp_ts.index, kp_ts.values, alpha=0.5, color="steelblue")
    axes[2].axhline(5, color="red", lw=1.5, ls="--", alpha=0.7, label="G1 threshold")
    axes[2].axhline(7, color="darkred", lw=1.5, ls="--", alpha=0.7, label="G3 threshold")
    axes[2].set_ylabel("Daily Mean Kp")
    axes[2].set_title("Kp Time Series (Daily Mean)")
    axes[2].legend(fontsize=8)
    # Clamp x-axis to the actual data span (no stray boundary tick beyond the data)
    axes[2].set_xlim(kp_ts.index.min(), kp_ts.index.max())
    # Year-only ticks every 2 years, rotated for readability
    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[2].tick_params(axis="x", rotation=45, labelsize=9)
    axes[2].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out / "kp_storm_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved kp_storm_distribution.png")


def eda_correlation_matrix(df_features: pd.DataFrame, out_dir: str):
    """Correlation heatmap of key features."""
    out = Path(out_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    key_cols = [
        "Bz", "Bz_OMNI", "Vsw", "Density", "B_mag",
        "Ey", "Pdyn", "Newell", "Bz_south_hours",
        "Bz_6h_min", "Vsw_6h_mean",
        "Kp_label", "Dst_label",
    ]
    avail = [c for c in key_cols if c in df_features.columns]
    if len(avail) < 4:
        log.warning("Not enough columns for correlation matrix")
        return

    corr = df_features[avail].corr()
    _, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig(out / "feature_correlation.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved feature_correlation.png")


def run_eda(master_df: pd.DataFrame, features_df: pd.DataFrame, plots_dir: str):
    """Run all EDA routines."""
    log.info("Running EDA...")

    # OMNI columns
    omni_cols = ["Vsw", "Density", "Bz_GSM", "SYM_H", "AE", "Electric_field", "Bz_OMNI"]
    omni_avail = [c for c in omni_cols if c in master_df.columns]
    if omni_avail:
        eda_omni(master_df[omni_avail + [c for c in ["Bz_GSM", "Bz_OMNI"] if c in master_df.columns]],
                 plots_dir)

    # MAG columns
    mag_avail = [c for c in ["Bx", "By", "Bz", "B_mag"] if c in master_df.columns]
    if mag_avail:
        eda_mag(master_df[mag_avail], plots_dir)

    eda_kp_distribution(features_df, plots_dir)
    eda_correlation_matrix(features_df, plots_dir)
    log.info("EDA complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    master = pd.read_parquet(root / "data" / "processed" / "master_hourly.parquet")
    feats  = pd.read_parquet(root / "data" / "processed" / "features_hourly.parquet")
    run_eda(master, feats, str(root / "outputs" / "plots"))
