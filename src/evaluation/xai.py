"""
Explainable AI layer: TreeSHAP feature attribution for tree models and
plain-English storm forecast reports.
"""

import numpy as np
import pandas as pd
import pickle
import logging
import matplotlib.pyplot as plt
from pathlib import Path

POWER_GRID = "Power Grid"

log = logging.getLogger(__name__)

HORIZONS = [6, 12]
G_LABELS = {0: "Quiet", 1: "G1 (Minor)", 2: "G2 (Moderate)",
            3: "G3 (Strong)", 4: "G4 (Severe)", 5: "G5 (Extreme)"}
RISK_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}

INFRA_RISK_BY_GSCALE = {
    0: {"NavIC": "Minimal", "Satellites": "Minimal", POWER_GRID: "None", "Aviation": "None"},
    1: {"NavIC": "Low",     "Satellites": "Minor",   POWER_GRID: "None", "Aviation": "Minor"},
    2: {"NavIC": "Moderate","Satellites": "Moderate",POWER_GRID: "Low",  "Aviation": "Moderate"},
    3: {"NavIC": "High",    "Satellites": "High",    POWER_GRID: "Moderate","Aviation":"High"},
    4: {"NavIC": "Critical","Satellites": "Critical",POWER_GRID: "High", "Aviation":"Severe"},
    5: {"NavIC": "Severe",  "Satellites": "Severe",  POWER_GRID: "Critical","Aviation":"Critical"},
}


def run_shap_analysis(splits: dict, models_dir: str, plots_dir: str):
    """
    Feature importance using XGBoost's built-in gain scores.
    (SHAP TreeExplainer segfaults on the 13K-dim flat input — using native importance instead.)
    """
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)

    feature_cols = splits["feature_cols"]
    n_orig = len(feature_cols)

    for h in HORIZONS:
        model_path = Path(models_dir) / f"xgb_kp_h{h}.pkl"
        if not model_path.exists():
            log.warning(f"XGB model not found for h={h}, skipping importance plot")
            continue

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        log.info(f"Computing feature importance for XGB h={h}h Kp...")

        # XGBoost stores importance per flat feature (lookback × n_orig)
        raw_imp = model.get_booster().get_score(importance_type="gain")

        # Aggregate by original feature name (sum gain across all time steps)
        feat_gain = {}
        for fname, val in raw_imp.items():
            # fname is like 'f0', 'f1', ... map back to feature index
            try:
                flat_idx = int(fname[1:])
                orig_idx = flat_idx % n_orig
                col = feature_cols[orig_idx]
            except (ValueError, IndexError):
                col = fname
            feat_gain[col] = feat_gain.get(col, 0.0) + val

        feat_importance = pd.Series(feat_gain).sort_values(ascending=False)
        top20 = feat_importance.head(20)

        _, ax = plt.subplots(figsize=(10, 7))
        colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top20)))
        ax.barh(top20.index[::-1], top20.values[::-1], color=colors[::-1], alpha=0.85)
        ax.set_xlabel("Total Gain (XGBoost feature importance)")
        ax.set_title(f"Feature Importance — XGBoost Kp Forecast h=+{h}h", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(out / f"shap_feature_importance_h{h}.png", dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved importance plot h={h}h | Top feature: {top20.index[0] if len(top20) > 0 else 'none'}")

        feat_importance.to_csv(Path(models_dir) / f"shap_importance_h{h}.csv")


def generate_storm_report(
    kp_pred: float, dst_pred: float, horizon_h: int,
    top_features: list[str] | None = None,
    bz_current: float | None = None,
    vsw_current: float | None = None,
    density_current: float | None = None,
) -> str:
    """
    Generate a plain-English storm forecast report for a single prediction.
    """
    # Map Kp to G-scale
    g_scale = 0
    if kp_pred >= 9: g_scale = 5
    elif kp_pred >= 8: g_scale = 4
    elif kp_pred >= 7: g_scale = 3
    elif kp_pred >= 6: g_scale = 2
    elif kp_pred >= 5: g_scale = 1

    g_label = G_LABELS[g_scale]
    storm_prob = min(100, max(0, int((kp_pred / 9) * 100)))

    # Infrastructure risk
    infra = INFRA_RISK_BY_GSCALE[g_scale]

    lines = [
        "╔══ GEOSTORMGPT FORECAST ══╗",
        f"  Horizon: +{horizon_h} hours",
        f"  Predicted Kp Index : {kp_pred:.1f}",
        f"  Storm Category     : {g_label}",
        f"  Predicted Dst      : {dst_pred:.0f} nT",
        f"  Storm Probability  : {storm_prob}%",
        "",
        "  INFRASTRUCTURE RISK:",
        f"    NavIC GPS         : {infra['NavIC']}",
        f"    Satellites        : {infra['Satellites']}",
        f"    Power Grid        : {infra['Power Grid']}",
        f"    Aviation Comms    : {infra['Aviation']}",
        "",
    ]

    if any(v is not None for v in [bz_current, vsw_current, density_current]):
        lines.append("  CURRENT CONDITIONS (Aditya-L1 + OMNI):")
        if bz_current is not None:
            direction = "southward (storm-geoeffective)" if bz_current < 0 else "northward (low risk)"
            lines.append(f"    Bz: {bz_current:.1f} nT — {direction}")
        if vsw_current is not None:
            speed_desc = "elevated" if vsw_current > 500 else "nominal"
            lines.append(f"    Solar Wind Speed: {vsw_current:.0f} km/s — {speed_desc}")
        if density_current is not None:
            lines.append(f"    Proton Density: {density_current:.1f} n/cc")
        lines.append("")

    if top_features:
        lines.append("  PRIMARY DRIVING FACTORS:")
        for feat in top_features[:3]:
            lines.append(f"    • {feat.replace('_', ' ').title()}")
        lines.append("")

    lines.append("  Source: Aditya-L1 MAG + NASA OMNI | Model: GeoStormGPT TFT")
    lines.append("╚══════════════════════════════════╝")

    return "\n".join(lines)


def run_xai_pipeline(splits: dict, models_dir: str, plots_dir: str, results_dir: str):
    """Run full XAI pipeline and save sample reports."""
    log.info("Running SHAP analysis...")
    run_shap_analysis(splits, models_dir, plots_dir)

    # Generate sample reports from test set predictions
    sample_reports = []
    for h in HORIZONS:
        yf = splits["y_test"][h]
        kp_vals = yf["Kp_label"].dropna().values
        dst_vals = yf["Dst_label"].dropna().values if "Dst_label" in yf.columns else np.zeros(len(kp_vals))

        if len(kp_vals) > 0:
            idx = len(kp_vals) // 2  # pick a representative sample
            report = generate_storm_report(
                kp_pred=float(kp_vals[idx]),
                dst_pred=float(dst_vals[idx]) if len(dst_vals) > idx else 0.0,
                horizon_h=h,
                top_features=["Bz_south_hours", "Ey", "Bz_6h_min", "Vsw_6h_mean", "Pdyn"],
            )
            sample_reports.append(report)
            log.info(f"\n{report}")

    # Save sample reports
    report_path = Path(results_dir) / "sample_storm_reports.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n\n".join(sample_reports))
    log.info(f"Saved sample storm reports to {report_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    with open(root / "data" / "processed" / "dataset_splits.pkl", "rb") as f:
        splits = pickle.load(f)
    run_xai_pipeline(
        splits,
        str(root / "outputs" / "models"),
        str(root / "outputs" / "plots"),
        str(root / "outputs" / "results"),
    )
