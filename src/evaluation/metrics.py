"""
Unified evaluation: loads all model results, computes comprehensive metrics,
generates comparison tables and plots.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

log = logging.getLogger(__name__)

HORIZONS = [6, 12]
MODELS = ["persist", "xgb", "lgb", "cat", "hgb", "et", "ens", "stack"]
PALETTE = {
    "persist": "#888888",
    "xgb": "#e6a817",
    "lgb": "#2ca02c",
    "cat": "#1f77b4",
    "hgb": "#17becf",
    "et": "#9467bd",
    "ens": "#ff7f0e",
    "stack": "#d62728",
}


def load_all_results(models_dir: str) -> dict:
    models_path = Path(models_dir)
    fpath = models_path / "baseline_results.json"
    if fpath.exists():
        with open(fpath) as f:
            return json.load(f)
    return {}


def results_to_table(all_results: dict, metric: str = "MAE", target: str = "Kp") -> pd.DataFrame:
    """Build model × horizon comparison table for given metric and target."""
    rows = []
    for model in MODELS:
        row = {"Model": model.upper()}
        for h in HORIZONS:
            key = f"{model}_h{h}_{target}_{metric}"
            row[f"{h}h"] = all_results.get(key, np.nan)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def _bar_panel(all_results, target, metric, ylabel, fname, out_dir, fmt="{:.2f}", hline=None):
    """Generic grouped bar chart: models on x, one panel per horizon."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(7 * len(HORIZONS), 5), squeeze=False)
    fig.suptitle(f"{target} Forecasting — {ylabel} (hard test 2024–2025)", fontsize=14)
    for ax, h in zip(axes[0], HORIZONS):
        data = {m.upper(): all_results[f"{m}_h{h}_{target}_{metric}"]
                for m in MODELS if f"{m}_h{h}_{target}_{metric}" in all_results}
        if not data:
            continue
        colors = [PALETTE.get(m.lower(), "#333") for m in data]
        bars = ax.bar(list(data), list(data.values()), color=colors, alpha=0.88)
        ax.set_title(f"Horizon +{h}h")
        ax.set_ylabel(ylabel)
        if hline is not None:
            ax.axhline(hline, ls="--", color="red", lw=1, alpha=0.6)
        for bar, val in zip(bars, data.values()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    fmt.format(val), ha="center", va="bottom", fontsize=9)
        ax.tick_params(axis="x", rotation=45)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved {fname}")


def plot_metric_comparison(all_results: dict, out_dir: str):
    # Headline: correlation (our key metric), plus MAE
    _bar_panel(all_results, "Kp", "CORR", "Correlation", "kp_correlation_comparison.png",
               out_dir, fmt="{:.3f}", hline=0.90)
    _bar_panel(all_results, "Kp", "MAE", "MAE", "kp_mae_comparison.png", out_dir)


def plot_dst_comparison(all_results: dict, out_dir: str):
    _bar_panel(all_results, "Dst", "CORR", "Correlation", "dst_correlation_comparison.png",
               out_dir, fmt="{:.3f}", hline=0.90)
    _bar_panel(all_results, "Dst", "MAE", "MAE (nT)", "dst_mae_comparison.png", out_dir, fmt="{:.1f}")


def plot_r2_heatmap(all_results: dict, out_dir: str):
    out = Path(out_dir)
    kp_table  = results_to_table(all_results, "R2", "Kp")
    dst_table = results_to_table(all_results, "R2", "Dst")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for ax, table, title in [
        (ax1, kp_table, "R² — Kp Forecasting"),
        (ax2, dst_table, "R² — Dst Forecasting"),
    ]:
        mask = table.isna()
        sns.heatmap(table.astype(float), ax=ax, annot=True, fmt=".2f",
                    cmap="RdYlGn", vmin=-0.2, vmax=1.0,
                    mask=mask, linewidths=0.5, cbar_kws={"shrink": 0.8})
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Forecast Horizon (hours)")
        ax.set_ylabel("Model")

    plt.tight_layout()
    plt.savefig(out / "r2_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved r2_heatmap.png")


def save_summary_table(all_results: dict, out_dir: str):
    out = Path(out_dir)
    rows = []
    for model in MODELS:
        for h in HORIZONS:
            for target in ["Kp", "Dst"]:
                row = {"Model": model.upper(), "Horizon_h": h, "Target": target}
                for m in ["MAE", "RMSE", "R2", "CORR"]:
                    key = f"{model}_h{h}_{target}_{m}"
                    row[m] = all_results.get(key, np.nan)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_model_metrics.csv", index=False)
    log.info(f"Saved all_model_metrics.csv with {len(df)} rows")
    return df


def run_full_evaluation(models_dir: str, plots_dir: str, results_dir: str):
    all_results = load_all_results(models_dir)
    if not all_results:
        log.warning("No model results found yet")
        return

    log.info(f"Loaded {len(all_results)} metric values")

    plot_metric_comparison(all_results, plots_dir)
    plot_dst_comparison(all_results, plots_dir)
    plot_r2_heatmap(all_results, plots_dir)
    save_summary_table(all_results, results_dir)

    # Print summary
    print("\n" + "="*60)
    print("GEOSTORMGPT — MODEL EVALUATION SUMMARY (hard test 2024-2025)")
    print("="*60)
    print("\nKp Forecasting — Correlation (higher is better):")
    print(results_to_table(all_results, "CORR", "Kp").to_string(float_format="{:.3f}".format))
    print("\nKp Forecasting — MAE (lower is better):")
    print(results_to_table(all_results, "MAE", "Kp").to_string(float_format="{:.3f}".format))
    print("\nDst Forecasting — Correlation:")
    print(results_to_table(all_results, "CORR", "Dst").to_string(float_format="{:.3f}".format))
    print("\nDst Forecasting — MAE (nT):")
    print(results_to_table(all_results, "MAE", "Dst").to_string(float_format="{:.2f}".format))
    print("="*60 + "\n")

    return all_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    run_full_evaluation(
        str(root / "outputs" / "models"),
        str(root / "outputs" / "plots"),
        str(root / "outputs" / "results"),
    )
