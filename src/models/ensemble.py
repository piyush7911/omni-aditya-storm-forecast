"""
Learned stacking ensemble: a non-negative Ridge meta-learner fitted on the
base models' VALIDATION predictions, then applied to their TEST predictions.

Reads oof_predictions.pkl (written by baseline.py), updates baseline_results.json
with 'stack_*' metrics.
"""

import numpy as np
import json
import pickle
import logging
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

log = logging.getLogger(__name__)

BASE = ["xgb", "lgb", "cat", "hgb", "et"]


def _metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) < 2:
        return {}
    corr = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-9 else 0.0
    return {
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": float(r2_score(yt, yp)),
        "CORR": corr,
    }


def build_stack(models_dir: str) -> dict:
    out = Path(models_dir)
    with open(out / "oof_predictions.pkl", "rb") as f:
        oof = pickle.load(f)
    with open(out / "baseline_results.json") as f:
        results = json.load(f)

    for key, d in oof.items():       # key like "h6_Kp"
        h = key.split("_")[0][1:]
        tag = key.split("_")[1]

        # Validation stack matrix (fit meta-learner here)
        Xv = np.column_stack([d[f"{m}_val"] for m in BASE])
        yv = d["y_val"]
        mv = ~np.isnan(yv)
        # Test stack matrix (apply)
        Xt = np.column_stack([d[m] for m in BASE])
        yt = d["y_true"]

        if mv.sum() < 10:
            continue

        meta = Ridge(alpha=1.0, positive=True)   # non-negative weights → sensible blend
        meta.fit(Xv[mv], yv[mv])
        pred = meta.predict(Xt)
        if tag == "Kp":
            pred = np.clip(pred, 0, 9)

        res = _metrics(yt, pred)
        for k, v in res.items():
            results[f"stack_h{h}_{tag}_{k}"] = v
        weights = dict(zip(BASE, meta.coef_.round(3)))
        log.info(f"STACK h={h}h {tag}: MAE={res.get('MAE',0):.3f} "
                 f"R2={res.get('R2',0):.3f} | weights={weights}")

        with open(out / f"stack_{tag.lower()}_h{h}.pkl", "wb") as f:
            pickle.dump(meta, f)

    with open(out / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    log.info("Stacking complete — results updated")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    build_stack(str(root / "outputs" / "models"))
