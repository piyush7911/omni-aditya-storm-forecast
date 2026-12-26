"""
Tree-model trainer for 6h/12h Kp & Dst geomagnetic storm forecasting.

Models per (horizon, target):
  - XGBoost, LightGBM, CatBoost, HistGradientBoosting, ExtraTrees (storm-weighted)
  - Ensemble  = simple mean blend of all 5 base learners
  - Persistence baseline (predict current value) — the bar every model must beat

Validation predictions are saved to oof_predictions.pkl so a non-negative Ridge
stacking meta-learner can be fitted afterwards (see ensemble.py).
"""

import numpy as np
import pickle
import logging
import json
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.dataset.constructor import storm_sample_weights

log = logging.getLogger(__name__)

# Tuned defaults for geomagnetic forecasting (deep trees, slow LR, strong subsample)
XGB_PARAMS = dict(
    n_estimators=800, max_depth=8, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    reg_lambda=1.0, reg_alpha=0.1,
    tree_method="hist", device="cpu", eval_metric="mae",
    early_stopping_rounds=40, verbosity=0, random_state=42,
)
LGB_PARAMS = dict(
    n_estimators=900, max_depth=9, num_leaves=80, learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    min_child_samples=30, reg_lambda=1.0, reg_alpha=0.1,
    verbose=-1, random_state=42,
)


def _load_tuned(out_dir, model, tag, h, default):
    """Load per-(model,target,horizon) Optuna params: best_{model}_{tag}_h{h}.json.
    Falls back to the legacy best_lgb_params.json, then to defaults."""
    out = Path(out_dir)
    for fname in (f"best_{model}_{tag}_h{h}.json",
                  "best_lgb_params.json" if model == "lgb" else None):
        if fname and (out / fname).exists():
            with open(out / fname) as f:
                tuned = json.load(f)
            params = dict(default)
            params.update(tuned)
            return params
    return default


CAT_PARAMS = dict(
    iterations=900, depth=8, learning_rate=0.03,
    l2_leaf_reg=3.0, subsample=0.8,
    loss_function="MAE", random_seed=42, verbose=False,
)
# Algorithmically diverse learners (decorrelated from the boosting trio → stronger stack)
HGB_PARAMS = dict(
    max_iter=700, max_depth=None, max_leaf_nodes=63, learning_rate=0.05,
    l2_regularization=1.0, max_bins=255, early_stopping=True,
    validation_fraction=0.1, n_iter_no_change=40, random_state=42,
)
ET_PARAMS = dict(
    n_estimators=400, max_depth=24, min_samples_leaf=5,
    max_features=0.5, n_jobs=-1, random_state=42,
)


def _reg_metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) < 2:
        return {}
    from scipy.stats import pearsonr
    corr = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-9 else 0.0
    return {
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": float(r2_score(yt, yp)),
        "CORR": corr,
    }


def _persistence(splits, feat_name):
    """Persistence baseline: predict future = current value. Unscale Kp_now/Dst_now."""
    fcols = splits["feature_cols"]
    if feat_name not in fcols:
        return None
    j = fcols.index(feat_name)
    scaler = splits["scaler"]
    mean_j, scale_j = scaler.mean_[j], scaler.scale_[j]
    return splits["X_test"][:, j] * scale_j + mean_j


def _train_one(model_name, X_tr, y_tr, X_va, y_va, w_tr, lgb_params, cat_params):
    """Train a single regressor with early stopping + sample weights."""
    if model_name == "xgb":
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=w_tr,
              eval_set=[(X_va, y_va)], verbose=False)
    elif model_name == "lgb":
        m = lgb.LGBMRegressor(**lgb_params)
        m.fit(X_tr, y_tr, sample_weight=w_tr,
              eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)])
    elif model_name == "cat":
        m = CatBoostRegressor(**cat_params)
        m.fit(X_tr, y_tr, sample_weight=w_tr,
              eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
    elif model_name == "hgb":
        m = HistGradientBoostingRegressor(**HGB_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=w_tr)
    else:  # et — ExtraTrees (bagging, decorrelated from boosting)
        m = ExtraTreesRegressor(**ET_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=w_tr)
    return m


def train_baselines(splits: dict, out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_va, X_te = splits["X_train"], splits["X_val"], splits["X_test"]
    horizons = splits["horizons"]
    results = {}
    oof = {}  # store test predictions for stacking

    for h in horizons:
        y_tr_df, y_va_df, y_te_df = splits["y_train"][h], splits["y_val"][h], splits["y_test"][h]

        for target, persist_feat in [("Kp_label", "Kp_now"), ("Dst_label", "Dst_now")]:
            if target not in y_tr_df.columns:
                continue
            tag = "Kp" if target == "Kp_label" else "Dst"

            y_tr = y_tr_df[target].values
            y_va = y_va_df[target].values
            y_te = y_te_df[target].values

            # Valid (non-NaN) training rows
            m_tr = ~np.isnan(y_tr)
            m_va = ~np.isnan(y_va)

            # Storm-aware sample weights
            if tag == "Kp":
                w_tr = storm_sample_weights(y_tr[m_tr])
            else:
                # weight by depth of Dst depression
                w_tr = 1.0 + np.clip(-y_tr[m_tr], 0, 300) / 30.0

            # Per-(target,horizon) tuned params for LGB and CatBoost
            lgb_params = _load_tuned(out_dir, "lgb", tag, h, LGB_PARAMS)
            cat_params = _load_tuned(out_dir, "cat", tag, h, CAT_PARAMS)

            preds = {}       # test predictions
            preds_val = {}   # validation predictions (for stacking meta-learner)
            clip = (lambda a: np.clip(a, 0, 9)) if tag == "Kp" else (lambda a: a)
            for model_name in ["xgb", "lgb", "cat", "hgb", "et"]:
                m = _train_one(model_name, X_tr[m_tr], y_tr[m_tr],
                               X_va[m_va], y_va[m_va], w_tr, lgb_params, cat_params)
                preds[model_name]     = clip(m.predict(X_te))
                preds_val[model_name] = clip(m.predict(X_va))
                res = _reg_metrics(y_te, preds[model_name])
                for k, v in res.items():
                    results[f"{model_name}_h{h}_{tag}_{k}"] = v
                log.info(f"{model_name} h={h}h {tag}: MAE={res.get('MAE',0):.3f} R2={res.get('R2',0):.3f}")
                with open(out / f"{model_name}_{tag.lower()}_h{h}.pkl", "wb") as f:
                    pickle.dump(m, f)

            # ── Ensemble: simple mean of all 5 base models ──
            ens = clip(np.mean([preds[m] for m in preds], axis=0))
            res = _reg_metrics(y_te, ens)
            for k, v in res.items():
                results[f"ens_h{h}_{tag}_{k}"] = v
            log.info(f"ENSEMBLE h={h}h {tag}: MAE={res.get('MAE',0):.3f} R2={res.get('R2',0):.3f}")
            oof[f"h{h}_{tag}"] = {"y_true": y_te, "y_val": y_va}
            for mname in preds:
                oof[f"h{h}_{tag}"][mname] = preds[mname]
                oof[f"h{h}_{tag}"][f"{mname}_val"] = preds_val[mname]

            # ── Persistence baseline ──
            pers = _persistence(splits, persist_feat)
            if pers is not None:
                res = _reg_metrics(y_te, pers)
                for k, v in res.items():
                    results[f"persist_h{h}_{tag}_{k}"] = v
                log.info(f"PERSISTENCE h={h}h {tag}: MAE={res.get('MAE',0):.3f} R2={res.get('R2',0):.3f}")

    with open(out / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out / "oof_predictions.pkl", "wb") as f:
        pickle.dump(oof, f)
    log.info(f"Saved {len(results)} metrics to baseline_results.json")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(__file__).parent.parent.parent
    from src.dataset.constructor import load_baseline_splits
    splits = load_baseline_splits(str(root / "data" / "processed"))
    train_baselines(splits, str(root / "outputs" / "models"))
