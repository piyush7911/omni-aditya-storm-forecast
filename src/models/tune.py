"""
Optuna hyperparameter tuning, per (target, horizon, model).

Tunes LightGBM and CatBoost on a time-ordered validation split with a
storm/depth-weighted MAE objective, and writes best params to
best_{model}_{target}_h{h}.json. baseline.py loads the matching file.

Run: python -m src.models.tune
"""

import numpy as np
import json
import logging
from pathlib import Path

import optuna
import lightgbm as lgb
from catboost import CatBoostRegressor

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.dataset.constructor import storm_sample_weights, load_baseline_splits

log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _weights(y, tag):
    if tag == "Kp":
        return storm_sample_weights(y)
    return 1.0 + np.clip(-y, 0, 300) / 30.0


def _clip(p, tag):
    return np.clip(p, 0, 9) if tag == "Kp" else p


def tune_one(splits, out_dir, model, target, horizon, n_trials=25):
    tag = "Kp" if target == "Kp_label" else "Dst"
    X_tr, X_va = splits["X_train"], splits["X_val"]
    y_tr = splits["y_train"][horizon][target].values
    y_va = splits["y_val"][horizon][target].values
    m_tr, m_va = ~np.isnan(y_tr), ~np.isnan(y_va)
    Xtr, ytr = X_tr[m_tr], y_tr[m_tr]
    Xva, yva = X_va[m_va], y_va[m_va]
    w_tr, w_va = _weights(ytr, tag), _weights(yva, tag)

    def objective(trial):
        if model == "lgb":
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 400, 1500),
                max_depth=trial.suggest_int("max_depth", 5, 12),
                num_leaves=trial.suggest_int("num_leaves", 31, 220),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                subsample_freq=1, verbose=-1, random_state=42,
            )
            m = lgb.LGBMRegressor(**params)
            m.fit(Xtr, ytr, sample_weight=w_tr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)])
        else:  # catboost
            params = dict(
                iterations=trial.suggest_int("iterations", 400, 1500),
                depth=trial.suggest_int("depth", 5, 10),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                loss_function="MAE", random_seed=42, verbose=False,
            )
            m = CatBoostRegressor(**params)
            m.fit(Xtr, ytr, sample_weight=w_tr, eval_set=(Xva, yva),
                  early_stopping_rounds=40, verbose=False)
        pred = _clip(m.predict(Xva), tag)
        return float(np.average(np.abs(pred - yva), weights=w_va))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    if model == "lgb":
        best.update(dict(subsample_freq=1, verbose=-1, random_state=42))
    else:
        best.update(dict(loss_function="MAE", random_seed=42, verbose=False))

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fname = f"best_{model}_{tag}_h{horizon}.json"
    with open(out / fname, "w") as f:
        json.dump(best, f, indent=2)
    log.info(f"{model} {tag} +{horizon}h tuned (wMAE={study.best_value:.4f}) -> {fname}")
    return best


def tune_all(splits, out_dir, n_trials=25):
    configs = [
        ("lgb", "Kp_label", 6), ("lgb", "Kp_label", 12),
        ("lgb", "Dst_label", 6), ("lgb", "Dst_label", 12),
        ("cat", "Dst_label", 6), ("cat", "Dst_label", 12),
    ]
    for model, target, h in configs:
        tune_one(splits, out_dir, model, target, h, n_trials=n_trials)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    root = Path(__file__).parent.parent.parent
    splits = load_baseline_splits(str(root / "data" / "processed"))
    tune_all(splits, str(root / "outputs" / "models"), n_trials=25)
    print("TUNE ALL DONE")
