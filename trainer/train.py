"""Train physics + LightGBM-residual ensemble with quantile heads.

Outputs:
  /var/lib/bookos-ai/model_median.txt   (LightGBM booster, residual median)
  /var/lib/bookos-ai/model_p10.txt
  /var/lib/bookos-ai/model_p90.txt
  /var/lib/bookos-ai/model_meta.json    (feature order, version, metrics)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from dataset import FEATURES, build
from physics import baseline_minutes, residual_target

OUT_DIR = Path("/var/lib/bookos-ai")
MODEL_VERSION = 1
N_TRIALS = 40


@dataclass
class TrainResult:
    mae: float
    mae_physics_only: float
    p10_coverage: float  # fraction of y inside [p10, p90]
    n_train: int
    n_test: int


def _split(ts, X, y_res):
    # last 20% by time as holdout
    cut = ts.quantile(0.8)
    train_mask = ts <= cut
    return (X[train_mask], y_res[train_mask],
            X[~train_mask], y_res[~train_mask])


def _objective(trial: optuna.Trial, X, y_res, y_true, y_phys, ts):
    params = {
        "objective": "regression_l1",
        "metric": "l1",
        "verbosity": -1,
        "boosting_type": "gbdt",
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    }
    tscv = TimeSeriesSplit(n_splits=4)
    scores = []
    for tr_idx, va_idx in tscv.split(X):
        dtr = lgb.Dataset(X.iloc[tr_idx], y_res.iloc[tr_idx])
        dva = lgb.Dataset(X.iloc[va_idx], y_res.iloc[va_idx], reference=dtr)
        booster = lgb.train(
            params, dtr,
            num_boost_round=2000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred_res = booster.predict(X.iloc[va_idx])
        pred = pred_res + y_phys[va_idx]
        scores.append(mean_absolute_error(y_true.iloc[va_idx], pred))
    return float(np.mean(scores))


def _fit_quantile(X_tr, y_tr, X_va, y_va, alpha: float, base_params: dict):
    p = dict(base_params)
    p["objective"] = "quantile"
    p["alpha"] = alpha
    p["metric"] = "quantile"
    dtr = lgb.Dataset(X_tr, y_tr)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    return lgb.train(
        p, dtr,
        num_boost_round=3000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )


def train(db_path: str, out_dir: Path = OUT_DIR) -> TrainResult:
    X, y, ts = build(db_path)
    y_phys = baseline_minutes(X.assign(level=X["level"], power_uw=X["power_uw"],
                                       energy_uwh=X["energy_uwh"]))
    y_res = pd.Series(residual_target(y, y_phys), index=y.index)

    # tune on residual
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda t: _objective(t, X, y_res, y, y_phys, ts),
        n_trials=N_TRIALS,
        show_progress_bar=False,
    )
    best = study.best_params
    base_params = {
        "objective": "regression_l1",
        "metric": "l1",
        "verbosity": -1,
        "boosting_type": "gbdt",
        **best,
    }

    cut = ts.quantile(0.8)
    tr = ts <= cut
    va = ~tr
    X_tr, y_tr_res = X[tr], y_res[tr]
    X_va, y_va_res = X[va], y_res[va]
    y_va_true = y[va]
    y_va_phys = y_phys[va.to_numpy()]

    dtr = lgb.Dataset(X_tr, y_tr_res)
    dva = lgb.Dataset(X_va, y_va_res, reference=dtr)
    median = lgb.train(
        base_params, dtr,
        num_boost_round=3000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )

    p10 = _fit_quantile(X_tr, y_tr_res, X_va, y_va_res, 0.10, base_params)
    p90 = _fit_quantile(X_tr, y_tr_res, X_va, y_va_res, 0.90, base_params)

    pred = median.predict(X_va) + y_va_phys
    mae = float(mean_absolute_error(y_va_true, pred))
    mae_phys = float(mean_absolute_error(y_va_true, y_va_phys))
    lo = p10.predict(X_va) + y_va_phys
    hi = p90.predict(X_va) + y_va_phys
    coverage = float(((y_va_true >= lo) & (y_va_true <= hi)).mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    median.save_model(str(out_dir / "model_median.txt"))
    p10.save_model(str(out_dir / "model_p10.txt"))
    p90.save_model(str(out_dir / "model_p90.txt"))
    meta = {
        "version": MODEL_VERSION,
        "features": FEATURES,
        "target_level": 10,
        "mae_minutes": mae,
        "mae_physics_only": mae_phys,
        "p10_p90_coverage": coverage,
        "n_train": int(tr.sum()),
        "n_test": int(va.sum()),
        "best_params": best,
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return TrainResult(mae, mae_phys, coverage, int(tr.sum()), int(va.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/var/lib/bookos-ai/battery.db")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    r = train(args.db, Path(args.out))
    print(f"MAE={r.mae:.2f}min  physics_only={r.mae_physics_only:.2f}min  "
          f"coverage80={r.p10_coverage:.0%}  n_train={r.n_train} n_test={r.n_test}")
