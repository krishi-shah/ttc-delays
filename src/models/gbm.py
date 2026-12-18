"""Global LightGBM forecaster: Tweedie point model plus q10 / q90 quantile models."""

from __future__ import annotations

from collections.abc import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from src.features.build import FEATURES

TARGET = "delay_minutes"
EARLY_STOP_WEEKS = 4
EARLY_STOP_ROUNDS = 50


def interval_coverage(y, lo, hi) -> float:
    """Share of actuals inside [lo, hi]."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


class LGBMForecaster:
    """One model across lines. Early stopping on the last 4 training weeks picks the number of
    trees; each model is then refit on all training rows with that count, so the most recent
    weeks (the most informative for the next one) are not held out of the final model."""

    def __init__(
        self,
        name: str = "lightgbm",
        objective: str = "tweedie",
        tweedie_variance_power: float = 1.3,
        quantiles: Sequence[float] = (0.1, 0.9),
        n_estimators: int = 600,
    ):
        self.name = name
        self.objective = objective
        self.tweedie_variance_power = tweedie_variance_power
        self.quantiles = tuple(quantiles)
        self.n_estimators = n_estimators

    def _params(self, objective: str, alpha: float | None = None) -> dict:
        p = {
            "objective": objective,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.9,
            "seed": config.SEED,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 4,
            "verbose": -1,
        }
        if objective == "tweedie":
            p["tweedie_variance_power"] = self.tweedie_variance_power
        if alpha is not None:
            p["alpha"] = alpha
        return p

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        X["line"] = pd.Categorical(X["line"].astype(str), categories=self.lines_)
        return X

    def _train_one(self, params: dict, X: pd.DataFrame, y: pd.Series, val: np.ndarray):
        best = self.n_estimators
        if val.any() and (~val).any():
            fit = lgb.Dataset(X[~val], y[~val], categorical_feature=["line"])
            valid = lgb.Dataset(X[val], y[val], categorical_feature=["line"], reference=fit)
            probe = lgb.train(
                params,
                fit,
                num_boost_round=self.n_estimators,
                valid_sets=[valid],
                callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)],
            )
            best = max(1, probe.best_iteration or self.n_estimators)
        full = lgb.Dataset(X, y, categorical_feature=["line"])
        return lgb.train(params, full, num_boost_round=best), best

    def fit(self, train: pd.DataFrame) -> LGBMForecaster:
        self.lines_ = sorted(train["line"].astype(str).unique())
        X, y = self._X(train), train[TARGET].astype(float)
        local = train["timestamp"].dt.tz_convert(config.TZ).dt.tz_localize(None)
        start_val = local.max() + pd.Timedelta(hours=1) - pd.Timedelta(weeks=EARLY_STOP_WEEKS)
        val = (local >= start_val).to_numpy()
        self.booster_, self.best_iteration_ = self._train_one(
            self._params(self.objective), X, y, val
        )
        self.quantile_models_ = {
            q: self._train_one(self._params("quantile", q), X, y, val)[0] for q in self.quantiles
        }
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        return np.clip(self.booster_.predict(self._X(future)), 0, None)

    def predict_interval(self, future: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = self._X(future)
        preds = np.vstack([self.quantile_models_[q].predict(X) for q in self.quantiles])
        lo = np.clip(preds.min(axis=0), 0, None)
        hi = np.clip(preds.max(axis=0), 0, None)
        return lo, hi
