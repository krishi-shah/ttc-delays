"""Rolling-origin backtest: origins, train/test split, metrics and summaries.

Every forecaster sees training rows strictly before the origin (minus the COVID window) and
predicts the following local week. A week is 7 calendar days, so 167 or 169 hours when the
clocks change.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import pandas as pd

import config
from src.features.build import LAG_COLS

TZ = config.TZ
TARGET = "delay_minutes"
NAIVE = "seasonal_naive"


class Forecaster(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> Forecaster: ...

    def predict(self, future: pd.DataFrame) -> np.ndarray: ...


def _local_midnight(date: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(date.date()).tz_localize(TZ)


def make_origins(
    last_ts: pd.Timestamp,
    n_folds: int = config.N_FOLDS,
    step_days: int = config.FOLD_STEP_DAYS,
    horizon_h: int = config.HORIZON_H,
) -> list[pd.Timestamp]:
    """Monday 00:00 local origins, the latest being the last whose full week ends by `last_ts`,
    then every `step_days` calendar days back."""
    end = (last_ts + pd.Timedelta(hours=1)).tz_convert(TZ).tz_localize(None)
    latest = (end - pd.Timedelta(hours=horizon_h)).normalize()
    latest -= pd.Timedelta(days=latest.day_of_week)
    origins = [_local_midnight(latest - pd.Timedelta(days=step_days * k)) for k in range(n_folds)]
    origins = sorted(origins)
    if origins[-1] - origins[0] > pd.Timedelta(days=365):
        raise ValueError("origins span more than 365 days; reduce n_folds or step_days")
    return origins


def _week_end(origin: pd.Timestamp) -> pd.Timestamp:
    return _local_midnight(origin.tz_localize(None) + pd.Timedelta(days=7))


def in_covid_window(ts: pd.Series) -> pd.Series:
    local = ts.dt.tz_convert(TZ).dt.tz_localize(None)
    a, b = config.COVID_EXCLUDE
    return (local >= pd.Timestamp(a)) & (local < pd.Timestamp(b) + pd.Timedelta(days=1))


def split(panel: pd.DataFrame, origin: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = panel["timestamp"]
    train = panel[(ts < origin) & ~in_covid_window(ts)]
    test = panel[(ts >= origin) & (ts < _week_end(origin))]
    # On a 169-hour (fall-back) week, the last hour's 168 h lags would read the test week itself.
    reach = test["timestamp"] >= origin + pd.Timedelta(hours=config.HORIZON_H)
    lag_cols = [c for c in LAG_COLS if c in test.columns]
    if reach.any() and lag_cols:
        test = test.copy()
        test.loc[reach, lag_cols] = np.nan
    return train, test


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def skill(mae_model: float, mae_naive: float) -> float:
    """1 - MAE ratio: positive means better than the naive baseline."""
    return 1.0 - mae_model / mae_naive


def backtest(
    models: Sequence[Forecaster], panel: pd.DataFrame, origins: Sequence[pd.Timestamp]
) -> pd.DataFrame:
    """Fit each model per origin and predict the next week. `predict` never sees the target.
    Models exposing `predict_interval(future) -> (lo, hi)` also get yhat_lo / yhat_hi."""
    out = []
    for origin in origins:
        train, test = split(panel, origin)
        future = test.drop(columns=[TARGET, "incident_count"], errors="ignore")
        for model in models:
            model.fit(train)
            res = pd.DataFrame(
                {
                    "model": model.name,
                    "line": test["line"].astype(str).to_numpy(),
                    "origin": origin,
                    "timestamp": test["timestamp"].to_numpy(),
                    "y": test[TARGET].to_numpy(dtype=float),
                    "yhat": np.clip(np.asarray(model.predict(future), float), 0, None),
                }
            )
            if hasattr(model, "predict_interval"):
                lo, hi = model.predict_interval(future)
                res["yhat_lo"] = np.clip(np.asarray(lo, float), 0, None)
                res["yhat_hi"] = np.clip(np.asarray(hi, float), 0, None)
            out.append(res)
    preds = pd.concat(out, ignore_index=True)
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True).dt.tz_convert(TZ)
    return preds


def summarize(preds: pd.DataFrame, naive: str = NAIVE) -> pd.DataFrame:
    """MAE / RMSE per model and line plus pooled `line == "ALL"`, with MAE skill vs `naive`."""
    both = pd.concat([preds, preds.assign(line="ALL")], ignore_index=True)
    rows = [
        {
            "model": model,
            "line": line,
            "mae": mae(g["y"], g["yhat"]),
            "rmse": rmse(g["y"], g["yhat"]),
            "n_folds": int(g["origin"].nunique()),
        }
        for (model, line), g in both.groupby(["model", "line"], sort=False)
    ]
    s = pd.DataFrame(rows)
    base = s[s["model"] == naive].set_index("line")["mae"]
    s["mae_skill_vs_naive"] = [
        skill(m, base[ln]) if ln in base.index else np.nan
        for m, ln in zip(s["mae"], s["line"], strict=True)
    ]
    order = {ln: i for i, ln in enumerate([*config.FORECAST_LINES, "ALL"])}
    s = s.sort_values(["model", "line"], key=lambda c: c.map(order) if c.name == "line" else c)
    return s[["model", "line", "mae", "rmse", "mae_skill_vs_naive", "n_folds"]].reset_index(
        drop=True
    )
