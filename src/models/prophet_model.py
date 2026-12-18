"""Prophet forecaster: one model per line on the most recent training weeks."""

from __future__ import annotations

import logging

import holidays
import numpy as np
import pandas as pd

import config

TARGET = "delay_minutes"
REGRESSORS = ["temp_c", "precip_mm", "snow_on_ground_cm", "snowstorm_day", "is_holiday"]


def _quiet() -> None:
    # Prophet resets its logger to INFO on import, so silence after importing it. Its warning
    # that 104 weeks is under 730 days is expected: PROPHET_MAX_TRAIN_WEEKS caps the history.
    for name in ("cmdstanpy", "prophet"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _ds(ts: pd.Series) -> pd.Series:
    """Naive local clock time, so daily seasonality stays aligned with the commute across DST."""
    return ts.dt.tz_convert(config.TZ).dt.tz_localize(None)


def _ontario_holidays(first_year: int, last_year: int) -> pd.DataFrame:
    cal = holidays.country_holidays("CA", subdiv="ON", years=range(first_year, last_year + 1))
    return pd.DataFrame({"holiday": list(cal.values()), "ds": pd.to_datetime(list(cal.keys()))})


class ProphetForecaster:
    def __init__(
        self, name: str = "prophet", max_train_weeks: int = config.PROPHET_MAX_TRAIN_WEEKS
    ):
        self.name = name
        self.max_train_weeks = max_train_weeks

    def fit(self, train: pd.DataFrame) -> ProphetForecaster:
        from prophet import Prophet

        _quiet()
        self.models_, self.medians_, self.train_start_ = {}, {}, {}
        # Last N local calendar weeks before the origin (the hour after the last training row).
        local = _ds(train["timestamp"])
        cutoff = local.max() + pd.Timedelta(hours=1) - pd.Timedelta(weeks=self.max_train_weeks)
        recent = train[local >= cutoff]
        lines = recent["line"].astype(str)
        for line in sorted(lines.unique()):
            g = recent[lines == line]
            med = g[REGRESSORS].median().fillna(0.0)
            df = g[REGRESSORS].fillna(med).assign(ds=_ds(g["timestamp"]), y=g[TARGET].astype(float))
            hol = _ontario_holidays(df["ds"].dt.year.min(), df["ds"].dt.year.max() + 1)
            m = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=True,
                holidays=hol,
                uncertainty_samples=0,
            )
            for r in REGRESSORS:
                m.add_regressor(r)
            self.models_[line] = m.fit(df)
            self.medians_[line] = med
            self.train_start_[line] = df["ds"].min()
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(future))
        lines = future["line"].astype(str).to_numpy()
        for line in np.unique(lines):
            mask = lines == line
            g = future[mask]
            if line not in self.models_:
                continue  # unseen line: predict 0
            df = g[REGRESSORS].fillna(self.medians_[line]).assign(ds=_ds(g["timestamp"]))
            out[mask] = self.models_[line].predict(df.reset_index(drop=True))["yhat"].to_numpy()
        return np.clip(out, 0, None)
