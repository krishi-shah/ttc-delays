"""Baseline forecasters every other model must beat."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "delay_minutes"


class SeasonalNaive:
    """Same hour last week: `lag_168`, else `lag_336`, else 0.

    `lag_168` is missing only at the start of the data or on the last hour of a 169-hour
    (fall-back) test week, where the split masks it to avoid reading the test week.
    """

    def __init__(self, name: str = "seasonal_naive"):
        self.name = name

    def fit(self, train: pd.DataFrame) -> SeasonalNaive:
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        pred = future["lag_168"].fillna(future["lag_336"]).fillna(0.0)
        return np.clip(pred.to_numpy(dtype=float), 0, None)


class HistoricalMean:
    """Training mean by (line, day of week, hour); unseen cell -> line mean -> overall mean."""

    KEYS = ["line", "dow", "hour"]

    def __init__(self, name: str = "hist_mean"):
        self.name = name

    def fit(self, train: pd.DataFrame) -> HistoricalMean:
        t = train.assign(line=train["line"].astype(str))
        self.cell_ = t.groupby(self.KEYS)[TARGET].mean()
        self.line_ = t.groupby("line")[TARGET].mean()
        self.overall_ = float(t[TARGET].mean())
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        f = future.assign(line=future["line"].astype(str))
        idx = pd.MultiIndex.from_frame(f[self.KEYS])
        pred = pd.Series(self.cell_.reindex(idx).to_numpy(), index=f.index)
        pred = pred.fillna(f["line"].map(self.line_)).fillna(self.overall_)
        return np.clip(pred.to_numpy(dtype=float), 0, None)
