import numpy as np
import pandas as pd
import pytest

import config
from src.features.build import add_calendar, add_lags
from src.models.baselines import HistoricalMean, SeasonalNaive
from src.models.evaluate import split

TZ = config.TZ


def _weekly_panel():
    ts = pd.date_range("2025-04-07", "2025-06-29 23:00", freq="h", tz=TZ)  # no DST change
    how = ts.day_of_week * 24 + ts.hour  # hour of week
    parts = [
        pd.DataFrame({"line": line, "timestamp": ts, "delay_minutes": (how * k) % 17})
        for line, k in [("YU", 1), ("BD", 3)]
    ]
    return add_lags(add_calendar(pd.concat(parts, ignore_index=True)))


def test_seasonal_naive_equals_lag168():
    panel = _weekly_panel()
    train, test = split(panel, pd.Timestamp("2025-06-02", tz=TZ))
    m = SeasonalNaive().fit(train)
    assert m.name == "seasonal_naive"
    np.testing.assert_array_equal(
        m.predict(test.drop(columns="delay_minutes")), test["delay_minutes"].to_numpy(float)
    )


def test_seasonal_naive_falls_back_when_lag168_missing():
    future = pd.DataFrame({"lag_168": [np.nan, np.nan, 4.0], "lag_336": [2.0, np.nan, 9.0]})
    np.testing.assert_array_equal(SeasonalNaive().predict(future), [2.0, 0.0, 4.0])


def _hm_frame():
    # 2 weeks, one line: Monday 08:00 values 4 and 10; every other hour 1.
    ts = pd.date_range("2025-04-07", "2025-04-20 23:00", freq="h", tz=TZ)
    y = np.ones(len(ts))
    mon8 = (ts.day_of_week == 0) & (ts.hour == 8)
    y[np.flatnonzero(mon8)] = [4, 10]
    return pd.DataFrame(
        {"line": "YU", "timestamp": ts, "delay_minutes": y, "dow": ts.day_of_week, "hour": ts.hour}
    )


def test_hist_mean_by_cell():
    train = _hm_frame()
    m = HistoricalMean().fit(train)
    assert m.name == "hist_mean"
    future = pd.DataFrame({"line": ["YU", "YU", "BD"], "dow": [0, 0, 0], "hour": [8, 9, 8]})
    pred = m.predict(future)
    assert pred[0] == pytest.approx(7.0)  # mean(4, 10)
    assert pred[1] == pytest.approx(1.0)
    assert pred[2] == pytest.approx(train["delay_minutes"].mean())  # unseen line: overall mean


def test_hist_mean_unseen_cell_uses_line_mean():
    train = _hm_frame()
    train = train[~((train["dow"] == 6) & (train["hour"] == 23))]  # remove one cell
    m = HistoricalMean().fit(train)
    pred = m.predict(pd.DataFrame({"line": ["YU"], "dow": [6], "hour": [23]}))
    assert pred[0] == pytest.approx(train["delay_minutes"].mean())


def test_predictions_non_negative():
    panel = _weekly_panel()
    train, test = split(panel, pd.Timestamp("2025-06-02", tz=TZ))
    future = test.drop(columns="delay_minutes")
    for m in (SeasonalNaive(), HistoricalMean()):
        p = m.fit(train).predict(future)
        assert len(p) == len(future)
        assert np.isfinite(p).all() and (p >= 0).all()
