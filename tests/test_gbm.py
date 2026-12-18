import numpy as np
import pandas as pd
import pytest

import config
from src.features.build import FEATURES, add_calendar, add_lags
from src.models.evaluate import mae, split
from src.models.gbm import LGBMForecaster, interval_coverage

TZ = config.TZ


@pytest.fixture(scope="module")
def panel():
    """10 weeks, two lines; target = 5 x rush hour + Poisson noise, all FEATURES present."""
    ts = pd.date_range("2025-04-07", "2025-06-15 23:00", freq="h", tz=TZ)
    rng = np.random.default_rng(config.SEED)
    rush = (ts.hour.isin([7, 8, 16, 17, 18]) & (ts.day_of_week < 5)).astype(int)
    parts = [
        pd.DataFrame(
            {
                "line": line,
                "timestamp": ts,
                "delay_minutes": 5 * rush * scale + rng.poisson(0.5, len(ts)),
                "incident_count": 0,
                "temp_c": rng.normal(12, 5, len(ts)),
                "precip_mm": 0.0,
                "snow_on_ground_cm": 0.0,
                "snowstorm_day": 0,
                "extreme_cold": 0,
                "game_in_progress": 0,
                "hours_to_event_start": np.nan,
                "hours_since_event_end": np.nan,
            }
        )
        for line, scale in [("YU", 2), ("BD", 1)]
    ]
    return add_lags(add_calendar(pd.concat(parts, ignore_index=True)))


@pytest.fixture(scope="module")
def fitted(panel):
    train, test = split(panel, pd.Timestamp("2025-06-09", tz=TZ))
    future = test.drop(columns=["delay_minutes", "incident_count"])
    return LGBMForecaster().fit(train), test, future


def test_panel_fixture_has_all_features(panel):
    assert set(FEATURES) <= set(panel.columns)


def test_gbm_beats_zero_on_signal(fitted):
    m, test, future = fitted
    pred = m.predict(future)
    assert m.name == "lightgbm"
    assert len(pred) == len(future) and (pred >= 0).all()
    assert mae(test["delay_minutes"], pred) < 0.5 * mae(test["delay_minutes"], np.zeros(len(pred)))


def test_interval_ordered_and_nonneg(fitted):
    m, test, future = fitted
    lo, hi = m.predict_interval(future)
    assert len(lo) == len(hi) == len(future)
    assert (lo >= 0).all() and (hi >= lo).all()
    assert 0.5 <= interval_coverage(test["delay_minutes"], lo, hi) <= 1.0


def test_coverage_math():
    assert interval_coverage([1, 5, 9], [0, 0, 0], [4, 4, 10]) == pytest.approx(2 / 3)


def test_deterministic(panel):
    train, test = split(panel, pd.Timestamp("2025-06-09", tz=TZ))
    future = test.drop(columns=["delay_minutes", "incident_count"])
    a = LGBMForecaster().fit(train).predict(future)
    b = LGBMForecaster().fit(train).predict(future)
    np.testing.assert_array_equal(a, b)


def test_booster_exposed_with_feature_names(fitted):
    m, _, _ = fitted
    assert m.booster_.feature_name() == FEATURES
    assert 1 <= m.best_iteration_ <= 600


def test_predict_ignores_column_order_and_extra_columns(fitted):
    m, _, future = fitted
    shuffled = future[list(reversed(future.columns))].assign(extra=1)
    np.testing.assert_array_equal(m.predict(future), m.predict(shuffled))
