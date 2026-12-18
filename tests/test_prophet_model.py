import numpy as np
import pandas as pd
import pytest

import config
from src.features.build import add_calendar
from src.models.evaluate import split
from src.models.prophet_model import REGRESSORS, ProphetForecaster

TZ = config.TZ


def _panel():
    """5 weeks, two lines, daily + weekly pattern, a weather gap and the 2025 spring DST change."""
    ts = pd.date_range("2025-02-10", "2025-03-16 23:00", freq="h", tz=TZ)
    rng = np.random.default_rng(config.SEED)
    parts = []
    for line, scale in [("YU", 3.0), ("BD", 1.0)]:
        base = scale * (1 + (ts.hour.isin([7, 8, 17, 18])) + (ts.day_of_week < 5))
        parts.append(
            pd.DataFrame(
                {
                    "line": line,
                    "timestamp": ts,
                    "delay_minutes": rng.poisson(base),
                    "temp_c": rng.normal(-3, 5, len(ts)),
                    "precip_mm": rng.exponential(0.2, len(ts)),
                    "snow_on_ground_cm": np.where(ts.day < 5, np.nan, 5.0),
                    "snowstorm_day": (ts.day == 20).astype("int8"),
                }
            )
        )
    return add_calendar(pd.concat(parts, ignore_index=True))


@pytest.mark.slow
def test_prophet_fits_and_predicts_shape():
    panel = _panel()
    train, test = split(panel, pd.Timestamp("2025-03-03", tz=TZ))  # week holds 2025-03-09: 167 h
    future = test.drop(columns="delay_minutes")
    m = ProphetForecaster().fit(train)
    assert m.name == "prophet"
    pred = m.predict(future)
    assert len(pred) == len(future) == 2 * 167
    assert np.isfinite(pred).all() and (pred >= 0).all()
    # Learned level differs by line (YU about 3x BD).
    yu = pred[future["line"].to_numpy() == "YU"].mean()
    bd = pred[future["line"].to_numpy() == "BD"].mean()
    assert yu > 2 * bd


@pytest.mark.slow
def test_prophet_uses_only_last_max_weeks():
    panel = _panel()
    train, _ = split(panel, pd.Timestamp("2025-03-17", tz=TZ))
    m = ProphetForecaster(max_train_weeks=2).fit(train)
    first = m.train_start_["YU"]
    assert first == pd.Timestamp("2025-03-03")  # exactly 2 local weeks before the origin
    assert set(REGRESSORS) == {
        "temp_c",
        "precip_mm",
        "snow_on_ground_cm",
        "snowstorm_day",
        "is_holiday",
    }
