import numpy as np
import pandas as pd

import config
from src.features.build import WEATHER_COLS
from src.models.evaluate import backtest, climatology_weather, split

TZ = config.TZ


def _panel():
    ts = pd.date_range("2025-01-06", "2025-03-30 23:00", freq="h", tz=TZ)
    n = len(ts)
    df = pd.DataFrame(
        {
            "line": "YU",
            "timestamp": ts,
            "delay_minutes": 1.0,
            "incident_count": 0,
            # hour-of-week pattern, plus a big jump in the final (test) week
            "temp_c": ts.hour.to_numpy(float) + np.where(ts >= "2025-03-24", 100.0, 0.0),
            "precip_mm": 0.0,
            "snow_on_ground_cm": 0.0,
            "snowstorm_day": np.where(ts >= "2025-03-24", 1, 0).astype("int8"),
            "extreme_cold": 0,
            "dow": ts.day_of_week,
            "hour": ts.hour,
        }
    )
    return df.iloc[:n]


def test_climatology_weather_hides_the_test_weeks_weather():
    train, test = split(_panel(), pd.Timestamp("2025-03-24", tz=TZ))
    out = climatology_weather(train, test)
    # observed test temps are hour + 100; the climatology must be the training hour mean
    assert (out["temp_c"].to_numpy() == test["timestamp"].dt.hour.to_numpy()).all()
    assert (out["snowstorm_day"] == 0).all()
    assert (out["extreme_cold"] == (out["temp_c"] < config.EXTREME_COLD_C)).all()
    # nothing else changes
    keep = [c for c in test.columns if c not in WEATHER_COLS]
    pd.testing.assert_frame_equal(out[keep], test[keep])


class TempProbe:
    name = "probe"

    def fit(self, train):
        return self

    def predict(self, future):
        self.max_temp = float(future["temp_c"].max())
        return np.zeros(len(future))


def test_backtest_climatology_mode_feeds_models_no_observed_weather():
    origins = [pd.Timestamp("2025-03-24", tz=TZ)]
    probe = TempProbe()
    backtest([probe], _panel(), origins, weather="climatology")
    assert probe.max_temp < 100
    backtest([probe], _panel(), origins, weather="observed")
    assert probe.max_temp >= 100
