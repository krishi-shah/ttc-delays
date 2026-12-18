import numpy as np
import pandas as pd
import pytest

import config
from src.features.build import (
    FEATURES,
    LAG_COLS,
    add_calendar,
    add_events,
    add_lags,
    add_weather,
    build_target,
)

TZ = config.TZ


@pytest.fixture
def delays_sample(sample_dir):
    return pd.read_parquet(sample_dir / "delays_sample.parquet")


@pytest.fixture
def events_sample(sample_dir):
    return pd.read_parquet(sample_dir / "events_sample.parquet")


@pytest.fixture
def panel_sample(delays_sample):
    return build_target(delays_sample, ["YU", "BD"], "2025-01-06", "2025-03-02 23:00")


def _empty_delays():
    return pd.DataFrame(
        {
            "timestamp": pd.Series([], dtype=f"datetime64[ns, {TZ}]"),
            "mode": pd.Series([], dtype="string"),
            "line": pd.Series([], dtype="string"),
            "min_delay": pd.Series([], dtype="Int64"),
        }
    )


def test_zero_filled_grid(delays_sample):
    p = build_target(delays_sample, ["YU", "BD"], "2025-01-06", "2025-01-12 23:00")
    assert list(p.columns) == ["line", "timestamp", "delay_minutes", "incident_count"]
    assert len(p) == 2 * 7 * 24
    assert (p["delay_minutes"] >= 0).all()
    local = delays_sample["timestamp"]
    in_window = delays_sample[
        delays_sample["line"].isin(["YU", "BD"])
        & (local >= pd.Timestamp("2025-01-06", tz=TZ))
        & (local < pd.Timestamp("2025-01-13", tz=TZ))
    ]
    assert p["delay_minutes"].sum() == in_window["min_delay"].fillna(0).sum()
    assert p["incident_count"].sum() == len(in_window)


def test_build_target_floors_to_hour_and_counts_zero_delays():
    d = _empty_delays()
    d = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-06 08:05", "2025-01-06 08:55"]).tz_localize(TZ),
            "mode": "subway",
            "line": "YU",
            "min_delay": pd.array([0, pd.NA], dtype="Int64"),
        }
    )
    p = build_target(d, ["YU"], "2025-01-06", "2025-01-06 23:00").set_index("timestamp")
    row = p.loc[pd.Timestamp("2025-01-06 08:00", tz=TZ)]
    assert row["incident_count"] == 2
    assert row["delay_minutes"] == 0


def test_dst_day_has_23_hours():
    p = build_target(_empty_delays(), ["YU"], "2025-03-09", "2025-03-09 23:00")
    assert len(p) == 23


def test_no_leakage_from_forecast_window(panel_sample):
    p = panel_sample.sort_values(["line", "timestamp"]).reset_index(drop=True)
    T = p["timestamp"].iloc[800]
    a = add_lags(p)
    poisoned = p.assign(delay_minutes=np.where(p["timestamp"] > T, 9999, p["delay_minutes"]))
    b = add_lags(poisoned)
    window = a["timestamp"].between(T, T + pd.Timedelta(hours=168), inclusive="right")
    assert window.sum() > 0
    pd.testing.assert_frame_equal(a.loc[window, LAG_COLS], b.loc[window, LAG_COLS])


def test_lags_are_per_line(panel_sample):
    a = add_lags(panel_sample).set_index(["line", "timestamp"])
    t = panel_sample["timestamp"].sort_values().unique()[400]
    t_back = t - pd.Timedelta(hours=168)
    for line in ["YU", "BD"]:
        assert a.loc[(line, t), "lag_168"] == a.loc[(line, t_back), "delay_minutes"]


def _calendar_at(ts: str) -> pd.Series:
    p = build_target(_empty_delays(), ["YU"], ts[:10], ts[:10] + " 23:00")
    return add_calendar(p).set_index("timestamp").loc[pd.Timestamp(ts, tz=TZ)]


def test_holiday_and_school_flags():
    canada_day = _calendar_at("2025-07-01 12:00")
    assert canada_day["is_holiday"] == 1 and canada_day["is_school_term"] == 0
    oct15 = _calendar_at("2025-10-15 12:00")
    assert oct15["is_holiday"] == 0 and oct15["is_school_term"] == 1
    assert oct15["dow"] == 2 and oct15["hour"] == 12 and oct15["month"] == 10
    assert _calendar_at("2025-12-28 12:00")["is_school_term"] == 0  # winter break
    assert _calendar_at("2025-03-18 12:00")["is_school_term"] == 0  # March break 2025-03-17..21
    assert _calendar_at("2025-03-11 12:00")["is_school_term"] == 1
    assert _calendar_at("2025-01-11 12:00")["is_weekend"] == 1


def test_extreme_cold_threshold():
    p = build_target(_empty_delays(), ["YU"], "2025-01-20", "2025-01-20 02:00")
    hourly = pd.DataFrame(
        {
            "timestamp": p["timestamp"],
            "temp_c": [-20.0, -20.1, np.nan],
            "precip_mm": [0.0, 0.0, 0.0],
        }
    )
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-20"]),
            "snow_on_ground_cm": [12.0],
            "snowstorm_day": [True],
        }
    )
    out = add_weather(p, hourly, daily)
    assert list(out["extreme_cold"]) == [0, 1, 1]  # NaN at 02:00 forward-filled from 01:00
    assert out["temp_c"].iloc[2] == -20.1
    assert (out["snow_on_ground_cm"] == 12.0).all() and (out["snowstorm_day"] == 1).all()


def test_weather_ffill_limited_to_3h_and_summer_snow_zero():
    p = build_target(_empty_delays(), ["YU"], "2025-07-10", "2025-07-10 05:00")
    hourly = pd.DataFrame(
        {"timestamp": p["timestamp"].iloc[[0]], "temp_c": [25.0], "precip_mm": [0.0]}
    )
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-07-10"]),
            "snow_on_ground_cm": [np.nan],
            "snowstorm_day": [False],
        }
    )
    out = add_weather(p, hourly, daily)
    assert out["temp_c"].iloc[:4].tolist() == [25.0] * 4
    assert out["temp_c"].iloc[4:].isna().all()
    assert (out["snow_on_ground_cm"] == 0).all()


def test_game_in_progress_only_on_arena_lines():
    p = build_target(_empty_delays(), ["YU", "BD"], "2025-01-15", "2025-01-15 23:00")
    events = pd.DataFrame(
        {
            "event_start": [pd.Timestamp("2025-01-15 19:00", tz=TZ)],
            "event_end": [pd.Timestamp("2025-01-15 22:00", tz=TZ)],
            "status": ["final"],
        }
    )
    out = add_events(p, events).set_index(["line", "timestamp"])

    def at(line, h):
        return out.loc[(line, pd.Timestamp(f"2025-01-15 {h:02d}:00", tz=TZ))]

    assert at("YU", 19)["game_in_progress"] == 1
    assert at("YU", 21)["game_in_progress"] == 1
    assert at("YU", 22)["game_in_progress"] == 0
    assert at("YU", 16)["hours_to_event_start"] == 3
    assert np.isnan(at("YU", 20)["hours_to_event_start"])
    assert at("YU", 23)["hours_since_event_end"] == 1
    assert np.isnan(at("YU", 18)["hours_since_event_end"])
    assert (out.xs("BD", level="line")["game_in_progress"] == 0).all()
    assert out.xs("BD", level="line")["hours_to_event_start"].isna().all()


def test_game_flags_with_sample_events(events_sample):
    p = build_target(_empty_delays(), ["YU"], "2025-01-06", "2025-03-02 23:00")
    out = add_events(p, events_sample)
    assert out["game_in_progress"].sum() > 0


def test_features_list_covers_built_columns(panel_sample):
    assert "line" in FEATURES and "delay_minutes" not in FEATURES
    assert set(LAG_COLS) <= set(FEATURES)
