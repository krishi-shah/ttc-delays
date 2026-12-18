import pandas as pd
import pytest

from src.eda import (
    arena_game_night_vs_other,
    daily_minutes,
    line_eligibility,
    minutes_by,
    snow_vs_other,
    top_n,
)

TZ = "America/Toronto"


def _delays(rows):
    df = pd.DataFrame(rows, columns=["timestamp", "line", "station", "cause_desc", "min_delay"])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(TZ)
    df["mode"] = "subway"
    df["min_delay"] = df["min_delay"].astype("Int64")
    return df


@pytest.fixture
def delays():
    return _delays(
        [
            ("2024-01-01 08:15", "YU", "UNION", "DOORS", 5),
            ("2024-01-01 08:45", "YU", "KING", "DOORS", 3),
            ("2024-01-01 18:00", "BD", "KIPLING", "SIGNAL", 10),
            ("2024-01-03 19:30", "YU", "UNION", "MEDICAL", 0),
            ("2024-01-03 20:00", "YU", "UNION", "SIGNAL", 7),
        ]
    )


def test_minutes_by_hour_sums_to_total(delays):
    out = minutes_by(delays, "hour")
    assert list(out.columns) == ["hour", "minutes", "incidents"]
    assert out["minutes"].sum() == delays["min_delay"].sum() == 25
    assert out["incidents"].sum() == len(delays)
    assert out.set_index("hour").loc[8, "minutes"] == 8
    assert list(out["hour"]) == list(range(24))  # every hour present, zero-filled


def test_minutes_by_dow_uses_monday_zero(delays):
    out = minutes_by(delays, "dow").set_index("dow")
    assert out.loc[0, "minutes"] == 18  # 2024-01-01 was a Monday
    assert out.loc[2, "minutes"] == 7


def test_daily_minutes_zero_filled(delays):
    out = daily_minutes(delays)
    assert list(out.columns) == ["date", "line", "minutes", "incidents"]
    jan2 = out[out["date"] == pd.Timestamp("2024-01-02")]
    assert set(jan2["line"]) == {"BD", "YU"}
    assert (jan2["minutes"] == 0).all()
    yu1 = out[(out["date"] == pd.Timestamp("2024-01-01")) & (out["line"] == "YU")]
    assert yu1["minutes"].item() == 8
    assert len(out) == 3 * 2


def test_top_n_sorted_desc_and_len(delays):
    out = top_n(delays, "station", n=2)
    assert len(out) == 2
    assert out["minutes"].is_monotonic_decreasing
    assert out.iloc[0]["station"] == "UNION"
    assert out.iloc[0]["minutes"] == 12


def test_snow_vs_other(delays):
    daily = daily_minutes(delays)
    weather = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "snowstorm_day": [True, False, False],
        }
    )
    out = snow_vs_other(daily, weather).set_index("day_type")
    assert out.loc["snowstorm", "days"] == 1
    assert out.loc["snowstorm", "mean_minutes"] == 18
    assert out.loc["other", "days"] == 2
    assert out.loc["other", "mean_minutes"] == 3.5


def test_arena_game_night_vs_other(delays):
    stations = pd.DataFrame(
        {
            "station": ["UNION", "KING", "KIPLING"],
            "dist_nearest_venue_km": [0.27, 0.62, 15.0],
        }
    )
    events = pd.DataFrame(
        {
            "event_start": pd.to_datetime(["2024-01-03 19:00", "2024-01-02 19:00"]).tz_localize(TZ),
            "status": ["final", "scheduled"],
        }
    )
    out = arena_game_night_vs_other(delays, stations, events, radius_km=1.0).set_index("night_type")
    # 3 nights in range; only Jan 3 is a final game night (evening rows near venues: UNION 0+7).
    assert out.loc["game", "nights"] == 1
    assert out.loc["game", "mean_minutes"] == 7
    assert out.loc["other", "nights"] == 2
    assert out.loc["other", "mean_minutes"] == 0  # KIPLING is far; morning rows excluded


def test_line_eligibility():
    dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    daily = pd.concat(
        [
            pd.DataFrame({"date": dates, "line": "YU", "minutes": 5, "incidents": 1}),
            pd.DataFrame(
                {
                    "date": dates,
                    "line": "SRT",
                    "minutes": (dates < "2023-07-24") * 5,
                    "incidents": 1,
                }
            ),
            pd.DataFrame(
                {
                    "date": dates,
                    "line": "NEW",
                    "minutes": (dates >= "2024-03-01") * 5,
                    "incidents": 1,
                }
            ),
        ]
    )
    out = line_eligibility(daily).set_index("line")
    assert bool(out.loc["YU", "eligible"])
    assert not bool(out.loc["SRT", "eligible"])
    assert not bool(out.loc["NEW", "eligible"])
    assert out.loc["YU", "months_active_last12"] == 12
    assert out.loc["SRT", "months_active_last12"] == 0
    assert out.loc["NEW", "months_history"] == 10


def test_covid_periods_rates_per_day():
    from src.eda import covid_periods

    d = _delays(
        [
            ("2019-06-01 08:00", "YU", "UNION", "DOORS", 10),
            ("2019-06-02 08:00", "YU", "UNION", "DOORS", 0),
            ("2020-06-01 08:00", "YU", "UNION", "DOORS", 30),
            ("2022-06-01 08:00", "YU", "UNION", "DOORS", 4),
        ]
    )
    out = covid_periods(d, start="2019-06-01", window=("2020-03-15", "2021-12-31")).set_index(
        "period"
    )
    assert list(out.index) == ["pre", "covid", "post"]
    pre_days = (pd.Timestamp("2020-03-15") - pd.Timestamp("2019-06-01")).days
    assert out.loc["pre", "days"] == pre_days
    assert out.loc["pre", "minutes_per_day"] == pytest.approx(10 / pre_days)
    assert out.loc["pre", "zero_share"] == 0.5
    assert out.loc["covid", "days"] == 657  # 2020-03-15 .. 2021-12-31 inclusive
    assert out.loc["covid", "minutes_per_incident"] == 30
    assert out.loc["post", "days"] == 152  # 2022-01-01 .. last date 2022-06-01
