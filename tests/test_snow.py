import numpy as np
import pandas as pd

from src.causal.snow import matched_days, snow_effects


def _weather(days, storms, snow_cm=None):
    snow = pd.Series(0.0, index=days)
    for d in storms:
        snow[pd.Timestamp(d)] = 15.0
    for d, v in (snow_cm or {}).items():
        snow[pd.Timestamp(d)] = v
    return pd.DataFrame(
        {"date": days, "total_snow_cm": snow.to_numpy(), "snowstorm_day": (snow >= 10).to_numpy()}
    )


def _lines(days, lines=("YU", "BD"), base=100.0):
    return pd.DataFrame([{"date": d, "line": ln, "minutes": base} for d in days for ln in lines])


def test_controls_share_dow_month_year():
    days = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    m = matched_days(_weather(days, ["2024-01-17"]), _lines(days))
    ctrl = m[~m["storm"]].drop_duplicates("date")["date"]
    storm = pd.Timestamp("2024-01-17")
    assert set(ctrl) == {
        pd.Timestamp(d) for d in ["2024-01-03", "2024-01-10", "2024-01-24", "2024-01-31"]
    }
    assert all(d.day_of_week == storm.day_of_week and d.month == 1 for d in ctrl)
    assert m["match_id"].nunique() == 1


def test_day_after_storm_not_control():
    days = pd.date_range("2024-01-01", "2024-01-31", freq="D")
    # storms Wed 2024-01-10 and Tue 2024-01-16 -> Wed 2024-01-17 is the day after a storm
    w = _weather(days, ["2024-01-10", "2024-01-16"], snow_cm={"2024-01-24": 3.0})
    m = matched_days(w, _lines(days))
    wed_ctrl = set(
        m[(~m["storm"]) & (m["match_id"] == m.loc[m["date"] == "2024-01-10", "match_id"].iloc[0])][
            "date"
        ]
    )
    assert pd.Timestamp("2024-01-17") not in wed_ctrl  # day after a storm
    assert pd.Timestamp("2024-01-24") not in wed_ctrl  # 3 cm of snow, not < 1
    assert wed_ctrl == {pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-31")}


def test_storm_without_controls_dropped_and_counted():
    days = pd.date_range("2024-01-01", "2024-01-14", freq="D")
    w = _weather(days, ["2024-01-03", "2024-01-10"], snow_cm={"2024-01-04": 0.0})
    # both Wednesdays are storms -> no Wednesday controls in January 2024
    m = matched_days(w, _lines(days))
    assert m.empty or not m["storm"].any()
    assert m.attrs["dropped_storms"] == 2


def test_planted_effect_recovered():
    rng = np.random.default_rng(42)
    days = pd.date_range("2016-01-01", "2023-12-31", freq="D")
    winter = days[days.month.isin([1, 2, 12])]
    storms = list(rng.choice(winter, size=40, replace=False))
    w = _weather(days, storms)
    lines = _lines(days)
    is_storm = lines["date"].isin(set(pd.DatetimeIndex(storms)))
    lines["minutes"] = (
        100
        + 20 * lines["date"].dt.month.isin([1, 2])
        + rng.normal(0, 15, len(lines))
        + np.where(is_storm & (lines["line"] == "BD"), 50.0, 0.0)
    )
    res = snow_effects(matched_days(w, lines)).set_index("line")
    assert list(res.columns) == [
        "effect",
        "ci_low",
        "ci_high",
        "p_value",
        "n_storm_days",
        "n_control_days",
    ]
    assert res.loc["BD", "ci_low"] < 50 < res.loc["BD", "ci_high"]
    assert res.loc["YU", "ci_low"] < 0 < res.loc["YU", "ci_high"]
    assert res.loc["BD", "p_value"] < 0.001


def test_storms_sharing_weekday_month_year_share_one_matched_set():
    # Two Wednesday storms in Jan 2024: their calm Wednesdays must not be counted twice.
    days = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    m = matched_days(_weather(days, ["2024-01-10", "2024-01-24"]), _lines(days, lines=("YU",)))
    assert m["date"].is_unique
    ctrl = set(m.loc[~m["storm"], "date"])
    assert ctrl == {pd.Timestamp(d) for d in ["2024-01-03", "2024-01-17", "2024-01-31"]}
    assert m["match_id"].nunique() == 1
    assert m["storm"].sum() == 2
