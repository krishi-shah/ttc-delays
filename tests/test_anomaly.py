import numpy as np
import pandas as pd

import config
from src.anomaly.detect import flag_spikes, level_shifts, weekly_station_minutes

TZ = config.TZ


def _weekly(values, station="UNION", start="2022-01-03"):
    weeks = pd.date_range(start, periods=len(values), freq="7D")
    return pd.DataFrame({"station": station, "week_start": weeks, "minutes": values})


def test_weekly_minutes_zero_filled_monday_start():
    d = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-03 08:00", "2024-01-07 23:00", "2024-01-22 09:00"]
            ).tz_localize(TZ),
            "mode": "subway",
            "station": ["UNION", "UNION", "KING"],
            "min_delay": pd.array([5, 7, 4], dtype="Int64"),
        }
    )
    w = weekly_station_minutes(d)
    assert list(w.columns) == ["station", "week_start", "minutes"]
    assert (w["week_start"].dt.day_of_week == 0).all()
    u = w[w["station"] == "UNION"].set_index("week_start")["minutes"]
    assert u[pd.Timestamp("2024-01-01")] == 12  # Wed + Sun of the same Monday week
    assert u[pd.Timestamp("2024-01-08")] == 0 and u[pd.Timestamp("2024-01-15")] == 0
    assert len(w) == 2 * 4  # both stations, weeks Jan 1..Jan 22


def test_spike_flagged():
    rng = np.random.default_rng(config.SEED)
    vals = 10 + rng.integers(-1, 2, 60).astype(float)
    vals[40] = 200
    f = flag_spikes(_weekly(vals))
    assert {"baseline_median", "mad", "threshold", "is_spike"} <= set(f.columns)
    assert f.loc[f["is_spike"], "week_start"].tolist() == [_weekly(vals)["week_start"][40]]


def test_current_week_excluded_from_baseline():
    # Rising series 0..39: at week 30 the 26 previous weeks are 4..29 (median 16.5);
    # a baseline that wrongly included week 30 itself would be 5..30 (median 17.5).
    f = flag_spikes(_weekly(np.arange(40, dtype=float)))
    assert f.loc[30, "baseline_median"] == 16.5
    assert np.isnan(f.loc[7, "baseline_median"])  # fewer than 8 earlier weeks
    assert f.loc[8, "baseline_median"] == 3.5  # weeks 0..7


def test_mad_floor_prevents_false_flags():
    vals = np.zeros(40)
    vals[25] = 3
    f = flag_spikes(_weekly(vals))
    assert not f["is_spike"].any()
    assert (f["mad"].dropna() >= config.ANOMALY_MIN_MAD).all()


def test_level_shift_detected():
    rng = np.random.default_rng(config.SEED)
    vals = np.concatenate([rng.normal(10, 2, 60), rng.normal(40, 2, 60)])
    w = _weekly(vals)
    s = level_shifts(w)
    assert list(s.columns) == ["station", "change_week", "mean_before", "mean_after"]
    assert len(s) >= 1
    true_week = w["week_start"][60]
    nearest = (s["change_week"] - true_week).abs().min()
    assert nearest <= pd.Timedelta(weeks=2)
    row = s.loc[(s["change_week"] - true_week).abs().idxmin()]
    assert row["mean_before"] < 15 and row["mean_after"] > 35


def test_level_shift_skips_short_series():
    assert level_shifts(_weekly(np.r_[np.full(50, 10.0), np.full(50, 40.0)])).empty


def test_mad_is_scaled_to_standard_deviation_units():
    rng = np.random.default_rng(config.SEED)
    vals = rng.normal(100, 20, 300)  # MAD floor (5) is far below the scaled MAD (~20)
    f = flag_spikes(_weekly(vals))
    assert 15 < f["mad"].dropna().median() < 25


def test_spike_summary_counts_only_weeks_with_a_baseline():
    from src.anomaly.detect import spike_summary

    flagged = pd.DataFrame(
        {
            "station": ["A", "A", "A", "B", "B"],
            "threshold": [np.nan, 10.0, 10.0, 5.0, np.nan],
            "is_spike": [False, True, False, True, False],
        }
    )
    s = spike_summary(flagged)
    assert s == {"weeks_with_baseline": 3, "spike_weeks": 2, "spike_share": 2 / 3, "stations": 2}
