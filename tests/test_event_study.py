import numpy as np
import pandas as pd
import pytest

import config
from src.causal.event_study import event_study, relative_hours

TZ = config.TZ


def _synthetic(effect=3.0, seed=42, n_days=84):
    """Stations x all hours; a 19:00 game every 3rd day; treated stations get `effect` for
    0 <= k <= 4 hours after the start. Station and hour shocks plus noise."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz=TZ)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    game_days = days[::3]
    starts = pd.DatetimeIndex([d + pd.Timedelta(hours=19) for d in game_days]).tz_localize(TZ)
    events = pd.DataFrame(
        {
            "venue": "Scotiabank Arena",
            "game_id": [f"g{i}" for i in range(len(starts))],
            "event_start": starts,
            "event_end": starts + pd.Timedelta(hours=3),
            "status": "final",
        }
    )
    stations = pd.DataFrame(
        {
            "station": [f"T{i}" for i in range(4)] + [f"C{i}" for i in range(16)],
            "dist_nearest_venue_km": [0.3] * 4 + [8.0] * 16,
        }
    )
    hr_fx = rng.normal(0, 1, len(ts))
    local = ts.tz_localize(None)
    k = np.full(len(ts), -99)
    for s in starts.tz_localize(None):
        rel = ((local - s) / pd.Timedelta(hours=1)).astype(int)
        m = (rel >= -6) & (rel <= 8)
        k[m] = rel[m]
    rows = []
    for i, st in enumerate(stations["station"]):
        treated = st.startswith("T")
        y = 2 + i * 0.1 + hr_fx + rng.normal(0, 1, len(ts))
        if treated:
            y = y + effect * ((k >= 0) & (k <= 4))
        rows.append(pd.DataFrame({"station": st, "timestamp": ts, "delay_minutes": y}))
    return pd.concat(rows, ignore_index=True), stations, events


@pytest.fixture(scope="module")
def planted():
    panel, stations, events = _synthetic()
    return event_study(panel, stations, events, radius_km=1.0, leads=6, lags=8, ref=-3)


def test_reference_hour_omitted(planted):
    assert list(planted.columns) == ["rel_hour", "coef", "ci_low", "ci_high"]
    assert -3 not in set(planted["rel_hour"])
    assert set(planted["rel_hour"]) == set(range(-6, 9)) - {-3}


def test_planted_post_effect_and_flat_pre(planted):
    # 15 separate 95% CIs with 4 treated clusters: an occasional miss is expected, so check
    # the estimates themselves (true values: 0 before and after, 3 for k = 0..4) and that
    # most intervals cover the truth.
    e = planted.set_index("rel_hour")
    pre, post, after = [-6, -5, -4, -2, -1], list(range(0, 5)), [5, 6, 7, 8]
    assert (e.loc[pre, "coef"].abs() < 0.5).all()
    assert (e.loc[after, "coef"].abs() < 0.5).all()
    assert ((e.loc[post, "coef"] - 3).abs() < 0.5).all()
    truth = pd.Series({k: (3.0 if k in post else 0.0) for k in e.index})
    covered = (e["ci_low"] <= truth) & (truth <= e["ci_high"])
    assert covered.mean() >= 0.8


def test_relative_hours_closest_event_wins():
    ts = pd.Series(pd.date_range("2024-01-01 12:00", periods=12, freq="h", tz=TZ))
    starts = pd.Series(pd.to_datetime(["2024-01-01 13:00", "2024-01-01 19:00"]).tz_localize(TZ))
    k = relative_hours(ts, starts, leads=6, lags=8)
    # 16:00: +3 from 13:00, -3 from 19:00 -> tie keeps the earlier event (+3)
    assert k[ts.dt.hour == 16].item() == 3
    assert k[ts.dt.hour == 17].item() == -2  # closer to 19:00
    assert k[ts.dt.hour == 12].item() == -1
