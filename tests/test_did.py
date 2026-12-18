import numpy as np
import pandas as pd
import pytest

import config
from src.causal.did import (
    DidResult,
    fit_twfe,
    placebo_dates,
    randomization_p,
    twfe_point,
)

TZ = config.TZ


def synthetic_did(n_treated=4, n_control=20, effect=3.0, seed=42, n_days=120):
    """Evening hours (17-23) over n_days; every 4th day is a game night city-wide; treated
    stations get `effect` extra minutes in game-night hours. Station and hour shocks added."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    ts = pd.DatetimeIndex(
        [d + pd.Timedelta(hours=h) for d in days for h in range(17, 24)]
    ).tz_localize(TZ)
    stations = [f"T{i}" for i in range(n_treated)] + [f"C{i}" for i in range(n_control)]
    st_fx = rng.normal(0, 2, len(stations))
    hr_fx = rng.normal(0, 2, len(ts))
    game = (np.arange(len(ts)) // 7) % 4 == 0
    rows = []
    for i, s in enumerate(stations):
        treated = s.startswith("T")
        y = 5 + st_fx[i] + hr_fx + effect * (treated & game) + rng.normal(0, 1.5, len(ts))
        rows.append(
            pd.DataFrame(
                {
                    "station": s,
                    "timestamp": ts,
                    "delay_minutes": y,
                    "in_window": game,
                    "treated": treated,
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    return df.assign(D=df["in_window"] & df["treated"])


def test_twfe_recovers_planted_effect():
    r = fit_twfe(synthetic_did(n_treated=4, n_control=20, effect=3.0, seed=42), radius_km=1.0)
    assert isinstance(r, DidResult)
    assert r.ci_low < 3.0 < r.ci_high
    assert r.n_treated_stations == 4 and r.n_control_stations == 20
    assert r.p_value < 0.01 and r.radius_km == 1.0


def test_twfe_null_when_no_effect():
    r = fit_twfe(synthetic_did(effect=0.0, seed=42), radius_km=1.0)
    assert r.ci_low < 0 < r.ci_high


def test_fast_point_estimate_matches_panelols():
    s = synthetic_did(effect=2.0, seed=7)
    assert twfe_point(s["delay_minutes"], s["D"], s["station"], s["timestamp"]) == pytest.approx(
        fit_twfe(s, radius_km=1.0).effect, abs=1e-8
    )


def test_placebo_dates_avoid_real_games_and_keep_weekday():
    game_dates = pd.to_datetime(["2024-03-05", "2024-03-12", "2024-07-09", "2025-01-14"])
    allowed = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    rng = np.random.default_rng(config.SEED)
    for _ in range(20):
        m = placebo_dates(game_dates, allowed, rng)
        assert set(m) == set(game_dates)
        for real, fake in m.items():
            assert fake.day_of_week == real.day_of_week
            assert fake.year == real.year
            assert fake not in set(game_dates)


def test_randomization_p():
    assert randomization_p(2.0, np.array([0.1, -3, 0.5, 2.5])) == 0.5
