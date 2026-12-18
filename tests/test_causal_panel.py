import pandas as pd

import config
from src.causal.panel import assign_groups, did_sample, event_windows, station_hour_panel

TZ = config.TZ


def _stations():
    return pd.DataFrame(
        {
            "station": ["UNION", "MID", "FAR", "EDGE2"],
            "dist_nearest_venue_km": [0.4, 3.0, 6.0, 1.8],
        }
    )


def test_groups_by_distance():
    g = assign_groups(_stations(), radius_km=1.0).to_dict()
    assert g == {"UNION": "treated", "MID": "excluded", "FAR": "control", "EDGE2": "excluded"}
    g2 = assign_groups(_stations(), radius_km=2.0).to_dict()
    assert g2["EDGE2"] == "treated" and g2["MID"] == "excluded" and g2["FAR"] == "control"


def _events(rows):
    return pd.DataFrame(
        {
            "venue": "Scotiabank Arena",
            "game_id": [r[0] for r in rows],
            "event_start": pd.to_datetime([r[1] for r in rows]).tz_localize(TZ),
            "event_end": pd.to_datetime([r[2] for r in rows]).tz_localize(TZ),
            "status": [r[3] for r in rows],
        }
    )


def test_window_bounds():
    ev = _events([("g1", "2025-01-14 19:00", "2025-01-14 22:00", "final")])
    w = event_windows(ev)
    assert list(w.columns) == ["venue", "event_id", "win_start", "win_end", "event_start"]
    assert w.loc[0, "win_start"] == pd.Timestamp("2025-01-14 17:00", tz=TZ)
    assert w.loc[0, "win_end"] == pd.Timestamp("2025-01-15 00:00", tz=TZ)


def test_window_rounds_partial_hours_outward_and_keeps_only_final():
    ev = _events(
        [
            ("g1", "2025-01-14 19:30", "2025-01-14 22:30", "final"),
            ("g2", "2025-02-14 19:00", "2025-02-14 22:00", "scheduled"),
        ]
    )
    w = event_windows(ev)
    assert len(w) == 1
    assert w.loc[0, "win_start"] == pd.Timestamp("2025-01-14 17:00", tz=TZ)
    assert w.loc[0, "win_end"] == pd.Timestamp("2025-01-15 01:00", tz=TZ)


def _delays(rows):
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r[0] for r in rows]).tz_localize(TZ),
            "mode": "subway",
            "station": [r[1] for r in rows],
            "min_delay": pd.array([r[2] for r in rows], dtype="Int64"),
        }
    )


def test_panel_zero_filled():
    d = _delays(
        [
            ("2025-01-14 18:20", "UNION", 6),
            ("2025-01-14 18:40", "UNION", 0),
            ("2025-01-14 09:00", "NOT A STATION", 9),
        ]
    )
    p = station_hour_panel(d, _stations(), "2025-01-13", "2025-01-19 23:00")
    assert list(p.columns) == ["station", "timestamp", "delay_minutes", "incident_count"]
    assert len(p) == 4 * 7 * 24
    row = p[(p["station"] == "UNION") & (p["timestamp"] == pd.Timestamp("2025-01-14 18:00", tz=TZ))]
    assert row["delay_minutes"].item() == 6 and row["incident_count"].item() == 2
    assert p["delay_minutes"].sum() == 6


def test_panel_excludes_covid_window():
    p = station_hour_panel(_delays([]), _stations(), "2020-03-10", "2020-03-20 23:00")
    local = p["timestamp"].dt.tz_localize(None)
    assert local.max() < pd.Timestamp("2020-03-15")


def test_did_sample_keeps_same_dow_hours():
    # Two weeks; one Tuesday-night game on 2025-01-14 (19:00-22:00 -> window 17:00-24:00).
    p = station_hour_panel(_delays([]), _stations(), "2025-01-13", "2025-01-26 23:00")
    ev = _events([("g1", "2025-01-14 19:00", "2025-01-14 22:00", "final")])
    s = did_sample(p, _stations(), ev, radius_km=1.0)
    assert set(s["station"]) == {"UNION", "FAR"}  # excluded stations dropped
    local = s["timestamp"].dt.tz_localize(None)
    assert set(local.dt.day_of_week) == {1}  # Tuesdays only, no Sunday hours
    assert set(local.dt.hour) == set(range(17, 24))
    assert set(local.dt.date.astype(str)) == {"2025-01-14", "2025-01-21"}
    game = s[local.dt.date.astype(str) == "2025-01-14"]
    other = s[local.dt.date.astype(str) == "2025-01-21"]
    assert game["in_window"].all() and not other["in_window"].any()
    assert s.loc[s["station"] == "UNION", "treated"].all()
    assert not s.loc[s["station"] == "FAR", "treated"].any()
    assert (s["D"] == (s["treated"] & s["in_window"])).all()
    assert s["D"].sum() == 7  # UNION x 7 window hours
