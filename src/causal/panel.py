"""Station x hour panel and treatment assignment for the game-night difference-in-differences.

Treated stations sit within a radius of Scotiabank Arena or Rogers Centre; controls are more than
CONTROL_MIN_KM away; stations in between are excluded. Only completed (``final``) home games
count. The COVID window is dropped: games without fans do not test the crowding mechanism.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

TZ = config.TZ
HOUR = pd.Timedelta(hours=1)


def _utc_ns(s: pd.Series) -> pd.Series:
    return s.dt.tz_convert("UTC").dt.as_unit("ns")


def _in_covid(ts: pd.Series) -> pd.Series:
    local = ts.dt.tz_localize(None)
    a, b = config.COVID_EXCLUDE
    return (local >= pd.Timestamp(a)) & (local < pd.Timestamp(b) + pd.Timedelta(days=1))


def station_hour_panel(
    delays: pd.DataFrame, stations: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """Zero-filled hourly grid for every station in `stations`, minus the COVID window."""
    names = sorted(stations["station"].astype(str))
    grid = pd.date_range(start, end, freq="h", tz=TZ).as_unit("ns")
    grid = grid[~_in_covid(pd.Series(grid)).to_numpy()]
    d = delays[delays["station"].isin(names)]
    if "mode" in d:
        d = d[d["mode"] == "subway"]
    hour = _utc_ns(d["timestamp"]).dt.floor("h").dt.tz_convert(TZ)
    agg = (
        d.assign(timestamp=hour, m=d["min_delay"].fillna(0).astype("int64"))
        .groupby(["station", "timestamp"])
        .agg(delay_minutes=("m", "sum"), incident_count=("m", "size"))
    )
    idx = pd.MultiIndex.from_product([names, grid], names=["station", "timestamp"])
    out = agg.reindex(idx, fill_value=0).reset_index()
    return out.astype({"delay_minutes": "int32", "incident_count": "int16"})


def event_windows(events: pd.DataFrame) -> pd.DataFrame:
    """[start - EVENT_PRE_H, end + EVENT_POST_H) for final games, widened to whole hours."""
    ev = events[events["status"] == "final"]
    start = _utc_ns(ev["event_start"]) - pd.Timedelta(hours=config.EVENT_PRE_H)
    end = _utc_ns(ev["event_end"]) + pd.Timedelta(hours=config.EVENT_POST_H)
    return pd.DataFrame(
        {
            "venue": ev["venue"].astype(str),
            "event_id": ev["game_id"].astype(str),
            "win_start": start.dt.floor("h").dt.tz_convert(TZ),
            "win_end": end.dt.ceil("h").dt.tz_convert(TZ),
            "event_start": _utc_ns(ev["event_start"]).dt.tz_convert(TZ),
        }
    ).reset_index(drop=True)


def assign_groups(
    stations: pd.DataFrame, radius_km: float, control_min_km: float = config.CONTROL_MIN_KM
) -> pd.Series:
    d = stations.set_index("station")["dist_nearest_venue_km"]
    group = np.where(d <= radius_km, "treated", np.where(d > control_min_km, "control", "excluded"))
    return pd.Series(group, index=d.index, name="group")


def window_hours(windows: pd.DataFrame) -> pd.DatetimeIndex:
    """Every hour start (UTC) covered by at least one event window."""
    covered: set[pd.Timestamp] = set()
    for s, e in zip(windows["win_start"], windows["win_end"], strict=True):
        covered.update(pd.date_range(s.tz_convert("UTC"), e.tz_convert("UTC") - HOUR, freq="h"))
    return pd.DatetimeIndex(sorted(covered), tz="UTC").as_unit("ns")


def did_sample(
    panel: pd.DataFrame, stations: pd.DataFrame, events: pd.DataFrame, radius_km: float
) -> pd.DataFrame:
    """Treated + control stations, restricted to (weekday, clock hour) cells that ever hold an
    event window, so non-event days contribute the same hours on the same weekday."""
    groups = assign_groups(stations, radius_km)
    keep = groups[groups != "excluded"]
    p = panel[panel["station"].isin(keep.index)]
    windows = event_windows(events)
    covered = window_hours(windows)
    local = p["timestamp"].dt.tz_localize(None)
    cell = local.dt.day_of_week * 24 + local.dt.hour
    cov_local = covered.tz_convert(TZ).tz_localize(None)
    event_cells = set(cov_local.day_of_week * 24 + cov_local.hour)
    p = p[cell.isin(event_cells)]
    in_window = _utc_ns(p["timestamp"]).isin(covered)
    treated = p["station"].map(keep).eq("treated")
    return p.assign(
        in_window=in_window.to_numpy(),
        treated=treated.to_numpy(),
        D=(in_window & treated).to_numpy(),
    ).reset_index(drop=True)
