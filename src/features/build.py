"""Line x hour panel: target, calendar, lag, weather and event features.

Run: ``python -m src.features.build`` (writes ``data/processed/panel_line_hour.parquet``).

Leakage rule: every lag/rolling feature looks back at least 168 h, so for a forecast origin T
every feature in (T, T+168] uses targets at or before T. Weather is the observed value, standing
in for a forecast (see docs/METHODOLOGY.md).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

import holidays
import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)

TZ = config.TZ
HOUR = pd.Timedelta(hours=1)

CALENDAR_COLS = ["hour", "dow", "month", "is_weekend", "is_holiday", "is_school_term"]
LAG_COLS = ["lag_168", "lag_336", "roll_7d", "roll_28d"]
WEATHER_COLS = ["temp_c", "precip_mm", "snow_on_ground_cm", "snowstorm_day", "extreme_cold"]
EVENT_COLS = ["game_in_progress", "hours_to_event_start", "hours_since_event_end"]
FEATURES: list[str] = ["line", *CALENDAR_COLS, *LAG_COLS, *WEATHER_COLS, *EVENT_COLS]
TARGET = "delay_minutes"

# Ontario March break: the Mon-Fri week whose Monday falls on Mar 11-17 (matches 2019-2026),
# except 2021, when the province moved it to April.
MARCH_BREAK_OVERRIDES = {2021: "2021-04-12"}
SUMMER_MONTHS = range(5, 11)  # May-Oct: no snow on the ground; ECCC reports it as missing


def _utc_ns(s: pd.Series) -> pd.Series:
    return s.dt.tz_convert("UTC").dt.as_unit("ns")


def build_target(delays: pd.DataFrame, lines: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Complete hourly grid (local time, DST-aware) x lines with summed minutes and counts."""
    grid = pd.date_range(start, end, freq="h", tz=TZ).as_unit("ns")
    d = delays[delays["line"].isin(lines)]
    if "mode" in d:
        d = d[d["mode"] == "subway"]
    hour = _utc_ns(d["timestamp"]).dt.floor("h").dt.tz_convert(TZ)
    agg = (
        d.assign(timestamp=hour, delay_minutes=d["min_delay"].fillna(0).astype("int64"))
        .groupby(["line", "timestamp"], observed=True)
        .agg(delay_minutes=("delay_minutes", "sum"), incident_count=("delay_minutes", "size"))
    )
    idx = pd.MultiIndex.from_product([list(lines), grid], names=["line", "timestamp"])
    out = agg.reindex(idx, fill_value=0).reset_index()
    out["line"] = out["line"].astype("string")
    return out.astype({"delay_minutes": "int64", "incident_count": "int64"})


def _school_days(dates: pd.DatetimeIndex) -> np.ndarray:
    in_term = np.zeros(len(dates), dtype=bool)
    for a, b in config.SCHOOL_TERMS:
        in_term |= (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    md = dates.month * 100 + dates.day
    winter = (md >= 1224) | (md <= 106)
    march = np.zeros(len(dates), dtype=bool)
    for year in np.unique(dates.year):
        if year in MARCH_BREAK_OVERRIDES:
            monday = pd.Timestamp(MARCH_BREAK_OVERRIDES[year])
        else:
            mar11 = pd.Timestamp(year=year, month=3, day=11)
            monday = mar11 + pd.Timedelta(days=(7 - mar11.weekday()) % 7)
        march |= (dates >= monday) & (dates <= monday + pd.Timedelta(days=4))
    return in_term & ~winter & ~march


def add_calendar(panel: pd.DataFrame) -> pd.DataFrame:
    ts = panel["timestamp"]
    dates = pd.DatetimeIndex(ts.dt.tz_localize(None).dt.normalize())
    years = range(int(dates.year.min()), int(dates.year.max()) + 1)
    hol = holidays.country_holidays("CA", subdiv="ON", years=years)
    hol_dates = pd.DatetimeIndex(pd.to_datetime(list(hol.keys())))
    return panel.assign(
        hour=ts.dt.hour.astype("int8"),
        dow=ts.dt.day_of_week.astype("int8"),
        month=ts.dt.month.astype("int8"),
        is_weekend=(ts.dt.day_of_week >= 5).astype("int8"),
        is_holiday=dates.isin(hol_dates).astype("int8"),
        is_school_term=_school_days(dates).astype("int8"),
    )


def add_lags(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-line lags on the complete hourly grid; all anchored at >= 168 h back."""
    p = panel.sort_values(["line", "timestamp"]).reset_index(drop=True)
    y = p.groupby("line", observed=True)[TARGET]
    shifted = y.shift(168)
    g = shifted.groupby(p["line"], observed=True)
    return p.assign(
        lag_168=shifted,
        lag_336=y.shift(336),
        roll_7d=g.transform(lambda s: s.rolling(168, min_periods=24).mean()),
        roll_28d=g.transform(lambda s: s.rolling(672, min_periods=168).mean()),
    )


def add_weather(panel: pd.DataFrame, hourly: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    grid = pd.DatetimeIndex(_utc_ns(panel["timestamp"]).drop_duplicates().sort_values())
    h = hourly.assign(timestamp=_utc_ns(hourly["timestamp"]))
    h = h.drop_duplicates("timestamp").set_index("timestamp")[["temp_c", "precip_mm"]]
    h = h.reindex(h.index.union(grid)).sort_index().ffill(limit=3).reindex(grid)
    h.index.name = "_utc"

    d = daily.assign(_date=pd.to_datetime(daily["date"]).dt.normalize().dt.as_unit("ns"))
    d = d.drop_duplicates("_date").set_index("_date")[["snow_on_ground_cm", "snowstorm_day"]]

    out = panel.assign(
        _utc=_utc_ns(panel["timestamp"]),
        _date=panel["timestamp"].dt.tz_localize(None).dt.normalize().dt.as_unit("ns"),
    )
    out = out.join(h, on="_utc").join(d, on="_date")
    summer = out["timestamp"].dt.month.isin(SUMMER_MONTHS)
    out["snow_on_ground_cm"] = out["snow_on_ground_cm"].mask(
        summer & out["snow_on_ground_cm"].isna(), 0.0
    )
    out["snowstorm_day"] = out["snowstorm_day"].fillna(False).astype("int8")
    out["extreme_cold"] = (out["temp_c"] < config.EXTREME_COLD_C).astype("int8")
    return out.drop(columns=["_utc", "_date"])


def _event_features(times: pd.DatetimeIndex, events: pd.DataFrame) -> pd.DataFrame:
    """Event features for each UTC hour start in `times`."""
    starts = _utc_ns(events["event_start"]).sort_values().reset_index(drop=True)
    ends = _utc_ns(events["event_end"]).sort_values().reset_index(drop=True)
    t = pd.Series(times, name="t")

    # In progress: the hour [t, t+1h) overlaps an event [start, end).
    covered = set()
    for s, e in zip(events["event_start"], events["event_end"], strict=True):
        s_u, e_u = pd.Timestamp(s).tz_convert("UTC"), pd.Timestamp(e).tz_convert("UTC")
        covered.update(pd.date_range(s_u.floor("h"), e_u - pd.Timedelta(seconds=1), freq="h"))
    in_progress = t.isin(pd.DatetimeIndex(list(covered)).as_unit("ns")) if covered else t != t

    nxt = pd.merge_asof(
        t.to_frame(),
        starts.rename("s").to_frame(),
        left_on="t",
        right_on="s",
        direction="forward",
    )["s"]
    same_day = nxt.dt.tz_convert(TZ).dt.date == t.dt.tz_convert(TZ).dt.date
    to_start = ((nxt - t) / HOUR).where(same_day)

    prev = pd.merge_asof(
        t.to_frame(),
        ends.rename("e").to_frame(),
        left_on="t",
        right_on="e",
        direction="backward",
    )["e"]
    since = (t - prev) / HOUR
    since = since.where(since <= 6)
    return pd.DataFrame(
        {
            "_utc": t,
            "game_in_progress": in_progress.astype("int8").to_numpy(),
            "hours_to_event_start": to_start.to_numpy(dtype=float),
            "hours_since_event_end": since.to_numpy(dtype=float),
        }
    )


def add_events(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Event features for ARENA_LINES; 0 / NaN on other lines."""
    out = panel.assign(_utc=_utc_ns(panel["timestamp"]))
    times = pd.DatetimeIndex(out["_utc"].drop_duplicates().sort_values())
    feats = _event_features(times, events)
    out = out.merge(feats, on="_utc", how="left")
    arena = out["line"].isin(config.ARENA_LINES)
    out["game_in_progress"] = out["game_in_progress"].where(arena, 0).astype("int8")
    for c in ["hours_to_event_start", "hours_since_event_end"]:
        out[c] = out[c].where(arena)
    return out.drop(columns="_utc")


def build_panel() -> pd.DataFrame:
    P = config.DATA_PROCESSED
    delays = pd.read_parquet(P / "delays.parquet")
    end_day = delays["timestamp"].max().tz_localize(None).normalize()
    end = f"{end_day.date()} 23:00"
    panel = build_target(delays, list(config.FORECAST_LINES), config.START_DATE, end)
    panel = add_calendar(panel)
    panel = add_lags(panel)
    panel = add_weather(
        panel,
        pd.read_parquet(P / "weather_hourly.parquet"),
        pd.read_parquet(P / "weather_daily.parquet"),
    )
    panel = add_events(panel, pd.read_parquet(P / "events.parquet"))
    panel["line"] = pd.Categorical(panel["line"], categories=list(config.FORECAST_LINES))
    cols = ["line", "timestamp", TARGET, "incident_count", *FEATURES[1:]]
    return panel[cols].sort_values(["line", "timestamp"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    panel = build_panel()
    path = config.DATA_PROCESSED / "panel_line_hour.parquet"
    panel.to_parquet(path, index=False)
    n_hours = panel["timestamp"].nunique()
    log.info(
        "wrote %s: %d rows = %d lines x %d hours, %s .. %s",
        path.name,
        len(panel),
        panel["line"].nunique(),
        n_hours,
        panel["timestamp"].min(),
        panel["timestamp"].max(),
    )
    return panel


if __name__ == "__main__":
    main()
