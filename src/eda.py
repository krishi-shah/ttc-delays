"""Exploratory-analysis helpers: pure functions on the processed tables, returning tidy frames.

The notebook `notebooks/01_eda.ipynb` is a thin layer over these.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from config import TREAT_RADIUS_KM

_BY_RANGE = {"month": range(1, 13), "dow": range(7), "hour": range(24)}


def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        df.groupby(keys, observed=True)["min_delay"]
        .agg(minutes="sum", incidents="size")
        .reset_index()
        .astype({"minutes": "int64", "incidents": "int64"})
    )


def minutes_by(delays: pd.DataFrame, by: Literal["year", "month", "dow", "hour"]) -> pd.DataFrame:
    """Total delay minutes and incident counts by calendar unit (dow: Monday=0), zero-filled."""
    ts = delays["timestamp"]
    key = {"year": ts.dt.year, "month": ts.dt.month, "dow": ts.dt.day_of_week, "hour": ts.dt.hour}[
        by
    ]
    out = _agg(delays.assign(**{by: key}), [by])
    full = _BY_RANGE.get(by, range(int(key.min()), int(key.max()) + 1))
    return (
        out.set_index(by)
        .reindex(pd.Index(list(full), name=by), fill_value=0)
        .reset_index()[[by, "minutes", "incidents"]]
    )


def top_n(delays: pd.DataFrame, col: Literal["station", "cause_desc"], n: int = 15) -> pd.DataFrame:
    """The n values of `col` with the most delay minutes, descending."""
    out = _agg(delays.dropna(subset=[col]), [col])
    return out.sort_values(["minutes", col], ascending=[False, True]).head(n).reset_index(drop=True)


def daily_minutes(delays: pd.DataFrame, mode: str = "subway") -> pd.DataFrame:
    """Minutes and incidents per local date and line, zero-filled over the full date range."""
    df = delays[delays["mode"] == mode]
    df = df.assign(date=df["timestamp"].dt.tz_localize(None).dt.normalize())
    out = _agg(df, ["date", "line"])
    dates = pd.date_range(out["date"].min(), out["date"].max(), freq="D")
    lines = sorted(out["line"].dropna().unique())
    idx = pd.MultiIndex.from_product([dates, lines], names=["date", "line"])
    return out.set_index(["date", "line"]).reindex(idx, fill_value=0).reset_index()


def _compare(per_day: pd.DataFrame, group: str) -> pd.DataFrame:
    return (
        per_day.groupby(group)["minutes"]
        .agg(days="size", mean_minutes="mean", median_minutes="median")
        .reset_index()
    )


def snow_vs_other(daily: pd.DataFrame, weather_daily: pd.DataFrame) -> pd.DataFrame:
    """Mean/median system delay minutes per day on snowstorm days vs all other days."""
    per_day = daily.groupby("date", as_index=False)["minutes"].sum()
    w = weather_daily[["date", "snowstorm_day"]].assign(date=lambda d: pd.to_datetime(d["date"]))
    per_day = per_day.merge(w, on="date", how="inner")
    per_day["day_type"] = per_day["snowstorm_day"].map({True: "snowstorm", False: "other"})
    return _compare(per_day, "day_type")


def arena_game_night_vs_other(
    delays: pd.DataFrame,
    stations: pd.DataFrame,
    events: pd.DataFrame,
    radius_km: float = TREAT_RADIUS_KM,
) -> pd.DataFrame:
    """Raw comparison of 17:00-24:00 delay minutes at stations within `radius_km` of a venue,
    on nights with a final home game vs every other night in the delays' date range."""
    near = set(stations.loc[stations["dist_nearest_venue_km"] <= radius_km, "station"])
    local = delays["timestamp"].dt.tz_localize(None)
    dates = pd.date_range(local.min().normalize(), local.max().normalize(), freq="D")
    ev = delays[(local.dt.hour >= 17) & delays["station"].isin(near)]
    ev = ev.assign(date=ev["timestamp"].dt.tz_localize(None).dt.normalize())
    per_night = ev.groupby("date")["min_delay"].sum().astype("int64").reindex(dates, fill_value=0)
    per_night = per_night.rename_axis("date").rename("minutes").reset_index()
    finals = events[events["status"] == "final"]
    game_dates = set(finals["event_start"].dt.tz_localize(None).dt.normalize())
    per_night["night_type"] = per_night["date"].isin(game_dates).map({True: "game", False: "other"})
    return _compare(per_night, "night_type").rename(columns={"days": "nights"})


def line_eligibility(
    daily: pd.DataFrame, min_active_last12: int = 11, min_history_months: int = 24
) -> pd.DataFrame:
    """Per line: months with any delay minutes in the 12 months ending at the data's last month,
    months of history since the first active month, and whether both rules are met."""
    m = daily.assign(month=daily["date"].dt.to_period("M"))
    monthly = m.groupby(["line", "month"])["minutes"].sum().reset_index()
    last = m["month"].max()
    window = pd.period_range(last - 11, last, freq="M")
    rows = []
    for line, g in monthly.groupby("line"):
        active = g.loc[g["minutes"] > 0, "month"]
        first = active.min() if len(active) else None
        history = (last - first).n + 1 if first is not None else 0
        last12 = int(active.isin(window).sum())
        rows.append(
            {
                "line": line,
                "first_active_month": str(first) if first is not None else None,
                "last_active_month": str(active.max()) if len(active) else None,
                "months_active_last12": last12,
                "months_history": history,
                "eligible": last12 >= min_active_last12 and history >= min_history_months,
            }
        )
    return pd.DataFrame(rows)


def covid_periods(delays: pd.DataFrame, start: str, window: tuple[str, str]) -> pd.DataFrame:
    """Daily delay rates before, during and after the COVID window (inclusive), from `start`
    through the last date in `delays`."""
    local = delays["timestamp"].dt.tz_localize(None)
    w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    last = local.max().normalize()
    bounds = {
        "pre": (pd.Timestamp(start), w0 - pd.Timedelta(days=1)),
        "covid": (w0, w1),
        "post": (w1 + pd.Timedelta(days=1), last),
    }
    rows = []
    for period, (a, b) in bounds.items():
        g = delays[(local >= a) & (local < b + pd.Timedelta(days=1))]
        days = (b - a).days + 1
        minutes = int(g["min_delay"].sum())
        rows.append(
            {
                "period": period,
                "first_date": str(a.date()),
                "last_date": str(b.date()),
                "days": days,
                "minutes_per_day": minutes / days,
                "incidents_per_day": len(g) / days,
                "zero_share": float((g["min_delay"] == 0).mean()) if len(g) else float("nan"),
                "minutes_per_incident": minutes / len(g) if len(g) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
