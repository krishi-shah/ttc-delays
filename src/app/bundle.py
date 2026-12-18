"""Small, committed data bundle the Streamlit dashboard reads (``reports/app/``).

Run: ``python -m src.app.bundle`` (after ``make data train causal``).

The dashboard never touches ``data/``: everything it shows is aggregated here or copied from
``reports/``, so the app runs from a fresh clone without downloading anything.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger(__name__)

MAX_BYTES = 25 * 1024**2
COPIED_METRICS = (
    "did_results.csv",
    "snow_effects.csv",
    "forecast_results.csv",
    "forecast_results_observed_weather.csv",
    "risk_results.csv",
    "risk_next_week.parquet",
    "anomalies.csv",
    "level_shifts.csv",
)
COPIED_FIGURES = (
    "shap_summary.png",
    "event_study_games.png",
    "snow_effects.png",
    "risk_calibration.png",
)
COPIED_REPORTS = ("anomaly_context.csv",)
BUNDLE_FILES = (
    "hour_dow_heatmap.parquet",
    "station_year_cause.parquet",
    "forecast_next_week.parquet",
    "last_week_actuals.parquet",
    "top_causes.parquet",
    "headline.json",
    "key_results.json",
    "station_weekly.parquet",
    *COPIED_METRICS,
    *COPIED_FIGURES,
    *COPIED_REPORTS,
)
TOP_CAUSES_PER_LINE = 15


def _local(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(config.TZ)


def hour_dow_heatmap(delays: pd.DataFrame) -> pd.DataFrame:
    """Delay minutes and incidents per forecast line x weekday x hour (full grid, zero-filled)."""
    d = delays[delays["line"].isin(config.FORECAST_LINES)]
    local = _local(d["timestamp"])
    g = (
        d.assign(dow=local.dt.day_of_week, hour=local.dt.hour)
        .groupby(["line", "dow", "hour"], observed=True)["min_delay"]
        .agg(minutes="sum", incidents="size")
    )
    grid = pd.MultiIndex.from_product(
        [list(config.FORECAST_LINES), range(7), range(24)], names=["line", "dow", "hour"]
    )
    out = g.reindex(grid, fill_value=0).reset_index()
    out["line"] = out["line"].astype(str)
    return out


def station_year_cause(delays: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Minutes and incidents per station x year x cause, with station coordinates (NaN if the
    station is not in the station table)."""
    d = delays.assign(
        year=_local(delays["timestamp"]).dt.year,
        cause=delays["cause_desc"].fillna(delays["cause_code"]).fillna("Unknown").astype(str),
        station=delays["station"].fillna("UNKNOWN").astype(str),
    )
    g = (
        d.groupby(["station", "year", "cause"])["min_delay"]
        .agg(minutes="sum", incidents="size")
        .reset_index()
    )
    coords = stations[["station", "lat", "lon"]].drop_duplicates("station")
    return g.merge(coords, on="station", how="left")


def last_week_actuals(delays: pd.DataFrame) -> pd.DataFrame:
    """Hourly delay minutes per forecast line over the last 7 local days of data, zero-filled."""
    d = delays[delays["line"].isin(config.FORECAST_LINES)]
    end = _local(delays["timestamp"]).max().normalize() + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=7)
    hours = pd.date_range(
        start.tz_convert("UTC"), end.tz_convert("UTC"), freq="h", inclusive="left"
    )
    d = d[d["timestamp"] >= start]
    hour = d["timestamp"].dt.tz_convert("UTC").dt.floor("h")
    g = d.assign(hour=hour).groupby(["line", "hour"], observed=True)["min_delay"].sum()
    grid = pd.MultiIndex.from_product([list(config.FORECAST_LINES), hours], names=["line", "hour"])
    out = g.reindex(grid, fill_value=0).rename("minutes").reset_index()
    out["timestamp"] = out.pop("hour").dt.tz_convert(config.TZ)
    out["line"] = out["line"].astype(str)
    return out[["line", "timestamp", "minutes"]]


def top_causes(delays: pd.DataFrame, n: int = TOP_CAUSES_PER_LINE) -> pd.DataFrame:
    """The ``n`` causes with the most delay minutes per forecast line, since ``START_DATE``."""
    since = pd.Timestamp(config.START_DATE, tz=config.TZ)
    d = delays[delays["line"].isin(config.FORECAST_LINES) & (delays["timestamp"] >= since)]
    d = d.assign(cause=d["cause_desc"].fillna(d["cause_code"]).fillna("Unknown").astype(str))
    g = (
        d.groupby(["line", "cause"], observed=True)["min_delay"]
        .agg(minutes="sum", incidents="size")
        .reset_index()
        .sort_values(["line", "minutes"], ascending=[True, False])
    )
    g["line"] = g["line"].astype(str)
    return g.groupby("line").head(n).reset_index(drop=True)


def station_weekly(delays: pd.DataFrame) -> pd.DataFrame:
    """Weekly delay minutes per station with the anomaly detector's threshold and spike flag."""
    from src.anomaly.detect import flag_spikes, weekly_station_minutes

    cols = ["station", "week_start", "minutes", "threshold", "is_spike"]
    return flag_spikes(weekly_station_minutes(delays))[cols]


def headline(delays: pd.DataFrame) -> dict:
    local = _local(delays["timestamp"])
    return {
        "total_incidents": int(len(delays)),
        "total_minutes": int(delays["min_delay"].sum()),
        "years_covered": int(local.dt.year.nunique()),
        "first_date": str(local.min().date()),
        "last_date": str(local.max().date()),
    }


def build_bundle(
    out: Path = config.APP_DATA,
    delays: pd.DataFrame | None = None,
    stations: pd.DataFrame | None = None,
    metrics: Path = config.METRICS,
    figures: Path = config.FIGURES,
    max_bytes: int = MAX_BYTES,
) -> dict[str, int]:
    """Write every file in ``BUNDLE_FILES`` to ``out``; return bytes per file.

    Raises ``ValueError`` if the bundle is larger than ``max_bytes``."""
    if delays is None:
        delays = pd.read_parquet(config.DATA_PROCESSED / "delays.parquet")
    if stations is None:
        stations = pd.read_parquet(config.DATA_PROCESSED / "stations.parquet")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hour_dow_heatmap(delays).to_parquet(out / "hour_dow_heatmap.parquet", index=False)
    station_year_cause(delays, stations).to_parquet(out / "station_year_cause.parquet", index=False)
    last_week_actuals(delays).to_parquet(out / "last_week_actuals.parquet", index=False)
    top_causes(delays).to_parquet(out / "top_causes.parquet", index=False)
    head = headline(delays)
    (out / "headline.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
    shutil.copyfile(metrics / "forecast_next_week.parquet", out / "forecast_next_week.parquet")
    for name in COPIED_METRICS:
        shutil.copyfile(metrics / name, out / name)
    for name in COPIED_FIGURES:
        shutil.copyfile(figures / name, out / name)
    for name in COPIED_REPORTS:
        shutil.copyfile(metrics.parent / name, out / name)
    station_weekly(delays).to_parquet(out / "station_weekly.parquet", index=False)
    from src.report_numbers import key_results

    k = key_results(metrics.parent, headline=head)
    (out / "key_results.json").write_text(json.dumps(k, indent=2), encoding="utf-8")
    sizes = {name: (out / name).stat().st_size for name in BUNDLE_FILES}
    total = sum(sizes.values())
    if total > max_bytes:
        raise ValueError(f"app bundle is {total / 1024**2:.1f} MB, over {max_bytes / 1024**2:g} MB")
    return sizes


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sizes = build_bundle()
    log.info("app bundle: %d files, %.2f MB", len(sizes), sum(sizes.values()) / 1024**2)


if __name__ == "__main__":
    main()
