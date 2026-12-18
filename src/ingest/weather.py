"""Hourly and daily weather from Environment and Climate Change Canada (OGC API).

Run: ``python -m src.ingest.weather``
Writes ``data/processed/weather_hourly.parquet``, ``data/processed/weather_daily.parquet``
and ``reports/metrics/weather_coverage.json``.

Toronto City (31688) is the primary station; Billy Bishop and Pearson fill gaps
column by column, in that order. Hourly timestamps come from ``UTC_DATE``; if it
is missing, ``LOCAL_DATE`` is read as Local Standard Time (UTC-5, no DST).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import pandas as pd
import requests

import config
from src.io_utils import USER_AGENT

log = logging.getLogger(__name__)

PAGE_LIMIT = 10_000
_LST = "Etc/GMT+5"  # fixed UTC-05:00 (POSIX sign is inverted)

_HOURLY_FIELDS = {
    "TEMP": "temp_c",
    "PRECIP_AMOUNT": "precip_mm",
    "WIND_SPEED": "wind_kmh",
    "VISIBILITY": "visibility_km",
    "WEATHER_ENG_DESC": "weather_desc",
}
_DAILY_FIELDS = {
    "TOTAL_SNOW": "total_snow_cm",
    "SNOW_ON_GROUND": "snow_on_ground_cm",
    "MIN_TEMPERATURE": "min_temp_c",
    "TOTAL_PRECIPITATION": "precip_mm",
}
_ID_FIELDS = ["STN_ID", "CLIMATE_IDENTIFIER", "LOCAL_DATE"]


# --- fetching ------------------------------------------------------------------------


def needs_fetch(path: Path, year: int, now: dt.datetime | None = None) -> bool:
    """True if ``path`` is missing, or was saved before ``year`` ended and is over a day old."""
    if not path.exists():
        return True
    now = now or dt.datetime.now()
    saved = dt.datetime.fromtimestamp(path.stat().st_mtime)
    year_complete = dt.datetime(year + 1, 1, 2)
    return saved < year_complete and now - saved > dt.timedelta(days=1)


def fetch_items(
    collection: str,
    climate_id: str,
    start: str,
    end: str,
    dest: Path,
    *,
    properties: list[str] | None = None,
    session: requests.Session | None = None,
) -> Path:
    """Download every record of ``collection`` for one station and date range to a JSON list.

    Pages through the OGC ``items`` endpoint with ``limit``/``offset`` and writes
    the records' ``properties`` atomically (``.part`` then rename).
    """
    http = session or requests.Session()
    url = f"{config.WEATHER_API}/{collection}/items"
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "f": "json",
            "CLIMATE_IDENTIFIER": climate_id,
            "datetime": f"{start}T00:00:00/{end}T23:59:59",
            "limit": PAGE_LIMIT,
            "offset": offset,
            "skipGeometry": "true",
        }
        if properties:
            params["properties"] = ",".join(properties)
        resp = http.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        resp.raise_for_status()
        payload = resp.json()
        page = [f["properties"] for f in payload.get("features", [])]
        rows.extend(page)
        offset += len(page)
        if not page or offset >= payload.get("numberMatched", 0):
            break
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_text(json.dumps(rows), encoding="utf-8")
    part.replace(dest)
    log.info("%s %s %s..%s: %d records", collection, climate_id, start, end, len(rows))
    return dest


def fetch_hourly(station_id: int, year: int) -> Path:
    """Cached hourly records for one station-year (``data/raw/weather/hourly_<id>_<year>.json``)."""
    dest = config.DATA_RAW / "weather" / f"hourly_{station_id}_{year}.json"
    if needs_fetch(dest, year):
        fields = _ID_FIELDS + ["UTC_DATE", *_HOURLY_FIELDS]
        fetch_items(
            "climate-hourly",
            config.WEATHER_STATIONS[station_id],
            f"{year}-01-01",
            f"{year}-12-31",
            dest,
            properties=fields,
        )
    return dest


def fetch_daily(station_id: int, year: int) -> Path:
    """Cached daily records for one station-year (``data/raw/weather/daily_<id>_<year>.json``)."""
    dest = config.DATA_RAW / "weather" / f"daily_{station_id}_{year}.json"
    if needs_fetch(dest, year):
        fetch_items(
            "climate-daily",
            config.WEATHER_STATIONS[station_id],
            f"{year}-01-01",
            f"{year}-12-31",
            dest,
            properties=_ID_FIELDS + list(_DAILY_FIELDS),
        )
    return dest


# --- parsing -------------------------------------------------------------------------


def _records(path: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def _numeric(df: pd.DataFrame, fields: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for src, dst in fields.items():
        col = df[src] if src in df.columns else pd.Series(None, index=df.index, dtype=object)
        if dst == "weather_desc":
            text = col.astype("string").str.strip()
            out[dst] = text.mask(text.isin(["NA", ""]))
        else:
            out[dst] = pd.to_numeric(col, errors="coerce").astype(float)
    return out


def parse_hourly(path: Path) -> pd.DataFrame:
    """Hourly records to ``[timestamp, temp_c, precip_mm, wind_kmh, visibility_km,
    weather_desc, station]``."""
    df = _records(path)
    utc = df["UTC_DATE"] if "UTC_DATE" in df.columns else pd.Series(None, index=df.index)
    from_utc = pd.to_datetime(utc, utc=True, errors="coerce").dt.tz_convert(config.TZ)
    from_lst = (
        pd.to_datetime(df["LOCAL_DATE"], errors="coerce")
        .dt.tz_localize(_LST)
        .dt.tz_convert(config.TZ)
    )
    out = _numeric(df, _HOURLY_FIELDS)
    out.insert(0, "timestamp", from_utc.where(from_utc.notna(), from_lst))
    out["station"] = pd.to_numeric(df["STN_ID"]).astype(int)
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    return out.drop_duplicates("timestamp").reset_index(drop=True)


def parse_daily(path: Path) -> pd.DataFrame:
    """Daily records to ``[date, total_snow_cm, snow_on_ground_cm, min_temp_c, precip_mm,
    station]``."""
    df = _records(path)
    out = _numeric(df, _DAILY_FIELDS)
    out.insert(0, "date", pd.to_datetime(df["LOCAL_DATE"], errors="coerce").dt.normalize())
    out["station"] = pd.to_numeric(df["STN_ID"]).astype(int)
    out = out.dropna(subset=["date"]).sort_values("date")
    return out.drop_duplicates("date").reset_index(drop=True)


# --- combining -----------------------------------------------------------------------


def fill_gaps(
    primary: pd.DataFrame,
    fallbacks: list[pd.DataFrame],
    cols: list[str],
    key: str = "timestamp",
    source_col: str | None = None,
) -> pd.DataFrame:
    """Combine stations: per row and column, the first non-null value in station order.

    Rows are the union of all stations' keys. ``source_station`` is the station
    that supplied ``source_col`` (default ``cols[0]``), NA if no station had it.
    """
    source_col = source_col or cols[0]
    frames = [f.drop_duplicates(key).set_index(key) for f in [primary, *fallbacks]]
    keys = frames[0].index
    for f in frames[1:]:
        keys = keys.union(f.index)
    keys = keys.sort_values()

    out = pd.DataFrame(index=keys)
    source = pd.Series(pd.NA, index=keys, dtype="Int64")
    for col in cols:
        result = None
        for f in frames:
            values = f[col].reindex(keys) if col in f.columns else pd.Series(pd.NA, index=keys)
            stations = f["station"].reindex(keys)
            if result is None:
                result, fill = values.copy(), values.notna()
            else:
                fill = result.isna() & values.notna()
                result = result.where(~fill, values)
            if col == source_col:
                source = source.where(~fill, stations)
        out[col] = result.infer_objects()
    out["source_station"] = source.astype("Int64")
    return out.rename_axis(key).reset_index()


def add_snowstorm_flag(
    daily: pd.DataFrame, threshold_cm: float = config.SNOWSTORM_CM
) -> pd.DataFrame:
    """Add ``snowstorm_day``: daily snowfall of at least ``threshold_cm`` (missing counts as no)."""
    out = daily.copy()
    out["snowstorm_day"] = (pd.to_numeric(out["total_snow_cm"]) >= threshold_cm).astype(bool)
    return out


# --- pipeline ------------------------------------------------------------------------


def _coverage(df: pd.DataFrame, cols: list[str]) -> dict:
    return {
        "rows": len(df),
        "non_null_share": {c: round(float(df[c].notna().mean()), 4) for c in cols},
        "source_share": {
            str(k): round(float(v), 4)
            for k, v in df["source_station"].value_counts(normalize=True, dropna=False).items()
        },
    }


def main() -> None:
    """Fetch every station's hourly and daily records since EDA start; write combined tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    first = pd.Timestamp(config.EDA_START_DATE).year
    years = range(first, dt.date.today().year + 1)
    order = [config.WEATHER_PRIMARY_STATION, *config.WEATHER_FALLBACK_STATIONS]

    hourly_by_stn = {
        s: pd.concat([parse_hourly(fetch_hourly(s, y)) for y in years], ignore_index=True)
        for s in order
    }
    daily_by_stn = {
        s: pd.concat([parse_daily(fetch_daily(s, y)) for y in years], ignore_index=True)
        for s in order
    }
    hourly_cols = list(_HOURLY_FIELDS.values())
    daily_cols = list(_DAILY_FIELDS.values())
    hourly = fill_gaps(hourly_by_stn[order[0]], [hourly_by_stn[s] for s in order[1:]], hourly_cols)
    daily = fill_gaps(
        daily_by_stn[order[0]],
        [daily_by_stn[s] for s in order[1:]],
        daily_cols,
        key="date",
        source_col="total_snow_cm",
    )
    daily = add_snowstorm_flag(daily)
    start = pd.Timestamp(config.EDA_START_DATE)
    hourly = hourly[hourly["timestamp"] >= start.tz_localize(config.TZ)].reset_index(drop=True)
    daily = daily[daily["date"] >= start].reset_index(drop=True)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(config.DATA_PROCESSED / "weather_hourly.parquet", index=False)
    daily.to_parquet(config.DATA_PROCESSED / "weather_daily.parquet", index=False)
    summary = {
        "hourly": _coverage(hourly, hourly_cols),
        "daily": _coverage(daily, daily_cols),
        "snowstorm_threshold_cm": config.SNOWSTORM_CM,
        "snowstorm_days_by_year": {
            str(k): int(v)
            for k, v in daily.groupby(daily["date"].dt.year)["snowstorm_day"].sum().items()
        },
        "range": [str(hourly["timestamp"].min()), str(hourly["timestamp"].max())],
    }
    config.METRICS.mkdir(parents=True, exist_ok=True)
    (config.METRICS / "weather_coverage.json").write_text(json.dumps(summary, indent=2))
    log.info("weather: %d hours, %d days", len(hourly), len(daily))


if __name__ == "__main__":
    main()
