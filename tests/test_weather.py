"""Tests for ECCC weather ingestion (offline)."""

import datetime as dt
import json
import os

import pandas as pd
import pytest

import config
from src.ingest.weather import (
    add_snowstorm_flag,
    fetch_items,
    fill_gaps,
    needs_fetch,
    parse_daily,
    parse_hourly,
)
from tests.fakes import FakeSession, json_response

TZ = "America/Toronto"


# --- parsing -----------------------------------------------------------------------


def test_lst_converted_to_toronto_time(sample_dir):
    df = parse_hourly(sample_dir / "eccc_hourly_sample.json")  # LOCAL_DATE 01:00 LST on 2026-07-01
    row = df[df["timestamp"] == pd.Timestamp("2026-07-01 02:00", tz=TZ)]
    assert len(row) == 1  # 01:00 LST == 02:00 EDT
    assert row["temp_c"].iloc[0] == pytest.approx(26.3)


def test_lst_used_when_utc_missing(tmp_path):
    rows = [
        {"STN_ID": 1, "LOCAL_DATE": "2026-07-01 01:00:00", "UTC_DATE": None, "TEMP": 20.0},
        {"STN_ID": 1, "LOCAL_DATE": "2026-01-15 01:00:00", "UTC_DATE": None, "TEMP": -5.0},
    ]
    p = tmp_path / "h.json"
    p.write_text(json.dumps(rows))
    ts = parse_hourly(p)["timestamp"].tolist()
    assert ts == [
        pd.Timestamp("2026-01-15 01:00", tz=TZ),  # standard time: LST == local
        pd.Timestamp("2026-07-01 02:00", tz=TZ),  # summer: LST + 1 h
    ]


def test_parse_hourly_columns_sorted_and_na_description(sample_dir):
    df = parse_hourly(sample_dir / "eccc_hourly_sample.json")
    assert list(df.columns) == [
        "timestamp",
        "temp_c",
        "precip_mm",
        "wind_kmh",
        "visibility_km",
        "weather_desc",
        "station",
    ]
    assert df["timestamp"].is_monotonic_increasing and df["timestamp"].is_unique
    assert df["weather_desc"].isna().all()  # ECCC writes "NA" for no observation
    assert set(df["station"]) == {31688}


def test_parse_daily(sample_dir):
    df = parse_daily(sample_dir / "eccc_daily_sample.json")
    assert list(df.columns) == [
        "date",
        "total_snow_cm",
        "snow_on_ground_cm",
        "min_temp_c",
        "precip_mm",
        "station",
    ]
    snow = df.set_index("date")["total_snow_cm"]
    assert snow[pd.Timestamp("2026-01-15")] == pytest.approx(20.2)
    assert df["date"].is_monotonic_increasing


# --- gap filling ---------------------------------------------------------------------


def _hourly(temps, station, hours=(0, 1)):
    return pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(f"2026-01-01 0{h}:00", tz=TZ) for h in hours],
            "temp_c": temps,
            "wind_kmh": [None] * len(temps),
            "station": station,
        }
    )


def test_fill_gaps_uses_fallback_and_records_source():
    out = fill_gaps(_hourly([1.0, None], 31688), [_hourly([9.0, 2.0], 51459)], ["temp_c"])
    assert out["temp_c"].tolist() == [1.0, 2.0]
    assert out["source_station"].tolist() == [31688, 51459]


def test_fill_gaps_columns_independent_and_station_order():
    p = _hourly([1.0, 2.0], 31688)
    bb = _hourly([5.0, 5.0], 48549).assign(wind_kmh=[None, 7.0])
    pe = _hourly([6.0, 6.0], 51459).assign(wind_kmh=[11.0, 12.0])
    out = fill_gaps(p, [bb, pe], ["temp_c", "wind_kmh"])
    assert out["temp_c"].tolist() == [1.0, 2.0]
    assert out["wind_kmh"].tolist() == [11.0, 7.0]  # Billy Bishop before Pearson
    assert out["source_station"].tolist() == [31688, 31688]


def test_fill_gaps_keeps_hours_missing_from_primary():
    out = fill_gaps(_hourly([1.0], 31688, hours=(0,)), [_hourly([9.0, 2.0], 51459)], ["temp_c"])
    assert out["temp_c"].tolist() == [1.0, 2.0]
    assert out["timestamp"].is_monotonic_increasing


def test_fill_gaps_source_na_when_nobody_has_value():
    out = fill_gaps(
        _hourly([None], 31688, hours=(0,)), [_hourly([None], 51459, hours=(0,))], ["temp_c"]
    )
    assert out["source_station"].isna().all()


def test_fill_gaps_daily_key_and_source_col():
    day = pd.Timestamp("2026-01-15")
    city = pd.DataFrame(
        {"date": [day], "total_snow_cm": [None], "min_temp_c": [-8.0], "station": 31688}
    )
    pear = pd.DataFrame(
        {"date": [day], "total_snow_cm": [20.2], "min_temp_c": [-9.0], "station": 51459}
    )
    out = fill_gaps(
        city, [pear], ["total_snow_cm", "min_temp_c"], key="date", source_col="total_snow_cm"
    )
    row = out.iloc[0]
    assert (
        row["total_snow_cm"] == 20.2
        and row["min_temp_c"] == -8.0
        and row["source_station"] == 51459
    )


# --- snowstorm flag ------------------------------------------------------------------


@pytest.mark.parametrize("cm,flag", [(9.9, False), (10.0, True), (25.0, True), (None, False)])
def test_snowstorm_threshold(cm, flag):
    out = add_snowstorm_flag(pd.DataFrame({"total_snow_cm": [cm]}, dtype=float))
    assert out["snowstorm_day"].tolist() == [flag]
    assert out["snowstorm_day"].dtype == bool


def test_snowstorm_threshold_configurable():
    out = add_snowstorm_flag(pd.DataFrame({"total_snow_cm": [6.0]}), threshold_cm=5.0)
    assert out["snowstorm_day"].tolist() == [True]


# --- fetching ------------------------------------------------------------------------


def test_fetch_items_paginates_and_caches(tmp_path):
    def handler(url, params):
        start = params["offset"]
        n = max(0, min(params["limit"], 12_000 - start))
        feats = [{"properties": {"LOCAL_DATE": f"r{start + i}"}} for i in range(n)]
        return json_response({"numberMatched": 12_000, "features": feats})

    session = FakeSession(handler)
    dest = tmp_path / "hourly_31688_2025.json"
    out = fetch_items(
        "climate-hourly", "6158355", "2025-01-01", "2025-12-31", dest, session=session
    )
    rows = json.loads(out.read_text())
    assert len(rows) == 12_000 and rows[0] == {"LOCAL_DATE": "r0"}
    params = [p for _, p, _ in session.requests]
    assert [p["offset"] for p in params] == [0, 10_000]
    assert params[0]["CLIMATE_IDENTIFIER"] == "6158355"
    assert params[0]["datetime"].startswith("2025-01-01") and "2025-12-31" in params[0]["datetime"]
    assert session.requests[0][0] == f"{config.WEATHER_API}/climate-hourly/items"
    assert not list(tmp_path.glob("*.part"))


def test_needs_fetch_rules(tmp_path):
    now = dt.datetime(2026, 12, 18, 12, 0)
    p = tmp_path / "x.json"
    assert needs_fetch(p, 2025, now)  # missing
    p.write_text("[]")
    _set_mtime(p, dt.datetime(2026, 3, 1))
    assert not needs_fetch(p, 2025, now)  # fetched after 2025 ended: complete
    _set_mtime(p, dt.datetime(2025, 12, 20))
    assert needs_fetch(p, 2025, now)  # fetched mid-year: partial, refresh
    _set_mtime(p, dt.datetime(2026, 12, 18, 6, 0))
    assert not needs_fetch(p, 2026, now)  # current year, fetched today
    _set_mtime(p, dt.datetime(2026, 12, 16))
    assert needs_fetch(p, 2026, now)  # current year, older than a day


def _set_mtime(p, when: dt.datetime) -> None:
    ts = when.timestamp()
    os.utime(p, (ts, ts))
