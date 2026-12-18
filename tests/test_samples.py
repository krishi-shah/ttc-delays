"""The committed sample bundle that later tests and CI run on."""

import pandas as pd

import config

WINDOW = (pd.Timestamp("2025-01-06", tz=config.TZ), pd.Timestamp("2025-03-03", tz=config.TZ))
FILES = [
    "subway_delays_sample.csv",
    "delays_sample.parquet",
    "weather_hourly_sample.parquet",
    "weather_daily_sample.parquet",
    "events_sample.parquet",
    "stations_sample.parquet",
    "panel_sample.parquet",
]


def test_sample_files_exist_and_small():
    paths = [config.DATA_SAMPLE / f for f in FILES]
    assert all(p.exists() for p in paths), [p.name for p in paths if not p.exists()]
    total = sum(p.stat().st_size for p in config.DATA_SAMPLE.rglob("*") if p.is_file())
    assert total < 5 * 1024 * 1024


def test_raw_sample_stratified_across_years():
    raw = pd.read_csv(config.DATA_SAMPLE / "subway_delays_sample.csv", dtype=str)
    assert len(raw) == 2000
    years = pd.to_datetime(raw["date"], format="mixed").dt.year
    assert years.nunique() >= 12 and years.value_counts().min() >= 100
    assert {"date", "time", "station", "code", "min delay", "line", "source_file"} <= set(raw)


def test_processed_samples_share_the_8_week_window():
    d = pd.read_parquet(config.DATA_SAMPLE / "delays_sample.parquet")
    h = pd.read_parquet(config.DATA_SAMPLE / "weather_hourly_sample.parquet")
    e = pd.read_parquet(config.DATA_SAMPLE / "events_sample.parquet")
    w = pd.read_parquet(config.DATA_SAMPLE / "weather_daily_sample.parquet")
    for ts in (d["timestamp"], h["timestamp"], e["event_start"]):
        assert ts.min() >= WINDOW[0] and ts.max() < WINDOW[1]
    assert len(h) == 8 * 7 * 24
    assert w["date"].nunique() == 56 and w["snowstorm_day"].sum() >= 1
    assert set(d["mode"]) == {"subway"} and "station" in d.columns
    assert {"Maple Leafs", "Raptors"} <= set(e["team"])


def test_stations_sample_covers_delay_stations():
    d = pd.read_parquet(config.DATA_SAMPLE / "delays_sample.parquet")
    s = pd.read_parquet(config.DATA_SAMPLE / "stations_sample.parquet")
    assert set(d["station"].dropna()) <= set(s["station"])
    assert {"dist_nearest_venue_km", "lat", "lon"} <= set(s.columns)


def test_panel_sample_is_complete_grid_with_features():
    from src.features.build import FEATURES

    p = pd.read_parquet(config.DATA_SAMPLE / "panel_sample.parquet")
    assert set(FEATURES) <= set(p.columns)
    assert p["timestamp"].min() == WINDOW[0] and p["timestamp"].max() < WINDOW[1]
    assert len(p) == len(config.FORECAST_LINES) * 8 * 7 * 24
    assert p["lag_168"].notna().all()  # lags computed on full history, not on the slice
