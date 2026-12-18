import json

import pandas as pd
import pytest

import config
from src.app.bundle import BUNDLE_FILES, MAX_BYTES, build_bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("app")
    delays = pd.read_parquet(config.DATA_SAMPLE / "delays_sample.parquet")
    stations = pd.read_parquet(config.DATA_SAMPLE / "stations_sample.parquet")
    sizes = build_bundle(out, delays=delays, stations=stations)
    return out, sizes, delays


def test_bundle_from_sample_under_limit(bundle):
    out, sizes, _ = bundle
    assert set(sizes) == set(BUNDLE_FILES)
    for name in BUNDLE_FILES:
        assert (out / name).exists(), name
        assert sizes[name] == (out / name).stat().st_size
    assert sum(sizes.values()) < MAX_BYTES == 25 * 1024**2


def test_headline_matches_delays(bundle):
    out, _, delays = bundle
    h = json.loads((out / "headline.json").read_text())
    assert h["total_incidents"] == len(delays)
    assert h["total_minutes"] == int(delays["min_delay"].sum())
    assert h["first_date"] == str(delays["timestamp"].min().date())
    assert h["last_date"] == str(delays["timestamp"].max().date())


def test_station_year_cause_totals_and_coords(bundle):
    out, _, delays = bundle
    syc = pd.read_parquet(out / "station_year_cause.parquet")
    assert {"station", "year", "cause", "minutes", "incidents", "lat", "lon"} <= set(syc.columns)
    assert syc["minutes"].sum() == delays["min_delay"].sum()
    assert syc["incidents"].sum() == len(delays)
    assert syc["lat"].notna().any()


def test_heatmap_full_grid(bundle):
    out, _, delays = bundle
    hm = pd.read_parquet(out / "hour_dow_heatmap.parquet")
    for line in config.FORECAST_LINES:
        g = hm[hm["line"] == line]
        assert len(g) == 7 * 24
    sub = delays[delays["line"].isin(config.FORECAST_LINES)]
    assert hm["minutes"].sum() == pytest.approx(sub["min_delay"].sum())


def test_last_week_actuals_is_last_seven_days(bundle):
    out, _, delays = bundle
    lw = pd.read_parquet(out / "last_week_actuals.parquet")
    end = delays["timestamp"].max().tz_convert(config.TZ).normalize() + pd.Timedelta(days=1)
    assert lw["timestamp"].min() >= end - pd.Timedelta(days=7)
    assert set(lw["line"]) == set(config.FORECAST_LINES)
    sub = delays[
        delays["line"].isin(config.FORECAST_LINES) & (delays["timestamp"] >= lw["timestamp"].min())
    ]
    assert lw["minutes"].sum() == pytest.approx(sub["min_delay"].sum())


def test_over_limit_raises(tmp_path):
    delays = pd.read_parquet(config.DATA_SAMPLE / "delays_sample.parquet")
    stations = pd.read_parquet(config.DATA_SAMPLE / "stations_sample.parquet")
    with pytest.raises(ValueError, match="MB"):
        build_bundle(tmp_path, delays=delays, stations=stations, max_bytes=1000)


def test_station_weekly_matches_anomaly_detector(bundle):
    from src.anomaly.detect import flag_spikes, weekly_station_minutes

    out, _, delays = bundle
    sw = pd.read_parquet(out / "station_weekly.parquet")
    expect = flag_spikes(weekly_station_minutes(delays))
    assert len(sw) == len(expect)
    assert sw["minutes"].sum() == expect["minutes"].sum()
    assert sw["is_spike"].sum() == expect["is_spike"].sum()


def test_bundle_key_results_use_bundle_headline(bundle):
    out, _, delays = bundle
    k = json.loads((out / "key_results.json").read_text())
    assert k["data"]["incidents"] == len(delays)
    assert {"forecast", "risk", "game_nights", "snow", "anomalies"} <= set(k)
