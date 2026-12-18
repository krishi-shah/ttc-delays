"""Tests for GTFS stops loading, station-name normalisation, matching and distances."""

import zipfile

import pandas as pd
import pytest

import config
from src.clean.stations import (
    SRT_STATIONS,
    add_venue_distances,
    build_station_map,
    coverage,
    haversine_km,
    match_station,
    normalize_name,
    subway_station_table,
)
from src.ingest.gtfs import load_stops


@pytest.fixture
def stops(sample_dir) -> pd.DataFrame:
    return load_stops(sample_dir / "stops_sample.csv")


@pytest.fixture
def canon(stops) -> list[str]:
    return subway_station_table(stops)["station"].tolist()


# --- GTFS ----------------------------------------------------------------------


def test_load_stops_flags_subway_stops_from_route_type(tmp_path):
    p = tmp_path / "gtfs.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("routes.txt", "route_id,route_short_name,route_type\n1,1,1\n504,504,0\n")
        z.writestr("trips.txt", "route_id,service_id,trip_id\n1,a,t1\n504,a,t2\n")
        z.writestr("stop_times.txt", "trip_id,stop_id,stop_sequence\nt1,s1,1\nt2,s2,1\n")
        z.writestr(
            "stops.txt",
            "stop_id,stop_name,stop_lat,stop_lon\n"
            "s1,Union Station - Northbound Platform,43.645,-79.380\n"
            "s2,King St at Spadina,43.645,-79.395\n"
            "s3,Unused,43.0,-79.0\n",
        )
    out = load_stops(p)
    assert dict(zip(out["stop_id"], out["is_subway"], strict=True)) == {
        "s1": True,
        "s2": False,
        "s3": False,
    }
    assert out["stop_lat"].dtype == float


# --- normalisation -------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Bathurst Station", "BATHURST"),
        ("BATHURST STN", "BATHURST"),
        ("St. George Stn.", "ST GEORGE"),
        ("SHEPPARD-YONGE STATION", "SHEPPARD YONGE"),
        ("Kennedy Station - Platform", "KENNEDY"),
        ("KENNEDY BD STATION", "KENNEDY"),
        ("ST GEORGE YUS STATION", "ST GEORGE"),
        ("EGLINTON STATION (APPR", "EGLINTON"),
        ("KENNEDY BD STATION - P", "KENNEDY"),
        ("FINCH STATION PLATFORM", "FINCH"),
        ("UNION TO KING STATIONS", "UNION"),
        ("KIPLING TO JANE", "KIPLING"),
        ("Queen's Park Station - Northbound Platform", "QUEENS PARK"),
        ("Union Station - Northbound Platform Towards Finch", "UNION"),
        ("DUNDAS WEST STATIO", "DUNDAS WEST"),
        ("MAIN STREET STATION", "MAIN STREET"),
        ("KIPLING STATION PLATFO", "KIPLING"),  # truncated PLATFORM
        ("KENNEDY BD STATION PLA", "KENNEDY"),
        ("COXWELL STATION APPROA", "COXWELL"),  # truncated APPROACH
        ("UNION STATION TOWARDS", "UNION"),
        ("LAWRENCE STATION- DEPA", "LAWRENCE"),  # hyphen without leading space
        ("TORONTO", "TORONTO"),
        ("", ""),
    ],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


# --- station table ---------------------------------------------------------------


def test_station_table_merges_platforms_and_renames(stops):
    table = subway_station_table(stops).set_index("station")
    assert table.index.is_unique
    assert (
        "BLOOR YONGE" in table.index and "BLOOR" not in table.index and "YONGE" not in table.index
    )
    assert {"UNION", "KING", "ST ANDREW", "CEDARVALE", "TMU", "SHEPPARD YONGE"} <= set(table.index)
    assert "BAY ST AT FRONT ST WEST" not in table.index  # bus stop, not subway
    union = stops[
        stops["stop_name"].str.upper().str.startswith("UNION STATION") & stops["is_subway"]
    ]
    assert table.loc["UNION", "lat"] == pytest.approx(union["stop_lat"].mean())


def test_station_table_adds_closed_srt_stations(stops):
    table = subway_station_table(stops).set_index("station")
    assert set(SRT_STATIONS) <= set(table.index)
    assert table.loc["MCCOWAN", "source"] == "manual"
    assert table.loc["KENNEDY", "source"] == "gtfs"


# --- matching --------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected,method",
    [
        ("BATHURST STATION", "BATHURST", "exact"),
        ("COXWEL STATION", "COXWELL", "fuzzy"),
        ("ST CLAIR WEST STN", "ST CLAIR WEST", "exact"),
        ("ST CLAIR STATION", "ST CLAIR", "exact"),
        ("VMC STATION", "VAUGHAN METROPOLITAN CENTRE", "alias"),
        ("VAUGHAN MC STATION", "VAUGHAN METROPOLITAN CENTRE", "alias"),
        ("BLOOR STATION", "BLOOR YONGE", "alias"),
        ("YONGE BD STATION", "BLOOR YONGE", "alias"),
        ("SHEPPARD STATION", "SHEPPARD YONGE", "alias"),
        ("DUNDAS STATION", "TMU", "alias"),
        ("EGLINTON WEST STATION", "CEDARVALE", "alias"),
        ("KENNEDY SRT STATION", "KENNEDY", "exact"),
        ("SCARB CENTRE STATION", "SCARBOROUGH CENTRE", "alias"),
        ("SCARB CTR STATION", "SCARBOROUGH CENTRE", "alias"),
        ("NORTH YORK CTR STATION", "NORTH YORK CENTRE", "alias"),
        ("WILSON CARHOUSE", None, "none"),
        ("DAVISVILLE BUILD UP", None, "none"),
        ("KEELE YARD", None, "none"),
        ("BLOOR DANFORTH SUBWAY", None, "none"),
    ],
)
def test_match_station(raw, expected, method, canon):
    station, score, how = match_station(raw, canon)
    assert (station, how) == (expected, method)
    assert 0 <= score <= 100


def test_fuzzy_respects_threshold(canon):
    assert match_station("COXWEL STATION", canon, threshold=99)[0] is None


def test_build_station_map_aggregates_subway_only(canon):
    delays = pd.DataFrame(
        {
            "mode": ["subway", "subway", "subway", "streetcar"],
            "station_raw": ["UNION STATION", "UNION STATION", "KEELE YARD", "UNION STATION"],
            "min_delay": pd.array([5, 0, 7, 100], dtype="Int64"),
        }
    )
    stations = pd.DataFrame({"station": canon})
    m = build_station_map(delays, stations).set_index("station_raw")
    assert m.loc["UNION STATION", "n_rows"] == 2 and m.loc["UNION STATION", "delay_minutes"] == 5
    assert m.loc["UNION STATION", "station"] == "UNION"
    assert pd.isna(m.loc["KEELE YARD", "station"])
    assert list(m.index) == ["KEELE YARD", "UNION STATION"]  # sorted by minutes desc


def test_coverage_weighted_by_minutes():
    m = pd.DataFrame({"station": ["A", None], "delay_minutes": [90, 10]})
    assert coverage(m) == pytest.approx(0.9)


# --- distances -------------------------------------------------------------------


def test_haversine_union_to_scotiabank():
    lat, lon = config.VENUES["Scotiabank Arena"]
    assert haversine_km(43.6453, -79.3806, lat, lon) == pytest.approx(0.25, abs=0.1)


def test_haversine_vectorised_and_zero():
    out = haversine_km(pd.Series([43.0, 44.0]), pd.Series([-79.0, -79.0]), 43.0, -79.0)
    assert out[0] == pytest.approx(0.0) and out[1] == pytest.approx(111.2, abs=0.5)


def test_add_venue_distances(stops):
    table = add_venue_distances(subway_station_table(stops)).set_index("station")
    for col in ("dist_scotiabank_km", "dist_rogers_km", "dist_nearest_venue_km"):
        assert col in table.columns
    assert table.loc["UNION", "dist_nearest_venue_km"] < 1.0
    assert table.loc["FINCH", "dist_nearest_venue_km"] > 5.0
    assert (
        table["dist_nearest_venue_km"]
        == table[["dist_scotiabank_km", "dist_rogers_km"]].min(axis=1)
    ).all()
