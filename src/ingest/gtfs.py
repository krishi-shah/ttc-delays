"""Download the TTC GTFS feed and load its stops with a subway flag."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

import config
from src.ingest.ckan import fetch_resource, list_resources

SUBWAY_ROUTE_TYPE = "1"  # GTFS route_type for subway/metro


def fetch_gtfs() -> Path:
    """Download (or reuse) the GTFS zip from the ``ttc-routes-and-schedules`` package."""
    resources = [r for r in list_resources(config.GTFS_PACKAGE) if r.format.upper() == "ZIP"]
    if not resources:
        raise RuntimeError(f"no ZIP resource in {config.GTFS_PACKAGE}")
    return fetch_resource(resources[0], "gtfs")


def load_stops(path: Path) -> pd.DataFrame:
    """Return ``[stop_id, stop_name, stop_lat, stop_lon, is_subway]``.

    From a GTFS zip, ``is_subway`` is True for stops visited by any trip on a
    route with ``route_type == 1``. A CSV/TXT (e.g. the committed sample) must
    already carry ``is_subway``.
    """
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            routes = pd.read_csv(
                z.open("routes.txt"), dtype=str, usecols=["route_id", "route_type"]
            )
            trips = pd.read_csv(z.open("trips.txt"), dtype=str, usecols=["route_id", "trip_id"])
            stop_times = pd.read_csv(
                z.open("stop_times.txt"),
                dtype=str,
                usecols=["trip_id", "stop_id"],
                engine="pyarrow",
            )
            stops = pd.read_csv(z.open("stops.txt"), dtype=str)
        subway_routes = routes.loc[
            routes["route_type"].str.strip() == SUBWAY_ROUTE_TYPE, "route_id"
        ]
        subway_trips = trips.loc[trips["route_id"].isin(subway_routes), "trip_id"]
        subway_stops = set(stop_times.loc[stop_times["trip_id"].isin(subway_trips), "stop_id"])
        stops["is_subway"] = stops["stop_id"].isin(subway_stops)
    else:
        stops = pd.read_csv(path, dtype=str)
        stops["is_subway"] = stops["is_subway"].str.strip().str.lower() == "true"
    stops["stop_lat"] = stops["stop_lat"].astype(float)
    stops["stop_lon"] = stops["stop_lon"].astype(float)
    return stops[["stop_id", "stop_name", "stop_lat", "stop_lon", "is_subway"]].reset_index(
        drop=True
    )
