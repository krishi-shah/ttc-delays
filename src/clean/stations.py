"""Match messy station names in the delay logs to GTFS subway stations.

Run: ``python -m src.clean.stations``
Writes ``data/processed/stations.parquet``, adds a ``station`` column to
``data/processed/delays.parquet``, and writes ``reports/unmatched_stations.csv``,
``reports/station_map.csv`` and ``reports/metrics/station_coverage.json``.
"""

from __future__ import annotations

import json
import logging
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

import config
from src.ingest.gtfs import fetch_gtfs, load_stops

log = logging.getLogger(__name__)

# Normalised alias -> canonical station name (canonical names are normalised GTFS names).
ALIASES: dict[str, str] = {
    # Bloor-Yonge: GTFS names the YU platforms "Bloor" and the BD platforms "Yonge".
    "BLOOR": "BLOOR YONGE",
    "YONGE": "BLOOR YONGE",
    "YONGE BLOOR": "BLOOR YONGE",
    "BLOOR YONGE": "BLOOR YONGE",
    "SHEPPARD": "SHEPPARD YONGE",
    "YONGE SHEP": "SHEPPARD YONGE",
    "YONGE SHEPPARD": "SHEPPARD YONGE",
    "SHEPPARD YONGE": "SHEPPARD YONGE",
    "VMC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN MC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN": "VAUGHAN METROPOLITAN CENTRE",
    "NORTH YORK CTR": "NORTH YORK CENTRE",
    # Renamed stations: old names in the logs -> current GTFS names.
    "DUNDAS": "TMU",
    "EGLINTON WEST": "CEDARVALE",
    "DOWNSVIEW": "SHEPPARD WEST",
    "SCARB CENTRE": "SCARBOROUGH CENTRE",
    "SCARB CTR": "SCARBOROUGH CENTRE",
    "SCARBOROUGH CTR": "SCARBOROUGH CENTRE",
    "SCARBOROUGH CENTER": "SCARBOROUGH CENTRE",
}

# Line 3 Scarborough RT closed in July 2023, so its stations are absent from current GTFS.
# Approximate platform coordinates (Kennedy is shared with Line 2 and comes from GTFS).
SRT_STATIONS: dict[str, tuple[float, float]] = {
    "LAWRENCE EAST": (43.7504, -79.2702),
    "ELLESMERE": (43.7670, -79.2764),
    "MIDLAND": (43.7704, -79.2719),
    "SCARBOROUGH CENTRE": (43.7744, -79.2578),
    "MCCOWAN": (43.7750, -79.2516),
}

_DROP_TRAILING = {
    "STATION",
    "STATIONS",
    "STN",
    "STNS",
    "PLATFORM",
    "PLATFORMS",
    "NB",
    "SB",
    "EB",
    "WB",
    "NORTHBOUND",
    "SOUTHBOUND",
    "EASTBOUND",
    "WESTBOUND",
    "BD",
    "YU",
    "YUS",
    "SRT",
    "SHP",
}


_TRUNCATABLE = ("STATION", "PLATFORM", "APPROACH", "TOWARDS")


def _droppable(token: str) -> bool:
    # The logs cut names at ~22 characters, leaving e.g. "STATIO", "PLATFO", "APPROA".
    return token in _DROP_TRAILING or (
        len(token) >= 3 and any(word.startswith(token) for word in _TRUNCATABLE)
    )


def normalize_name(raw: object) -> str:
    """Normalise a station name: uppercase, no punctuation, no station/platform/line suffixes.

    Text after ``(`` or a spaced `` - `` is dropped (truncated notes such as
    ``(APPR`` or ``- PLATFORM``); for a segment ``A TO B`` only ``A`` is kept.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or raw is pd.NA:
        return ""
    s = str(raw).upper().replace("&", " AND ")
    s = s.split("(")[0]
    s = re.split(r"\s*-(?:\s+|$)", s)[0]
    s = re.split(r"\bTO\b", s)[0]
    s = s.replace(".", "").replace("'", "")
    tokens = re.sub(r"[^A-Z0-9]+", " ", s).split()
    while len(tokens) > 1 and _droppable(tokens[-1]):
        tokens.pop()
    return " ".join(tokens)


def _canonical(name: str) -> str:
    return ALIASES.get(name, name)


def subway_station_table(stops: pd.DataFrame) -> pd.DataFrame:
    """One row per subway station: ``[station, lat, lon, source]``.

    Subway platforms (``is_subway``) are grouped by canonical name and their
    coordinates averaged; closed SRT stations are appended from ``SRT_STATIONS``.
    """
    sub = stops[stops["is_subway"]].copy()
    sub["station"] = sub["stop_name"].map(normalize_name).map(_canonical)
    table = (
        sub.groupby("station", as_index=False)
        .agg(lat=("stop_lat", "mean"), lon=("stop_lon", "mean"))
        .assign(source="gtfs")
    )
    manual = pd.DataFrame(
        [
            {"station": name, "lat": lat, "lon": lon, "source": "manual"}
            for name, (lat, lon) in SRT_STATIONS.items()
            if name not in set(table["station"])
        ]
    )
    return (
        pd.concat([table, manual], ignore_index=True).sort_values("station").reset_index(drop=True)
    )


def match_station(
    raw: object, canon: list[str], threshold: int = config.FUZZY_THRESHOLD
) -> tuple[str | None, float, str]:
    """Match one raw name to a canonical station: exact, then alias, then fuzzy (``fuzz.ratio``).

    Returns ``(station or None, score 0-100, method)`` with method in
    ``exact | alias | fuzzy | none``. For ``none`` the score is the best fuzzy score seen.
    """
    name = normalize_name(raw)
    if not name or not canon:
        return None, 0.0, "none"
    if name in canon:
        return name, 100.0, "exact"
    alias = ALIASES.get(name)
    if alias is not None and alias in canon:
        return alias, 100.0, "alias"
    best = process.extractOne(name, canon, scorer=fuzz.ratio)
    if best is not None and best[1] >= threshold:
        return best[0], float(best[1]), "fuzzy"
    return None, float(best[1]) if best else 0.0, "none"


def build_station_map(delays: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Map each distinct subway ``station_raw`` to a station, with its row and minute totals."""
    sub = delays[delays["mode"] == "subway"]
    grouped = (
        sub.groupby("station_raw", dropna=True)
        .agg(n_rows=("min_delay", "size"), delay_minutes=("min_delay", "sum"))
        .reset_index()
    )
    grouped["delay_minutes"] = grouped["delay_minutes"].astype("int64")
    canon = stations["station"].tolist()
    matches = [match_station(r, canon) for r in grouped["station_raw"]]
    grouped["station"] = pd.array([m[0] for m in matches], dtype="string")
    grouped["score"] = [m[1] for m in matches]
    grouped["method"] = [m[2] for m in matches]
    cols = ["station_raw", "station", "score", "method", "n_rows", "delay_minutes"]
    return grouped.sort_values(["delay_minutes", "station_raw"], ascending=[False, True])[
        cols
    ].reset_index(drop=True)


def coverage(station_map: pd.DataFrame) -> float:
    """Share of delay minutes whose raw station name matched a station."""
    total = station_map["delay_minutes"].sum()
    if total == 0:
        return float("nan")
    return float(station_map.loc[station_map["station"].notna(), "delay_minutes"].sum() / total)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; works on scalars and arrays/Series."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    d = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    return float(d) if d.ndim == 0 else d


def add_venue_distances(stations: pd.DataFrame) -> pd.DataFrame:
    """Add distances (km) to Scotiabank Arena, Rogers Centre and the nearer of the two."""
    out = stations.copy()
    out["dist_scotiabank_km"] = haversine_km(
        out["lat"], out["lon"], *config.VENUES["Scotiabank Arena"]
    )
    out["dist_rogers_km"] = haversine_km(out["lat"], out["lon"], *config.VENUES["Rogers Centre"])
    out["dist_nearest_venue_km"] = out[["dist_scotiabank_km", "dist_rogers_km"]].min(axis=1)
    return out


def main() -> None:
    """Build the station table, match delay station names and report coverage."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    delays_path = config.DATA_PROCESSED / "delays.parquet"
    delays = pd.read_parquet(delays_path)
    stations = add_venue_distances(subway_station_table(load_stops(fetch_gtfs())))
    stations.to_parquet(config.DATA_PROCESSED / "stations.parquet", index=False)

    smap = build_station_map(delays, stations)
    lookup = dict(zip(smap["station_raw"], smap["station"], strict=True))
    is_subway = delays["mode"] == "subway"
    station = pd.Series(pd.NA, index=delays.index, dtype="string")
    station[is_subway] = delays.loc[is_subway, "station_raw"].map(lookup)
    station[~is_subway] = (
        delays.loc[~is_subway, "station_raw"].map(normalize_name).replace("", pd.NA)
    )
    delays = delays.drop(columns=["station"], errors="ignore")
    delays.insert(delays.columns.get_loc("line") + 1, "station", station)
    delays.to_parquet(delays_path, index=False)

    config.METRICS.mkdir(parents=True, exist_ok=True)
    smap.to_csv(config.REPORTS / "station_map.csv", index=False)
    unmatched = smap[smap["station"].isna()][["station_raw", "n_rows", "delay_minutes"]]
    unmatched.to_csv(config.REPORTS / "unmatched_stations.csv", index=False)
    cov = coverage(smap)
    summary = {
        "coverage": round(cov, 4),
        "target": config.STATION_COVERAGE_TARGET,
        "n_raw_names": len(smap),
        "n_unmatched_names": len(unmatched),
        "n_stations": len(stations),
        "methods_by_minutes": smap.groupby("method")["delay_minutes"].sum().astype(int).to_dict(),
    }
    (config.METRICS / "station_coverage.json").write_text(json.dumps(summary, indent=2))
    log.info("station coverage %.4f (target %.2f)", cov, config.STATION_COVERAGE_TARGET)


if __name__ == "__main__":
    main()
