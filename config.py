"""Project-wide configuration: paths, sources, thresholds and name maps.

Every module imports its constants from here so nothing is hardcoded elsewhere.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
DATA_SAMPLE = DATA / "sample"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"
APP_DATA = REPORTS / "app"

# --- Reproducibility and time --------------------------------------------------
SEED = 42
TZ = "America/Toronto"

# --- Data sources (verify before use; record changes in docs/DATA_SOURCES.md) --
CKAN_BASE = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action"
TTC_PACKAGES: dict[str, str] = {
    "subway": "ttc-subway-delay-data",
    "streetcar": "ttc-streetcar-delay-data",
    "bus": "ttc-bus-delay-data",
}
GTFS_PACKAGE = "ttc-routes-and-schedules"
SUBWAY_DATASTORE_ID = "6088e14f-e46e-4f5c-9daa-dea1359ad396"

START_DATE = "2019-01-01"  # modelling range starts here
EDA_START_DATE = "2014-01-01"  # older years kept for EDA only

# --- Line normalisation --------------------------------------------------------
_LINE_ALIASES: dict[str, tuple[str, ...]] = {
    "YU": ("YU", "YUS", "Y/U", "YONGE-UNIVERSITY", "YONGE UNIVERSITY", "1", "LINE 1"),
    "BD": ("BD", "B/D", "BLOOR-DANFORTH", "BLOOR DANFORTH", "2", "LINE 2"),
    "SRT": ("SRT", "RT", "SCARBOROUGH RT", "3", "LINE 3"),
    "SHP": ("SHP", "SHEP", "SHEPPARD", "4", "LINE 4"),
}
LINE_MAP: dict[str, str] = {
    alias: line for line, aliases in _LINE_ALIASES.items() for alias in aliases
}
# Patterns for free-text line values (e.g. "LINE 2 - BLOOR DANFORT", "YUS/BD/SHP").
# Bare words that are also station names (SHEPPARD, RT) match only exactly, via LINE_MAP.
_LINE_PATTERNS: dict[str, re.Pattern[str]] = {
    "YU": re.compile(r"\bYUS?\b|\bY/U\b|YONGE[- ]UNIVERSITY|\bLINE ?1\b"),
    "BD": re.compile(r"\bBD\b|\bB/D\b|BLOOR[- ]DANFORT|\bLINE ?2\b|\bLINE ?1 ?/ ?2\b"),
    "SRT": re.compile(r"\bSRT\b|SCARBOROUGH RT|\bLINE ?3\b"),
    "SHP": re.compile(r"\bSHP\b|\bSHEP\b|\bLINE ?4\b"),
}


def normalize_line(raw: str | None) -> str:
    """Map a raw TTC line code to YU, BD, SHP, SRT, MULTI or OTHER.

    Exact aliases are tried first, then patterns. A value naming two or more
    lines (e.g. ``YU/BD``, ``YUS/BD/SHP``) is MULTI; anything unrecognised,
    empty or missing (bus routes, "TRANSIT CONTROL", "999") is OTHER.
    """
    if raw is None or not isinstance(raw, str):
        return "OTHER"
    key = re.sub(r"\s+", " ", raw.strip().upper())
    if key in LINE_MAP:
        return LINE_MAP[key]
    found = [line for line, pat in _LINE_PATTERNS.items() if pat.search(key)]
    if len(found) == 1:
        return found[0]
    return "MULTI" if found else "OTHER"


# Raw header (lowercased, whitespace-collapsed) -> canonical column, per mode.
# Built from the distinct headers of every file/sheet on 2026-12-18 (docs/DATA_SOURCES.md).
_SUBWAY_COLUMNS = {
    "date": "date",
    "time": "time",
    "day": "day",
    "station": "station_raw",
    "code": "cause_code",
    "min delay": "min_delay",
    "min gap": "min_gap",
    "bound": "direction",
    "line": "line_raw",
    "vehicle": "vehicle",
}
_SURFACE_COLUMNS = {
    "report date": "date",
    "date": "date",
    "route": "line_raw",
    "line": "line_raw",
    "time": "time",
    "day": "day",
    "location": "station_raw",
    "station": "station_raw",
    "incident": "cause_desc",  # pre-2025 files hold a category description, not a code
    "code": "cause_code",
    "min delay": "min_delay",
    "delay": "min_delay",
    "min gap": "min_gap",
    "gap": "min_gap",
    "direction": "direction",
    "bound": "direction",
    "vehicle": "vehicle",
}
COLUMN_MAP: dict[str, dict[str, str]] = {
    "subway": _SUBWAY_COLUMNS,
    "streetcar": _SURFACE_COLUMNS,
    "bus": _SURFACE_COLUMNS,
}
# Raw headers dropped on purpose: CKAN row ids and a 2019 numeric incident category id.
IGNORED_COLUMNS: frozenset[str] = frozenset({"_id", "incident id"})

# --- Weather ------------------------------------------------------------------
SNOWSTORM_CM = 10.0
EXTREME_COLD_C = -20.0
# A line-hour with this many delay minutes is a "major delay" (~5% of YU/BD hours since 2022).
MAJOR_DELAY_MIN = 15
# ECCC OGC API (the bulk CSV URL now redirects to a search page; see docs/DATA_SOURCES.md).
WEATHER_API = "https://api.weather.gc.ca/collections"
# ECCC station id -> climate identifier (verified in the climate-stations collection, 2026-12-18).
WEATHER_STATIONS: dict[int, str] = {
    31688: "6158355",  # Toronto City (downtown; no snowfall, wind or visibility)
    48549: "6158359",  # Billy Bishop Toronto City Airport
    51459: "6158731",  # Toronto Pearson Intl (only station reporting daily snowfall)
}
WEATHER_PRIMARY_STATION = 31688
WEATHER_FALLBACK_STATIONS: list[int] = [48549, 51459]  # gap-fill order

# --- Events and venues ---------------------------------------------------------
VENUES: dict[str, tuple[float, float]] = {
    "Scotiabank Arena": (43.6435, -79.3791),
    "Rogers Centre": (43.6414, -79.3894),
}
EVENT_DEFAULT_HOURS = 3
EVENT_PRE_H = 2
EVENT_POST_H = 2

# --- Causal design -------------------------------------------------------------
TREAT_RADIUS_KM = 1.0
CONTROL_MIN_KM = 5.0
ROBUST_RADII_KM = (0.5, 2.0)

# --- Station matching ----------------------------------------------------------
FUZZY_THRESHOLD = 90
STATION_COVERAGE_TARGET = 0.95

# --- Forecasting ---------------------------------------------------------------
HORIZON_H = 168
N_FOLDS = 13
FOLD_STEP_DAYS = 28
PROPHET_MAX_TRAIN_WEEKS = 104
COVID_EXCLUDE = (
    "2020-03-15",
    "2021-12-31",
)  # excluded from forecast training (Phase 2: reports/metrics/eda_summary.json)
FORECAST_LINES = (
    "YU",
    "BD",
    "SHP",
)  # >=11 of last 12 months active, >=24 months history; SRT closed 2023-07
ARENA_LINES = ("YU",)

# --- Anomaly detection ---------------------------------------------------------
ANOMALY_WINDOW_WEEKS = 26
ANOMALY_K = 3.0
ANOMALY_MIN_MAD = 5.0


# --- School terms (approximate Ontario public school year) ---------------------
def _school_terms(first_year: int = 2014, last_year: int = 2027) -> list[tuple[str, str]]:
    """Return (start, end) ISO dates per school year.

    Start: first Tuesday after Labour Day (first Monday of September).
    End: last Friday of the following June.
    """
    terms = []
    for year in range(first_year, last_year):
        sep1 = dt.date(year, 9, 1)
        labour_day = sep1 + dt.timedelta(days=(0 - sep1.weekday()) % 7)
        start = labour_day + dt.timedelta(days=1)
        jun30 = dt.date(year + 1, 6, 30)
        end = jun30 - dt.timedelta(days=(jun30.weekday() - 4) % 7)
        terms.append((start.isoformat(), end.isoformat()))
    return terms


SCHOOL_TERMS: list[tuple[str, str]] = _school_terms()
