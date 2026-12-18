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
_YU_TOKENS = {"YU", "YUS"}
_BD_TOKENS = {"BD"}


def normalize_line(raw: str | None) -> str:
    """Map a raw TTC line code to YU, BD, SHP, SRT, MULTI or OTHER.

    MULTI marks entries naming both YU and BD (e.g. ``YU/BD``); anything
    unrecognised, empty or missing becomes OTHER.
    """
    if raw is None or not isinstance(raw, str):
        return "OTHER"
    key = re.sub(r"\s+", " ", raw.strip().upper())
    if key in LINE_MAP:
        return LINE_MAP[key]
    tokens = set(re.split(r"[^A-Z0-9]+", key))
    if tokens & _YU_TOKENS and tokens & _BD_TOKENS:
        return "MULTI"
    return "OTHER"


# Raw header (lowercased, whitespace-collapsed) -> canonical column, per mode.
# Filled from the real files in Task 3.
COLUMN_MAP: dict[str, dict[str, str]] = {"subway": {}, "streetcar": {}, "bus": {}}

# --- Weather ------------------------------------------------------------------
SNOWSTORM_CM = 10.0
EXTREME_COLD_C = -20.0
WEATHER_PRIMARY_STATION = 31688  # Toronto City
WEATHER_FALLBACK_STATIONS: list[int] = []  # Billy Bishop, Pearson; IDs verified in Task 6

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
COVID_EXCLUDE = ("2020-03-15", "2021-12-31")  # provisional; confirmed in Phase 2
FORECAST_LINES = ("YU", "BD", "SHP")  # provisional; confirmed in Phase 2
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
