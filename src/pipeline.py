"""Run the data pipeline end to end (``make data``).

Run: ``python -m src.pipeline [--steps ttc clean_delays ...]``
Steps always run in the canonical order ``ORDER``; a subset keeps that order.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger("src.pipeline")

ORDER = ["ttc", "clean_delays", "gtfs", "stations", "weather", "events", "features"]


def _ttc() -> None:
    from src.ingest import ttc

    ttc.main([])


def _clean_delays() -> None:
    from src.clean import delays

    delays.main([])


def _gtfs() -> None:
    from src.ingest import gtfs

    gtfs.fetch_gtfs()


def _stations() -> None:
    from src.clean import stations

    stations.main()


def _weather() -> None:
    from src.ingest import weather

    weather.main()


def _events() -> None:
    from src.ingest import events

    events.main()


def _features() -> None:
    from src.features import build

    build.main([])


STEPS: dict[str, Callable[[], None]] = {
    "ttc": _ttc,
    "clean_delays": _clean_delays,
    "gtfs": _gtfs,
    "stations": _stations,
    "weather": _weather,
    "events": _events,
    "features": _features,
}

# Files each step produces, for the row counts in the log.
OUTPUTS: dict[str, list[str]] = {
    "clean_delays": ["delays.parquet"],
    "stations": ["stations.parquet", "delays.parquet"],
    "weather": ["weather_hourly.parquet", "weather_daily.parquet"],
    "events": ["events.parquet"],
    "features": ["panel_line_hour.parquet"],
}


def _row_counts(step: str) -> str:
    parts = []
    for name in OUTPUTS.get(step, []):
        path: Path = config.DATA_PROCESSED / name
        if path.exists():
            parts.append(f"{name}={len(pd.read_parquet(path, columns=[])):,}")
    return " ".join(parts)


def run(steps: list[str] | None = None) -> None:
    """Run the requested steps (default: all) in ``ORDER``, logging duration and row counts."""
    requested = list(steps) if steps else list(ORDER)
    unknown = [s for s in requested if s not in ORDER]
    if unknown:
        raise ValueError(f"unknown pipeline steps {unknown}; choose from {ORDER}")
    for step in [s for s in ORDER if s in requested]:
        start = time.perf_counter()
        log.info("step %s: start", step)
        STEPS[step]()
        log.info("step %s: done in %.1fs %s", step, time.perf_counter() - start, _row_counts(step))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", default=None, help=f"subset of {ORDER}")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.steps)


if __name__ == "__main__":
    main()
