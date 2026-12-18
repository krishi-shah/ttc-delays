"""Write the small committed sample bundle in ``data/sample/`` from the full processed data.

Run after ``make data``: ``uv run python scripts/make_samples.py``

* ``subway_delays_sample.csv``: 2,000 raw subway rows (as ``read_delay_file`` returns them),
  stratified across years, seed 42. Used by cleaning tests.
* ``*_sample.parquet``: processed delays, weather (hourly and daily), events and stations for the
  same 8 weeks of 2025 (2025-01-06 to 2025-03-02, which includes four snowstorm days).
* ``panel_sample.parquet``: the feature panel for those 8 weeks (lags computed on full history);
  ``python -m src.models.train --quick --panel data/sample/panel_sample.parquet`` runs on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.ingest.ttc import read_delay_file  # noqa: E402

N_RAW = 2000
WINDOW_START = pd.Timestamp("2025-01-06", tz=config.TZ)
WINDOW_END = pd.Timestamp("2025-03-03", tz=config.TZ)  # exclusive


def raw_sample(n: int = N_RAW, seed: int = config.SEED) -> pd.DataFrame:
    """``n`` raw subway rows with roughly equal counts per year."""
    folder = config.DATA_RAW / "ttc" / "subway"
    files = [
        p
        for p in sorted(folder.glob("*.*"))
        if p.suffix in {".xlsx", ".csv"} and "code" not in p.name and "readme" not in p.name
    ]
    raw = pd.concat([read_delay_file(p) for p in files], ignore_index=True)
    year = pd.to_datetime(raw["date"].astype(str), format="mixed", errors="coerce").dt.year
    raw = raw[year.notna()].assign(_year=year)
    rng = np.random.default_rng(seed)
    per_year = n // raw["_year"].nunique()
    parts = [
        g.sample(min(per_year, len(g)), random_state=int(rng.integers(1 << 31)))
        for _, g in raw.groupby("_year")
    ]
    picked = pd.concat(parts)
    rest = raw.drop(picked.index)
    picked = pd.concat([picked, rest.sample(n - len(picked), random_state=seed)])
    return picked.drop(columns="_year").sort_index().astype("string")


def main() -> None:
    """Write every sample file and print their sizes."""
    out = config.DATA_SAMPLE
    out.mkdir(parents=True, exist_ok=True)
    proc = config.DATA_PROCESSED

    raw_sample().to_csv(out / "subway_delays_sample.csv", index=False)

    delays = pd.read_parquet(proc / "delays.parquet")
    delays = delays[
        (delays["mode"] == "subway")
        & (delays["timestamp"] >= WINDOW_START)
        & (delays["timestamp"] < WINDOW_END)
    ]
    delays.to_parquet(out / "delays_sample.parquet", index=False)

    hourly = pd.read_parquet(proc / "weather_hourly.parquet")
    hourly = hourly[(hourly["timestamp"] >= WINDOW_START) & (hourly["timestamp"] < WINDOW_END)]
    hourly.to_parquet(out / "weather_hourly_sample.parquet", index=False)

    daily = pd.read_parquet(proc / "weather_daily.parquet")
    start, end = WINDOW_START.tz_localize(None), WINDOW_END.tz_localize(None)
    daily = daily[(daily["date"] >= start) & (daily["date"] < end)]
    daily.to_parquet(out / "weather_daily_sample.parquet", index=False)

    events = pd.read_parquet(proc / "events.parquet")
    events = events[(events["event_start"] >= WINDOW_START) & (events["event_start"] < WINDOW_END)]
    events.to_parquet(out / "events_sample.parquet", index=False)

    panel = pd.read_parquet(proc / "panel_line_hour.parquet")
    panel = panel[(panel["timestamp"] >= WINDOW_START) & (panel["timestamp"] < WINDOW_END)]
    panel.to_parquet(out / "panel_sample.parquet", index=False)

    pd.read_parquet(proc / "stations.parquet").to_parquet(
        out / "stations_sample.parquet", index=False
    )

    for p in sorted(out.iterdir()):
        print(f"{p.name:35} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
