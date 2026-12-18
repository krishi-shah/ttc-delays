"""Data access and plain-English readings for the dashboard.

Reads only the precomputed bundle in ``reports/app/`` (built by ``python -m src.app.bundle``).
``TTC_APP_DATA`` overrides the folder (used by tests).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import config

LINE_NAMES = {
    "YU": "Line 1 Yonge-University",
    "BD": "Line 2 Bloor-Danforth",
    "SHP": "Line 4 Sheppard",
    "SRT": "Line 3 Scarborough RT",
}
LINE_COLORS = {"YU": "#257de0", "BD": "#f47230", "SHP": "#00b894", "SRT": "#f2a600"}
ACTUAL_COLOR = "#666666"
FORECAST_COLOR = "#257de0"


def app_dir() -> Path:
    env = os.environ.get("TTC_APP_DATA")
    return Path(env) if env else config.APP_DATA


@st.cache_data(show_spinner=False)
def _read(path: str) -> pd.DataFrame | dict:
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return json.loads(p.read_text(encoding="utf-8"))


def load(name: str):
    """A bundle file by name: DataFrame for parquet/csv, dict for json."""
    return _read(str(app_dir() / name))


def image(name: str) -> str:
    return str(app_dir() / name)


def _ci_includes_zero(row: pd.Series) -> bool:
    return row["ci_low"] <= 0 <= row["ci_high"]


def _p_text(p: float, n_draws: int = 200) -> str:
    return (
        f"below {1 / n_draws:.3f} (0 of {n_draws} placebo draws were as large)"
        if p == 0
        else f"{p:.3f}"
    )


def did_sentence(row: pd.Series) -> str:
    """One-sentence reading of a game-night DiD row."""
    radius = f"{row['radius_km']:g}"
    n = int(row["n_treated_stations"])
    head = (
        f"On game nights, the {n} station{'s' if n != 1 else ''} within {radius} km of the arenas "
        f"saw about {row['effect']:.3f} extra delay minutes per station-hour "
        f"(95% CI {row['ci_low']:.3f} to {row['ci_high']:.3f}; usual level "
        f"{row['baseline_mean']:.3f}); the placebo test p-value was {_p_text(row['placebo_p'])}."
    )
    if n == 1:
        return head + (
            " With one treated station the confidence interval is not reliable, so judge it by "
            "the placebo p-value: "
            + ("a clear effect." if row["placebo_p"] < 0.05 else "no clear effect was found.")
        )
    if _ci_includes_zero(row):
        tail = " The interval includes zero, so no clear effect was found"
        if row["placebo_p"] < 0.05:
            tail += ", although the placebo test hints at a small one"
        return head + tail + "."
    return head


def snow_sentence(row: pd.Series) -> str:
    """One-sentence reading of a snow-effect row."""
    head = (
        f"{LINE_NAMES.get(row['line'], row['line'])}: snowstorm days had about "
        f"{row['effect']:.0f} more delay minutes than matched calm days "
        f"(95% CI {row['ci_low']:.0f} to {row['ci_high']:.0f}, p = {row['p_value']:.2f}, "
        f"{int(row['n_storm_days'])} storms)."
    )
    if _ci_includes_zero(row):
        return head + " The interval includes zero, so no clear effect was found."
    return head
