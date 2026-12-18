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


@st.cache_data(show_spinner=False, max_entries=64)
def _read(path: str, mtime_ns: int) -> pd.DataFrame | dict:
    """``mtime_ns`` is part of the cache key, so a refreshed bundle is read again."""
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return json.loads(p.read_text(encoding="utf-8"))


def load(name: str):
    """A bundle file by name: DataFrame for parquet/csv, dict for json."""
    path = app_dir() / name
    return _read(str(path), path.stat().st_mtime_ns)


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


def findings(k: dict) -> dict[str, str]:
    """One plain-English sentence per headline result, built only from ``key_results.json``."""
    f, r, g, s, a = k["forecast"], k["risk"], k["game_nights"], k["snow"], k["anomalies"]
    lg, hm = f["lightgbm_skill_vs_naive"], f["hist_mean_skill_vs_naive"]
    compare = "does slightly better" if hm > lg else "does about as well"
    out = {
        "Forecasting": (
            f"Using only what is known a week ahead, LightGBM cuts hourly forecast error by "
            f"{lg:.0%} compared with repeating last week. A plain weekday-and-hour average "
            f"{compare} ({hm:.1%}), so most of what can be predicted is the weekly rhythm."
        ),
    }
    auc_l, auc_h = r["auc"]["lightgbm_risk"], r["auc"]["hist_rate"]
    thr = f"{r['threshold_min']:g}"
    if r["brier_skill"] > 0 and auc_l > auc_h:
        out["Major-delay risk"] = (
            f"Of the 10% of hours the risk model flags as riskiest, "
            f"{r['precision_top']['lightgbm_risk']:.0%} had {thr}+ minutes of delay: "
            f"{r['lift_top']['lightgbm_risk']:.1f}x the {r['base_rate']:.1%} average, against "
            f"{r['lift_top']['hist_rate']:.1f}x for the weekday-and-hour rate."
        )
    else:
        out["Major-delay risk"] = (
            f"A model of which hours will have {thr}+ minutes of delay does not beat the "
            f"historical rate for each weekday and hour (AUC {auc_l:.3f} vs {auc_h:.3f}, "
            f"probability accuracy {r['brier_skill']:+.1%}). Major delays look like one-off "
            f"incidents that the calendar, weather and recent delays cannot foresee."
        )
    clear = not (g["ci_low"] <= 0 <= g["ci_high"])
    c = g["closest"]
    out["Game nights"] = (
        f"{'A clear' if clear else 'No clear'} effect within {g['radius_km']:g} km of the arenas "
        f"({g['treated_stations']} stations, placebo p = {g['placebo_p']:.3f}). Union station "
        f"alone runs {c['pct_of_baseline']:.0%} above its usual level, larger than all "
        f"{g['placebo_draws']} placebo draws, but that is a fraction of a minute per hour."
        if c["placebo_p"] == 0
        else f"{'A clear' if clear else 'No clear'} effect within {g['radius_km']:g} km of the "
        f"arenas (placebo p = {g['placebo_p']:.3f})."
    )
    n_sig = s["n_significant"]
    out["Snowstorms"] = (
        f"Storm days add from {s['smallest']['effect']:.0f} to {s['largest']['effect']:.0f} "
        f"delay minutes a day depending on the line, but "
        f"{'none' if n_sig == 0 else n_sig} of these estimates "
        f"{'is' if n_sig in (0, 1) else 'are'} statistically clear: a few storms shut lines "
        f"down, most do little."
    )
    unchecked = a["top_n"] - a["checked"]
    out["Unusual weeks"] = (
        f"{a['matched']} of the {a['top_n']} biggest station spikes match documented events "
        f"such as major snowstorms"
        + (f" ({unchecked} not yet checked)" if unchecked else "")
        + f"; {a['level_shifts']} lasting level shifts were also found."
    )
    return out


def verdicts(k: dict) -> dict[str, tuple[str, str]]:
    """A short badge (text, colour) per finding in ``findings``, decided by the same numbers."""
    f, r, g, s, a = k["forecast"], k["risk"], k["game_nights"], k["snow"], k["anomalies"]
    beats_mean = (
        f["lightgbm_skill_vs_naive"] > f["hist_mean_skill_vs_naive"]
        and f["folds_lightgbm_beats_hist_mean"] * 2 > f["n_folds"]
    )
    risk_wins = r["brier_skill"] > 0 and r["auc"]["lightgbm_risk"] > r["auc"]["hist_rate"]
    n_sig = s["n_significant"]
    return {
        "Forecasting": ("Beats both baselines", "green")
        if beats_mean
        else ("No better than a simple average", "gray"),
        "Major-delay risk": ("Beats the usual rate", "green")
        if risk_wins
        else ("No better than the usual rate", "gray"),
        "Game nights": ("No clear effect", "gray")
        if g["ci_low"] <= 0 <= g["ci_high"]
        else ("Clear effect", "green"),
        "Snowstorms": ("Not statistically clear", "gray")
        if n_sig == 0
        else (f"{n_sig} line{'s' if n_sig != 1 else ''} clear", "green"),
        "Unusual weeks": (f"{a['matched']} of {a['top_n']} matched", "blue"),
    }


def station_title(name: str) -> str:
    """Display form of an upper-case station name: 'MCCOWAN' -> 'McCowan'."""
    words = []
    for w in str(name).title().split():
        if w.startswith("Mc") and len(w) > 2:
            w = "Mc" + w[2:].capitalize()
        words.append(w)
    return " ".join(words)
