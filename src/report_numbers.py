"""Collect the headline numbers the README quotes into ``reports/key_results.json``.

Run: ``python -m src.report_numbers`` (after ``make all``).

Reads only files in ``reports/``; ``tests/test_readme.py`` checks that every number in the
README's Key results section appears here.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger(__name__)


def _forecast(metrics: Path) -> dict:
    res = pd.read_csv(metrics / "forecast_results.csv")
    overall = res[res["line"] == "ALL"].set_index("model")
    pred = pd.read_parquet(metrics / "backtest_predictions.parquet")
    fold_mae = (
        pred.assign(err=(pred["y"] - pred["yhat"]).abs())
        .groupby(["origin", "model"])["err"]
        .mean()
        .unstack()
    )
    cov = pd.read_csv(metrics / "interval_coverage.csv").set_index("line")
    return {
        "lightgbm_skill_vs_naive": float(overall.loc["lightgbm", "mae_skill_vs_naive"]),
        "hist_mean_skill_vs_naive": float(overall.loc["hist_mean", "mae_skill_vs_naive"]),
        "mae": {
            m: float(overall.loc[m, "mae"]) for m in ("seasonal_naive", "hist_mean", "lightgbm")
        },
        "n_folds": int(overall["n_folds"].max()),
        "folds_lightgbm_beats_naive": int(
            (fold_mae["lightgbm"] < fold_mae["seasonal_naive"]).sum()
        ),
        "folds_lightgbm_beats_hist_mean": int((fold_mae["lightgbm"] < fold_mae["hist_mean"]).sum()),
        "interval_coverage": float(cov.loc["ALL", "coverage"]),
        "interval_nominal": float(cov.loc["ALL", "nominal"]),
    }


def _did_row(r: pd.Series) -> dict:
    return {
        "effect": float(r["effect"]),
        "ci_low": float(r["ci_low"]),
        "ci_high": float(r["ci_high"]),
        "placebo_p": float(r["placebo_p"]),
        "radius_km": float(r["radius_km"]),
        "treated_stations": int(r["n_treated_stations"]),
        "baseline": float(r["baseline_mean"]),
        "pct_of_baseline": float(r["effect"] / r["baseline_mean"]),
    }


def _games(metrics: Path) -> dict:
    did = pd.read_csv(metrics / "did_results.csv")
    out = _did_row(did[did["label"] == "main"].iloc[0])
    out["closest"] = _did_row(did.loc[did["radius_km"].idxmin()])
    draws = pd.read_csv(metrics / "placebo_draws.csv")
    out["placebo_draws"] = int(draws.groupby("label").size().max())
    return out


def _snow(metrics: Path) -> dict:
    s = pd.read_csv(metrics / "snow_effects.csv")
    by_line = {
        r["line"]: {
            "effect": float(r["effect"]),
            "ci_low": float(r["ci_low"]),
            "ci_high": float(r["ci_high"]),
            "p_value": float(r["p_value"]),
            "storm_days": int(r["n_storm_days"]),
        }
        for _, r in s.iterrows()
    }
    big, small = s.loc[s["effect"].idxmax()], s.loc[s["effect"].idxmin()]
    return {
        "by_line": by_line,
        "largest": {"line": big["line"], **by_line[big["line"]]},
        "smallest": {"line": small["line"], **by_line[small["line"]]},
        "n_significant": int(((s["ci_low"] > 0) | (s["ci_high"] < 0)).sum()),
    }


def _risk(metrics: Path) -> dict:
    r = pd.read_csv(metrics / "risk_results.csv")
    r = r[r["line"] == "ALL"].set_index("model")

    def per_model(col: str) -> dict:
        return {m: float(v) for m, v in r[col].items()}

    return {
        "threshold_min": config.MAJOR_DELAY_MIN,
        "base_rate": float(r["base_rate"].iloc[0]),
        "brier_skill": float(r.loc["lightgbm_risk", "brier_skill"]),
        "auc": per_model("auc"),
        "avg_precision": per_model("avg_precision"),
        "precision_top": per_model("precision_top"),
        "lift_top": per_model("lift_top"),
        "n_folds": int(r["n_folds"].max()),
    }


ANOMALY_TOP_N = 5


def _anomalies(reports: Path) -> dict:
    """How many of the current top spikes were checked against the public record
    (``reports/anomaly_context.csv``) and matched. A new spike entering the top after a data
    refresh counts as unchecked until someone adds it to the context file."""
    top = pd.read_csv(reports / "metrics" / "anomalies.csv").head(ANOMALY_TOP_N)
    ctx = pd.read_csv(reports / "anomaly_context.csv")
    keys = ["station", "week_start"]
    joined = top[keys].astype(str).merge(ctx.astype({k: str for k in keys}), on=keys, how="left")
    shifts = pd.read_csv(reports / "metrics" / "level_shifts.csv")
    return {
        "top_n": int(len(top)),
        "checked": int(joined["status"].notna().sum()),
        "matched": int((joined["status"] == "Matched").sum()),
        "level_shifts": int(len(shifts)),
    }


def key_results(reports: Path = config.REPORTS, headline: dict | None = None) -> dict:
    """Headline numbers from ``reports/``. ``headline`` (the bundle's data summary) defaults to
    ``reports/app/headline.json``."""
    reports = Path(reports)
    metrics = reports / "metrics"
    h = headline or json.loads((reports / "app" / "headline.json").read_text(encoding="utf-8"))
    forecast = _forecast(metrics)
    obs = pd.read_csv(metrics / "forecast_results_observed_weather.csv")
    obs = obs[(obs["line"] == "ALL") & (obs["model"] == "lightgbm")]
    forecast["lightgbm_skill_observed_weather"] = float(obs["mae_skill_vs_naive"].iloc[0])
    return {
        "data": {
            "incidents": int(h["total_incidents"]),
            "delay_minutes": int(h["total_minutes"]),
            "years_covered": int(h["years_covered"]),
            "first_year": int(h["first_date"][:4]),
            "last_date": h["last_date"],
        },
        "forecast": forecast,
        "risk": _risk(metrics),
        "game_nights": _games(metrics),
        "snow": _snow(metrics),
        "anomalies": _anomalies(reports),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    k = key_results()
    path = config.REPORTS / "key_results.json"
    path.write_text(json.dumps(k, indent=2), encoding="utf-8")
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
