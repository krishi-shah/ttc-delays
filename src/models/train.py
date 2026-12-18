"""Backtest every forecaster, write the forecasting reports and next week's forecast.

Run: ``python -m src.models.train`` (``make train``) on ``data/processed/panel_line_hour.parquet``.
``--quick`` runs 3 weekly folds, e.g. in CI on ``--panel data/sample/panel_sample.parquet``.

Outputs (under ``reports/``): metrics/forecast_results.csv, metrics/interval_coverage.csv,
metrics/backtest_predictions.parquet, metrics/forecast_next_week.parquet,
metrics/shap_importance.csv, figures/shap_summary.png, figures/forecast_week_<line>.png.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.features.build import FEATURES, add_calendar, add_events, add_lags
from src.models.baselines import HistoricalMean, SeasonalNaive
from src.models.evaluate import backtest, in_covid_window, make_origins, summarize
from src.models.gbm import LGBMForecaster, interval_coverage
from src.models.prophet_model import ProphetForecaster

log = logging.getLogger(__name__)

TZ = config.TZ
NOMINAL = 0.8
SHAP_SAMPLE = 20_000
CLIMATE_COLS = ["temp_c", "precip_mm", "snow_on_ground_cm"]
CLIMATE_WEEKS = 4


def _metrics_dir() -> Path:
    d = config.REPORTS / "metrics"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _figures_dir() -> Path:
    d = config.REPORTS / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models() -> list:
    return [SeasonalNaive(), HistoricalMean(), ProphetForecaster(), LGBMForecaster()]


def run_backtests(panel: pd.DataFrame, origins: list[pd.Timestamp] | None = None) -> pd.DataFrame:
    origins = origins or make_origins(panel["timestamp"].max())
    log.info("backtesting %d folds: %s .. %s", len(origins), origins[0].date(), origins[-1].date())
    return backtest(models(), panel, origins)


def write_reports(preds: pd.DataFrame) -> None:
    m = _metrics_dir()
    summarize(preds).to_csv(m / "forecast_results.csv", index=False)
    g = preds[preds["yhat_lo"].notna()] if "yhat_lo" in preds else preds.iloc[0:0]
    rows = [
        {"line": line, "coverage": interval_coverage(x["y"], x["yhat_lo"], x["yhat_hi"])}
        for line, x in [*g.groupby("line", sort=False), ("ALL", g)]
    ]
    pd.DataFrame(rows).assign(nominal=NOMINAL).to_csv(m / "interval_coverage.csv", index=False)
    preds.to_parquet(m / "backtest_predictions.parquet", index=False)


def shap_summary(model: LGBMForecaster, X_sample: pd.DataFrame) -> Path:
    """Beeswarm of LightGBM's own TreeSHAP contributions (log scale of the Tweedie mean), plus
    mean |SHAP| per feature in metrics/shap_importance.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    X = model._X(X_sample)
    contrib = model.booster_.predict(X, pred_contrib=True)[:, :-1]
    imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib).mean(axis=0)})
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(
        _metrics_dir() / "shap_importance.csv", index=False
    )
    X_plot = X.assign(line=X["line"].cat.codes)
    shap.summary_plot(contrib, X_plot, show=False, max_display=len(FEATURES))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP value (effect on log of expected delay minutes)")
    fig.suptitle("LightGBM feature effects", x=0.01, ha="left", fontweight="bold")
    path = _figures_dir() / "shap_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sample_weeks(preds: pd.DataFrame) -> list[Path]:
    """Actual vs LightGBM (with q10-q90 band) and historical mean for the most recent fold."""
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    last = preds["origin"].max()
    week = preds[preds["origin"] == last]
    paths = []
    for line in week["line"].unique():
        w = week[week["line"] == line]
        gbm = w[w["model"] == "lightgbm"].sort_values("timestamp")
        hm = w[w["model"] == "hist_mean"].sort_values("timestamp")
        x = gbm["timestamp"].dt.tz_localize(None)
        fig, ax = plt.subplots(figsize=(11, 4))
        if "yhat_lo" in gbm:
            ax.fill_between(
                x,
                gbm["yhat_lo"],
                gbm["yhat_hi"],
                color=plotting.SLOTS[0],
                alpha=0.15,
                linewidth=0,
                label="LightGBM 10-90% interval",
            )
        ax.plot(x, gbm["y"], color=plotting.INK, linewidth=1.2, label="Actual")
        ax.plot(x, gbm["yhat"], color=plotting.SLOTS[0], linewidth=2, label="LightGBM")
        ax.plot(
            x, hm["yhat"].to_numpy(), color=plotting.SLOTS[1], linewidth=2, label="Historical mean"
        )
        ax.set_ylabel("Delay minutes per hour")
        ax.set_title(f"{line}: forecast vs actual, week of {last.date()}")
        ax.legend(loc="upper left", ncols=4, fontsize=8)
        ax.set_ylim(bottom=0)
        path = _figures_dir() / f"forecast_week_{line}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def future_frame(panel: pd.DataFrame, events: pd.DataFrame | None) -> pd.DataFrame:
    """Feature rows for the 168 hours after the last observed hour.

    Lags come from observed targets (all >= 168 h back). Weather is climatology: the mean of
    the last 4 weeks at the same hour of the week (no weather-forecast API is used); snowstorm
    days cannot be known, so they are 0.
    """
    last = panel["timestamp"].max()
    lines = [str(x) for x in panel["line"].unique()]
    ts = pd.date_range(last + pd.Timedelta(hours=1), periods=config.HORIZON_H, freq="h", tz=TZ)
    hist = panel[panel["timestamp"] > last - pd.Timedelta(hours=config.HORIZON_H + 672)]
    hist = hist[["line", "timestamp", "delay_minutes"]].assign(line=lambda d: d["line"].astype(str))
    fut = pd.DataFrame(
        {"line": np.repeat(lines, len(ts)), "timestamp": np.tile(ts, len(lines))}
    ).assign(delay_minutes=np.nan)
    both = add_lags(pd.concat([hist, fut], ignore_index=True))
    fut = both[both["timestamp"] > last].drop(columns="delay_minutes")
    fut = add_calendar(fut)

    recent = panel[panel["timestamp"] > last - pd.Timedelta(weeks=CLIMATE_WEEKS)]
    recent = recent.drop_duplicates("timestamp")
    key = recent["timestamp"].dt.day_of_week * 24 + recent["timestamp"].dt.hour
    clim = recent[CLIMATE_COLS].groupby(key.to_numpy()).mean()
    fkey = fut["timestamp"].dt.day_of_week * 24 + fut["timestamp"].dt.hour
    for c in CLIMATE_COLS:
        fut[c] = fkey.map(clim[c]).to_numpy()
    fut["snowstorm_day"] = np.int8(0)
    fut["extreme_cold"] = (fut["temp_c"] < config.EXTREME_COLD_C).astype("int8")

    if events is not None and len(events):
        fut = add_events(fut, events)
    else:
        fut = fut.assign(
            game_in_progress=np.int8(0), hours_to_event_start=np.nan, hours_since_event_end=np.nan
        )
    return fut.sort_values(["line", "timestamp"]).reset_index(drop=True)


def fit_final(panel: pd.DataFrame) -> LGBMForecaster:
    return LGBMForecaster().fit(panel[~in_covid_window(panel["timestamp"])])


def final_forecast(
    panel: pd.DataFrame, events: pd.DataFrame | None = None, model: LGBMForecaster | None = None
) -> pd.DataFrame:
    model = model or fit_final(panel)
    fut = future_frame(panel, events)
    lo, hi = model.predict_interval(fut)
    out = pd.DataFrame(
        {
            "line": fut["line"].astype(str),
            "timestamp": fut["timestamp"],
            "yhat": model.predict(fut),
            "yhat_lo": lo,
            "yhat_hi": hi,
        }
    )
    out.to_parquet(_metrics_dir() / "forecast_next_week.parquet", index=False)
    return out


def _load_events() -> pd.DataFrame | None:
    path = config.DATA_PROCESSED / "events.parquet"
    return pd.read_parquet(path) if path.exists() else None


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="3 weekly folds (CI)")
    ap.add_argument("--panel", default=str(config.DATA_PROCESSED / "panel_line_hour.parquet"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    panel = pd.read_parquet(args.panel)
    last = panel["timestamp"].max()
    origins = make_origins(last, n_folds=3, step_days=7) if args.quick else make_origins(last)
    preds = run_backtests(panel, origins)
    write_reports(preds)

    final = fit_final(panel)
    train_rows = panel[~in_covid_window(panel["timestamp"])]
    sample = train_rows.sample(min(SHAP_SAMPLE, len(train_rows)), random_state=config.SEED)
    shap_summary(final, sample)
    plot_sample_weeks(preds)
    final_forecast(panel, _load_events(), model=final)

    res = summarize(preds)
    log.info("results (ALL):\n%s", res[res["line"] == "ALL"].round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
