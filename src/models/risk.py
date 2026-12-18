"""Major-delay risk: the probability that a line-hour has at least ``MAJOR_DELAY_MIN`` minutes of
delay, forecast a week ahead.

Run: ``python -m src.models.risk`` (part of ``make train``).

Delay minutes are mostly zero with rare large spikes, so the average for each weekday and hour
already captures most of what can be predicted about the *amount* of delay. A rider or an
operator mostly cares whether an hour will be disrupted, so the risk model is scored on
ranking and calibration (Brier score, ROC AUC, average precision, and the hit rate in the
riskiest 10% of hours) against the historical rate for each line, weekday and hour.

Uses the same rolling-origin folds as the minutes forecast, with weather limited to what is
known in advance (climatology). Outputs (under ``reports/``): metrics/risk_results.csv,
metrics/risk_predictions.parquet, metrics/risk_next_week.parquet, figures/risk_calibration.png.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from src.models.evaluate import backtest, in_covid_window, make_origins
from src.models.gbm import LGBMForecaster

log = logging.getLogger(__name__)

TARGET = "delay_minutes"
BASELINE = "hist_rate"
TOP_SHARE = 0.10


def is_major(minutes, threshold: float = config.MAJOR_DELAY_MIN) -> np.ndarray:
    return np.asarray(minutes, float) >= threshold


class HistoricalRate:
    """Training share of major-delay hours by (line, day of week, hour); unseen cell -> line
    rate -> overall rate."""

    KEYS = ["line", "dow", "hour"]

    def __init__(self, name: str = BASELINE, threshold: float = config.MAJOR_DELAY_MIN):
        self.name = name
        self.threshold = threshold

    def fit(self, train: pd.DataFrame) -> HistoricalRate:
        t = train.assign(
            line=train["line"].astype(str), _event=is_major(train[TARGET], self.threshold)
        )
        self.cell_ = t.groupby(self.KEYS)["_event"].mean()
        self.line_ = t.groupby("line")["_event"].mean()
        self.overall_ = float(t["_event"].mean())
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        f = future.assign(line=future["line"].astype(str))
        idx = pd.MultiIndex.from_frame(f[self.KEYS])
        p = pd.Series(self.cell_.reindex(idx).to_numpy(), index=f.index)
        p = p.fillna(f["line"].map(self.line_)).fillna(self.overall_)
        return p.to_numpy(dtype=float)


class LGBMRisk(LGBMForecaster):
    """LightGBM binary classifier on the forecasting features (no quantile models)."""

    predict_interval = None  # probabilities have no forecast interval

    def __init__(self, name: str = "lightgbm_risk", threshold: float = config.MAJOR_DELAY_MIN):
        super().__init__(name=name, objective="binary", quantiles=())
        self.threshold = threshold

    def fit(self, train: pd.DataFrame) -> LGBMRisk:
        binary = train.assign(**{TARGET: is_major(train[TARGET], self.threshold).astype(float)})
        super().fit(binary)
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        return np.clip(self.booster_.predict(self._X(future)), 0.0, 1.0)


def risk_metrics(event, p, top_share: float = TOP_SHARE) -> dict[str, float]:
    """Brier score, ROC AUC, average precision, and precision / lift in the ``top_share``
    riskiest hours (ties broken by order)."""
    event = np.asarray(event, float)
    p = np.asarray(p, float)
    base = float(event.mean())
    k = max(1, int(round(top_share * len(p))))
    top = np.argsort(-p, kind="stable")[:k]
    prec = float(event[top].mean())
    both = 0 < event.sum() < len(event)
    return {
        "base_rate": base,
        "brier": float(np.mean((p - event) ** 2)),
        "auc": float(roc_auc_score(event, p)) if both else np.nan,
        "avg_precision": float(average_precision_score(event, p)) if both else np.nan,
        "precision_top": prec,
        "lift_top": prec / base if base > 0 else np.nan,
    }


def summarize_risk(
    preds: pd.DataFrame,
    threshold: float = config.MAJOR_DELAY_MIN,
    baseline: str = BASELINE,
    top_share: float = TOP_SHARE,
) -> pd.DataFrame:
    """Metrics per model and line plus pooled ``line == "ALL"``; ``brier_skill`` is
    1 - Brier / Brier of ``baseline`` on the same rows."""
    both = pd.concat([preds, preds.assign(line="ALL")], ignore_index=True)
    rows = []
    for (model, line), g in both.groupby(["model", "line"], sort=False):
        m = risk_metrics(is_major(g["y"], threshold), g["yhat"], top_share)
        rows.append({"model": model, "line": line, **m, "n_folds": int(g["origin"].nunique())})
    s = pd.DataFrame(rows)
    base = s[s["model"] == baseline].set_index("line")["brier"]
    s["brier_skill"] = 1.0 - s["brier"] / s["line"].map(base)
    order = {ln: i for i, ln in enumerate([*config.FORECAST_LINES, "ALL"])}
    s = s.sort_values(["model", "line"], key=lambda c: c.map(order) if c.name == "line" else c)
    cols = ["model", "line", "base_rate", "brier", "brier_skill", "auc", "avg_precision",
            "precision_top", "lift_top", "n_folds"]  # fmt: skip
    return s[cols].reset_index(drop=True)


def plot_calibration(preds: pd.DataFrame, threshold: float = config.MAJOR_DELAY_MIN) -> Path:
    """Predicted vs observed share of major-delay hours, in bins of predicted probability."""
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    colors = {BASELINE: plotting.SLOTS[1], "lightgbm_risk": plotting.SLOTS[0]}
    labels = {BASELINE: "Historical rate", "lightgbm_risk": "LightGBM risk model"}
    bins = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    top = 0.0
    for model, g in preds.groupby("model", sort=False):
        b = pd.cut(g["yhat"], bins, include_lowest=True)
        cal = g.assign(event=is_major(g["y"], threshold)).groupby(b, observed=True)
        cal = cal.agg(p=("yhat", "mean"), obs=("event", "mean"), n=("event", "size"))
        cal = cal[cal["n"] >= 30]
        top = max(top, float(cal[["p", "obs"]].max().max()))
        ax.plot(
            cal["p"],
            cal["obs"],
            marker="o",
            markersize=8,
            linewidth=2,
            color=colors.get(model, plotting.SLOTS[2]),
            label=labels.get(model, model),
        )
    lim = max(0.05, round(top * 1.15, 2))
    ax.plot([0, lim], [0, lim], color=plotting.BASELINE, linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Predicted probability of a major delay")
    ax.set_ylabel("Observed share of hours with a major delay")
    ax.set_title(f"Calibration: hours with {threshold:g}+ delay minutes", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    path = config.REPORTS / "figures" / "risk_calibration.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def next_week_risk(panel: pd.DataFrame, events: pd.DataFrame | None) -> pd.DataFrame:
    """Probability of a major delay for each line-hour of the 168 hours after the data."""
    from src.models.train import future_frame

    model = LGBMRisk().fit(panel[~in_covid_window(panel["timestamp"])])
    fut = future_frame(panel, events)
    return pd.DataFrame(
        {
            "line": fut["line"].astype(str),
            "timestamp": fut["timestamp"],
            "p_major": model.predict(fut),
        }
    )


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="3 weekly folds (CI)")
    ap.add_argument("--panel", default=str(config.DATA_PROCESSED / "panel_line_hour.parquet"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    panel = pd.read_parquet(args.panel)
    last = panel["timestamp"].max()
    origins = make_origins(last, n_folds=3, step_days=7) if args.quick else make_origins(last)
    preds = backtest([HistoricalRate(), LGBMRisk()], panel, origins, weather="climatology")
    metrics = config.REPORTS / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    res = summarize_risk(preds)
    res.to_csv(metrics / "risk_results.csv", index=False)
    preds.to_parquet(metrics / "risk_predictions.parquet", index=False)
    plot_calibration(preds)

    from src.models.train import _load_events

    next_week_risk(panel, _load_events()).to_parquet(
        metrics / "risk_next_week.parquet", index=False
    )
    log.info("risk results (ALL):\n%s", res[res["line"] == "ALL"].round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
