"""Station anomalies (weekly spikes) and level shifts in subway delay minutes.

Run: ``python -m src.anomaly.detect`` (``make anomaly``).

Spikes: a week is flagged when its minutes exceed the rolling median of the previous
ANOMALY_WINDOW_WEEKS weeks by more than ANOMALY_K x MAD (MAD floored at ANOMALY_MIN_MAD so
quiet stations do not flag every non-zero week). Level shifts: PELT change points (rbf cost)
on each station's weekly series.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)

MIN_WEEKS_FOR_SHIFTS = 104
# Scales the MAD to a standard deviation for normal data, so K is in robust SD units.
MAD_SCALE = 1.4826
TOP_N = 50


def weekly_station_minutes(delays: pd.DataFrame) -> pd.DataFrame:
    """Delay minutes per station per Monday-start week, zero-filled over the full week range."""
    d = delays[delays["station"].notna()]
    if "mode" in d:
        d = d[d["mode"] == "subway"]
    local = d["timestamp"].dt.tz_localize(None)
    week = (local.dt.normalize() - pd.to_timedelta(local.dt.day_of_week, unit="D")).dt.as_unit("ns")
    agg = (
        d.assign(week_start=week, m=d["min_delay"].fillna(0).astype("int64"))
        .groupby(["station", "week_start"])["m"]
        .sum()
    )
    weeks = pd.date_range(week.min(), week.max(), freq="7D").as_unit("ns")
    stations = sorted(d["station"].astype(str).unique())
    idx = pd.MultiIndex.from_product([stations, weeks], names=["station", "week_start"])
    return agg.reindex(idx, fill_value=0).rename("minutes").reset_index()


def flag_spikes(
    weekly: pd.DataFrame,
    window: int = config.ANOMALY_WINDOW_WEEKS,
    k: float = config.ANOMALY_K,
    min_mad: float = config.ANOMALY_MIN_MAD,
) -> pd.DataFrame:
    """Add baseline_median, mad, threshold, is_spike. The baseline uses only earlier weeks."""
    w = weekly.sort_values(["station", "week_start"]).reset_index(drop=True)

    def per_station(x: pd.Series) -> pd.DataFrame:
        prev = x.shift(1)
        med = prev.rolling(window, min_periods=8).median()
        raw_mad = prev.rolling(window, min_periods=8).apply(
            lambda a: np.median(np.abs(a - np.median(a))), raw=True
        )
        return pd.DataFrame(
            {"baseline_median": med, "mad": np.maximum(MAD_SCALE * raw_mad, min_mad)}
        )

    parts = [per_station(g["minutes"].astype(float)) for _, g in w.groupby("station", sort=False)]
    stats = pd.concat(parts).loc[w.index]
    w = pd.concat([w, stats], axis=1)
    w.loc[w["baseline_median"].isna(), "mad"] = np.nan
    w["threshold"] = w["baseline_median"] + k * w["mad"]
    w["is_spike"] = (w["minutes"] > w["threshold"]).fillna(False).astype(bool)
    return w


def level_shifts(weekly: pd.DataFrame, penalty: float = 10.0) -> pd.DataFrame:
    """PELT (rbf) change points per station with at least MIN_WEEKS_FOR_SHIFTS weeks."""
    import ruptures

    rows = []
    for station, g in weekly.sort_values("week_start").groupby("station"):
        if len(g) < MIN_WEEKS_FOR_SHIFTS:
            continue
        x = g["minutes"].to_numpy(float)
        bkps = ruptures.Pelt(model="rbf").fit(x.reshape(-1, 1)).predict(pen=penalty)
        bounds = [0, *bkps]
        weeks = g["week_start"].to_numpy()
        for a, b, c in zip(bounds[:-2], bounds[1:-1], bounds[2:], strict=True):
            rows.append(
                {
                    "station": station,
                    "change_week": pd.Timestamp(weeks[b]),
                    "mean_before": float(x[a:b].mean()),
                    "mean_after": float(x[b:c].mean()),
                }
            )
    return pd.DataFrame(rows, columns=["station", "change_week", "mean_before", "mean_after"])


def plot_station(flagged: pd.DataFrame, station: str):
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    g = flagged[flagged["station"] == station]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        g["week_start"],
        g["minutes"],
        color=plotting.SLOTS[0],
        linewidth=1.2,
        label="Weekly delay minutes",
    )
    ax.plot(
        g["week_start"],
        g["threshold"],
        color=plotting.INK_MUTED,
        linewidth=1,
        linestyle=(0, (3, 3)),
        label="Spike threshold",
    )
    s = g[g["is_spike"]]
    ax.plot(
        s["week_start"],
        s["minutes"],
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor=plotting.SLOTS[1],
        markeredgecolor=plotting.SURFACE,
        label="Flagged week",
    )
    ax.set_ylabel("Delay minutes per week")
    ax.set_title(f"{station}: weekly delay minutes and flagged spikes")
    ax.legend(loc="upper left", fontsize=8, ncols=3)
    ax.set_ylim(bottom=0)
    return fig


def spike_summary(flagged: pd.DataFrame) -> dict:
    """Counts behind the spike rule: station-weeks with a baseline, and how many were flagged."""
    based = flagged[flagged["threshold"].notna()]
    n, k = int(len(based)), int(based["is_spike"].sum())
    return {
        "weeks_with_baseline": n,
        "spike_weeks": k,
        "spike_share": k / n if n else 0.0,
        "stations": int(based.loc[based["is_spike"], "station"].nunique()),
    }


def main(argv: list[str] | None = None) -> pd.DataFrame:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    P = config.DATA_PROCESSED
    delays = pd.read_parquet(P / "delays.parquet")
    names = set(pd.read_parquet(P / "stations.parquet")["station"])
    delays = delays[delays["station"].isin(names)]
    weekly = weekly_station_minutes(delays)
    flagged = flag_spikes(weekly)
    spikes = flagged[flagged["is_spike"]].assign(excess=lambda d: d["minutes"] - d["threshold"])
    top = spikes.sort_values("excess", ascending=False).head(TOP_N)
    shifts = level_shifts(weekly)

    metrics, figures = config.REPORTS / "metrics", config.REPORTS / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    top.to_csv(metrics / "anomalies.csv", index=False)
    shifts.to_csv(metrics / "level_shifts.csv", index=False)
    summary = spike_summary(flagged)
    (metrics / "anomaly_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for station in top["station"].drop_duplicates().head(3):
        fig = plot_station(flagged, station)
        slug = station.lower().replace(" ", "_")
        fig.savefig(figures / f"anomaly_{slug}.png", bbox_inches="tight")
        fig.clf()
    log.info(
        "%d of %d station-weeks flagged (%d stations); %d level shifts; top 5:\n%s",
        summary["spike_weeks"],
        summary["weeks_with_baseline"],
        summary["stations"],
        len(shifts),
        top.head(5)[["station", "week_start", "minutes", "threshold"]].to_string(index=False),
    )
    return top


if __name__ == "__main__":
    main()
