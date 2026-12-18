"""Shared chart styling and the EDA figure builders (static PNGs on a light surface)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES  # noqa: E402

# Default categorical slots in fixed order; inks and rules for a light surface.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_MUTED, GRID, BASELINE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# Colour follows the entity: each subway line keeps its slot in every chart.
LINE_COLORS = {"YU": SLOTS[0], "BD": SLOTS[1], "SHP": SLOTS[2], "SRT": SLOTS[3]}
SHADE = "#f0f0f0"

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "ytick.left": False,
            "font.size": 10,
            "legend.frameon": False,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save(fig: plt.Figure, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path.relative_to(FIGURES.parent.parent)).replace("\\", "/")


def _thousands(ax, axis="y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _bars(ax, labels, values, color=SLOTS[0]) -> None:
    ax.bar(labels, values, color=color, width=0.72, edgecolor=SURFACE, linewidth=1)
    _thousands(ax)


def fig_totals(by: dict[str, pd.DataFrame], partial_note: str) -> plt.Figure:
    """2x2 of total delay minutes by year, month, day of week and hour."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    y = by["year"]
    _bars(axes[0, 0], y["year"].astype(str), y["minutes"])
    axes[0, 0].set_title("By year")
    axes[0, 0].annotate(
        partial_note,
        (1, 1),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        color=INK_MUTED,
        fontsize=8,
    )
    axes[0, 0].tick_params(axis="x", rotation=45)
    _bars(axes[0, 1], MONTHS, by["month"]["minutes"])
    axes[0, 1].set_title("By month")
    _bars(axes[1, 0], DOW, by["dow"]["minutes"])
    axes[1, 0].set_title("By day of week")
    _bars(axes[1, 1], by["hour"]["hour"].astype(str), by["hour"]["minutes"])
    axes[1, 1].set_title("By hour of day (local)")
    for ax in axes.flat:
        ax.set_ylabel("Delay minutes")
    fig.suptitle("Subway delay minutes, all lines", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def fig_top(df: pd.DataFrame, col: str, title: str) -> plt.Figure:
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(d) + 1.2))
    ax.barh(d[col], d["minutes"], color=SLOTS[0], height=0.7, edgecolor=SURFACE)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    _thousands(ax, "x")
    for yv, v, n in zip(range(len(d)), d["minutes"], d["incidents"], strict=True):
        ax.text(v, yv, f"  {v:,} min / {n:,} incidents", va="center", fontsize=8, color=INK_MUTED)
    ax.set_xlim(0, d["minutes"].max() * 1.35)
    ax.set_xlabel("Delay minutes")
    ax.set_title(title)
    return fig


def fig_distribution(min_delay: pd.Series) -> plt.Figure:
    pos = min_delay[min_delay > 0].astype(float)
    zero_share = float((min_delay == 0).mean())
    fig, ax = plt.subplots(figsize=(9, 5))
    # Whole-minute data: edges halfway between integers, heights normalised per 1-minute value
    # so wider log bins are not visually inflated.
    edges = np.unique(np.round(np.logspace(0, np.log10(pos.max() + 1), 45))) + 0.5
    edges = np.concatenate([[0.5], edges[edges > 0.5]])
    ax.hist(
        pos,
        bins=edges,
        weights=1 / np.diff(edges)[np.digitize(pos, edges) - 1],
        color=SLOTS[0],
        edgecolor=SURFACE,
        linewidth=0.8,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Delay minutes (log scale, delays > 0 only)")
    ax.set_ylabel("Incidents per 1-minute value (log scale)")
    ax.set_title(f"Delay length distribution; {zero_share:.1%} of incidents have zero delay")
    q = pos.quantile([0.5, 0.9, 0.99])
    for p, v in q.items():
        ax.axvline(v, color=INK_MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(
            v, ax.get_ylim()[1], f" p{int(p * 100)}={v:.0f}", color=INK_MUTED, fontsize=8, va="top"
        )
    return fig


def fig_two_groups(
    df: pd.DataFrame, key: str, order: list[str], labels: list[str], title: str, ylabel: str
) -> plt.Figure:
    d = df.set_index(key).loc[order]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(labels, d["mean_minutes"], color=SLOTS[0], width=0.55, edgecolor=SURFACE)
    n_col = "days" if "days" in d else "nights"
    for i, (m, med, n) in enumerate(
        zip(d["mean_minutes"], d["median_minutes"], d[n_col], strict=True)
    ):
        ax.text(
            i,
            m,
            f"mean {m:,.1f}\nmedian {med:,.0f}\nn={n:,}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    ax.set_ylim(0, d["mean_minutes"].max() * 1.35)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig


def fig_covid(monthly: pd.DataFrame, window: tuple[str, str]) -> plt.Figure:
    """Monthly minutes and incidents as separate panels (no dual axis), COVID window shaded."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    for ax, col, label in zip(
        axes, ["minutes", "incidents"], ["Delay minutes", "Incidents"], strict=True
    ):
        ax.axvspan(w0, w1, color=SHADE, zorder=0)
        ax.plot(monthly["month"], monthly[col], color=SLOTS[0], linewidth=2)
        ax.set_ylabel(f"{label} per month")
        _thousands(ax)
    axes[0].text(
        w0 + (w1 - w0) / 2,
        axes[0].get_ylim()[1],
        "COVID window",
        ha="center",
        va="top",
        fontsize=8,
        color=INK_MUTED,
    )
    axes[0].set_title("Monthly subway delay minutes")
    axes[1].set_title("Monthly subway incidents")
    fig.tight_layout()
    return fig


def fig_line_history(monthly_by_line: pd.DataFrame, lines: list[str]) -> plt.Figure:
    """Small multiples, one per line, each in its fixed line colour."""
    fig, axes = plt.subplots(len(lines), 1, figsize=(11, 1.8 * len(lines) + 0.6), sharex=True)
    for ax, line in zip(np.atleast_1d(axes), lines, strict=True):
        g = monthly_by_line[monthly_by_line["line"] == line]
        ax.plot(g["month"], g["minutes"], color=LINE_COLORS[line], linewidth=2)
        ax.set_title(line, fontsize=10)
        ax.set_ylabel("Min / month")
        _thousands(ax)
    fig.suptitle("Monthly delay minutes by line", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


# Colour follows the model in every forecasting chart.
MODEL_COLORS = {"hist_mean": SLOTS[1], "prophet": SLOTS[2], "lightgbm": SLOTS[0]}
MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "hist_mean": "Historical mean",
    "prophet": "Prophet",
    "lightgbm": "LightGBM",
}


def fig_skill(results: pd.DataFrame, lines: list[str]) -> plt.Figure:
    """Grouped bars: MAE skill vs seasonal naive per line (and ALL) for each non-naive model."""
    models = [m for m in MODEL_COLORS if m in set(results["model"])]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.8 / len(models)
    x = np.arange(len(lines))
    for i, m in enumerate(models):
        r = results[results["model"] == m].set_index("line").loc[lines, "mae_skill_vs_naive"]
        bars = ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            r,
            width * 0.92,
            color=MODEL_COLORS[m],
            edgecolor=SURFACE,
            label=MODEL_LABELS[m],
        )
        for b, v in zip(bars, r, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v,
                f"{v:.0%}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7,
                color=INK_MUTED,
            )
    ax.axhline(0, color=BASELINE, linewidth=1)
    top = results.loc[results["model"].isin(models), "mae_skill_vs_naive"].max()
    ax.set_ylim(top=max(top, 0) * 1.25 + 0.01)  # headroom so the legend clears the labels
    ax.set_xticks(x, lines)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("MAE reduction vs seasonal naive")
    n = int(results["n_folds"].max())
    ax.set_title(f"Forecast skill by line ({n}-fold backtest; higher is better)")
    ax.legend(loc="upper left", ncols=len(models), fontsize=8)
    return fig
