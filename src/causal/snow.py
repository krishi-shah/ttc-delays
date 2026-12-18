"""Snowstorm effect per line: storm days vs matched calm days (same weekday, month and year).

Matching within weekday x month x year absorbs weekly patterns, seasonality and slow changes in
delay levels (including the post-2021 rise), so storms are compared with otherwise similar days.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

CALM_MAX_CM = 1.0


def matched_days(weather_daily: pd.DataFrame, lines_daily: pd.DataFrame) -> pd.DataFrame:
    """Rows [date, line, minutes, storm, match_id]: each storm day plus its controls (non-storm,
    same weekday/month/year, total_snow_cm < 1, not the day after a storm). Storms sharing a
    weekday, month and year share one matched set. Storm days without controls are dropped;
    their count is in ``.attrs["dropped_storms"]``."""
    w = weather_daily[["date", "total_snow_cm", "snowstorm_day"]].copy()
    w["date"] = pd.to_datetime(w["date"]).dt.normalize()
    w = w.drop_duplicates("date").set_index("date").sort_index()
    storms = w.index[w["snowstorm_day"].fillna(False).astype(bool)]
    after_storm = set(storms + pd.Timedelta(days=1))
    lines = lines_daily.assign(date=pd.to_datetime(lines_daily["date"]).dt.normalize())
    have_data = set(lines["date"])
    calm = w.index[
        (w["total_snow_cm"] < CALM_MAX_CM)
        & ~w["snowstorm_day"].fillna(False).astype(bool)
        & ~w.index.isin(after_storm)
        & w.index.isin(have_data)
    ]
    key = lambda idx: list(zip(idx.year, idx.month, idx.day_of_week, strict=True))  # noqa: E731
    calm_by_key = pd.Series(calm, index=pd.MultiIndex.from_tuples(key(calm))) if len(calm) else None

    # Storms on the same weekday in the same month and year form one matched set, so a calm
    # day is never a control twice (which would understate the clustered standard errors).
    groups: dict[tuple, list[pd.Timestamp]] = {}
    for storm in (s for s in storms if s in have_data):
        groups.setdefault((storm.year, storm.month, storm.day_of_week), []).append(storm)
    pairs, dropped = [], 0
    for i, (k, group) in enumerate(groups.items()):
        ctrl = (
            calm_by_key.loc[[k]].tolist()
            if calm_by_key is not None and k in calm_by_key.index
            else []
        )
        if not ctrl:
            dropped += len(group)
            continue
        pairs.append(
            pd.DataFrame(
                {
                    "date": [*group, *ctrl],
                    "storm": [True] * len(group) + [False] * len(ctrl),
                    "match_id": i,
                }
            )
        )
    dropped += sum(1 for s in storms if s not in have_data)
    if not pairs:
        out = pd.DataFrame(columns=["date", "line", "minutes", "storm", "match_id"])
        out.attrs["dropped_storms"] = dropped
        return out
    m = pd.concat(pairs, ignore_index=True).merge(lines[["date", "line", "minutes"]], on="date")
    out = (
        m[["date", "line", "minutes", "storm", "match_id"]]
        .sort_values(["match_id", "line", "date"])
        .reset_index(drop=True)
    )
    out.attrs["dropped_storms"] = dropped
    return out


def snow_effects(matched: pd.DataFrame) -> pd.DataFrame:
    """Per line: OLS minutes ~ storm + C(match_id), SEs clustered by match_id."""
    import statsmodels.formula.api as smf

    rows = []
    for line, g in matched.groupby("line", sort=False):
        g = g.assign(storm=g["storm"].astype(int))
        fit = smf.ols("minutes ~ storm + C(match_id)", data=g).fit(
            cov_type="cluster", cov_kwds={"groups": g["match_id"].to_numpy()}
        )
        lo, hi = fit.conf_int().loc["storm"]
        rows.append(
            {
                "line": line,
                "effect": float(fit.params["storm"]),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "p_value": float(fit.pvalues["storm"]),
                "n_storm_days": int(g.loc[g["storm"] == 1, "date"].nunique()),
                "n_control_days": int(g.loc[g["storm"] == 0, "date"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def plot_snow_effects(df: pd.DataFrame) -> Path:
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    d = df.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [plotting.LINE_COLORS.get(ln, plotting.SLOTS[0]) for ln in d["line"]]
    x = np.arange(len(d))
    ax.bar(x, d["effect"], color=colors, width=0.55, edgecolor=plotting.SURFACE)
    ax.errorbar(
        x,
        d["effect"],
        yerr=[d["effect"] - d["ci_low"], d["ci_high"] - d["effect"]],
        fmt="none",
        ecolor=plotting.INK,
        elinewidth=1.2,
        capsize=5,
    )
    for i, r in d.iterrows():
        ax.text(
            i + 0.32,
            r["effect"],
            f"{r['effect']:+.0f}\n[{r['ci_low']:.0f}, {r['ci_high']:.0f}]",
            va="center",
            fontsize=8,
            color=plotting.INK_MUTED,
        )
    ax.axhline(0, color=plotting.BASELINE, linewidth=1)
    ax.set_xticks(x, d["line"])
    ax.set_ylabel("Extra delay minutes per day (95% CI)")
    n = int(d["n_storm_days"].max())
    ax.set_title(
        f"Snowstorm days (>= {config.SNOWSTORM_CM:g} cm) vs matched calm days, up to {n} storms"
    )
    out = config.REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "snow_effects.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
