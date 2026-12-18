"""Event study around game start: treated x relative-hour dummies with station and hour FEs.

Checks parallel pre-trends: coefficients for hours before the window opens should be ~0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.causal.panel import assign_groups, event_windows

TZ = config.TZ
NONE = -999


def relative_hours(timestamps: pd.Series, starts: pd.Series, leads: int, lags: int) -> np.ndarray:
    """Hours relative to the nearest event start (start floored to the hour) when within
    [-leads, lags]; NONE otherwise. Ties keep the earlier event."""
    t = timestamps.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()
    hour_ns = 3_600_000_000_000
    s = np.sort(starts.dt.tz_convert("UTC").dt.floor("h").dt.as_unit("ns").astype("int64").unique())
    out = np.full(len(t), NONE)
    best = np.full(len(t), np.inf)
    for start in s:
        k = (t - start) // hour_ns
        ok = (k >= -leads) & (k <= lags) & (np.abs(k) < best)
        out[ok] = k[ok]
        best[ok] = np.abs(k[ok])
    return out


def event_study(
    panel: pd.DataFrame,
    stations: pd.DataFrame,
    events: pd.DataFrame,
    radius_km: float = config.TREAT_RADIUS_KM,
    leads: int = 6,
    lags: int = 8,
    ref: int = -3,
) -> pd.DataFrame:
    """Coefficients for treated x 1[rel_hour == k], k in [-leads, lags] minus `ref`.
    Sample: treated + control stations, clock hours (by weekday) that ever fall in
    [-leads, lags] of a final game start."""
    from linearmodels.panel import PanelOLS

    from src.causal.did import _codes

    groups = assign_groups(stations, radius_km)
    keep = groups[groups != "excluded"]
    p = panel[panel["station"].isin(keep.index)]
    starts = event_windows(events)["event_start"]

    # Restrict to (weekday, hour) cells that occur within the study window of some game.
    local_starts = starts.dt.tz_localize(None).dt.floor("h")
    cells = set()
    for k in range(-leads, lags + 1):
        h = local_starts + pd.Timedelta(hours=k)
        cells.update((h.dt.day_of_week * 24 + h.dt.hour).tolist())
    local = p["timestamp"].dt.tz_localize(None)
    p = p[(local.dt.day_of_week * 24 + local.dt.hour).isin(cells)]

    rel = relative_hours(p["timestamp"], starts, leads, lags)
    treated = p["station"].map(keep).eq("treated").to_numpy()
    ks = [k for k in range(-leads, lags + 1) if k != ref]
    X = pd.DataFrame({f"k{k}": (treated & (rel == k)).astype(float) for k in ks})

    idx = pd.MultiIndex.from_arrays(
        [_codes(p["station"]), _codes(p["timestamp"])], names=["s", "t"]
    )
    X.index = idx
    y = pd.Series(p["delay_minutes"].to_numpy(float), index=idx, name="delay_minutes")
    res = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    ci = res.conf_int()
    return pd.DataFrame(
        {
            "rel_hour": ks,
            "coef": [float(res.params[f"k{k}"]) for k in ks],
            "ci_low": [float(ci.loc[f"k{k}", "lower"]) for k in ks],
            "ci_high": [float(ci.loc[f"k{k}", "upper"]) for k in ks],
        }
    )


def plot_event_study(df: pd.DataFrame, radius_km: float = config.TREAT_RADIUS_KM) -> Path:
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    d = df.sort_values("rel_hour")
    ref = sorted(
        set(range(int(d["rel_hour"].min()), int(d["rel_hour"].max()) + 1)) - set(d["rel_hour"])
    )
    # The reference hour is 0 by construction; plot it so the line does not skip it.
    d = pd.concat(
        [d, pd.DataFrame({"rel_hour": ref, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0})]
    ).sort_values("rel_hour")
    win_end = config.EVENT_DEFAULT_HOURS + config.EVENT_POST_H - 1  # last hour in the window
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvspan(
        -config.EVENT_PRE_H - 0.5,
        win_end + 0.5,
        color=plotting.SHADE,
        zorder=0,
        label="Game window (3 h game + 2 h either side)",
    )
    ax.fill_between(
        d["rel_hour"],
        d["ci_low"],
        d["ci_high"],
        color=plotting.SLOTS[0],
        alpha=0.2,
        linewidth=0,
        label="95% CI",
    )
    ax.plot(
        d["rel_hour"],
        d["coef"],
        color=plotting.SLOTS[0],
        linewidth=2,
        marker="o",
        markersize=5,
        label="Effect",
    )
    ax.plot(
        ref,
        [0.0] * len(ref),
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor=plotting.SURFACE,
        markeredgecolor=plotting.SLOTS[0],
        label="Reference hour (fixed at 0)",
    )
    ax.axhline(0, color=plotting.BASELINE, linewidth=1)
    ax.set_xlabel("Hours relative to game start (reference: -3)")
    ax.set_ylabel("Extra delay minutes per station-hour")
    ax.set_title(
        f"Event study: stations within {radius_km:g} km of a venue vs controls > "
        f"{config.CONTROL_MIN_KM:g} km"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncols=4)
    out = config.REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "event_study_games.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
