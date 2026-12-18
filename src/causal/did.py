"""Two-way fixed-effects difference-in-differences for home games, with placebo and robustness.

Run: ``python -m src.causal.did`` (``make causal``).

Outcome: delay minutes per station-hour. Treatment D = station within the radius of a venue AND
the hour falls inside a final-game window (2 h before start to 2 h after end). Station and
hourly-timestamp fixed effects absorb station levels and everything common to the city in a
given hour. Standard errors are clustered by station, but with only a few treated stations they
can be too small, so a placebo randomization p-value is reported as the headline significance.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import config
from src.causal.panel import did_sample, event_windows, station_hour_panel

log = logging.getLogger(__name__)

TZ = config.TZ
N_PLACEBO = 200


@dataclass
class DidResult:
    effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_obs: int
    n_treated_stations: int
    n_control_stations: int
    radius_km: float
    label: str


def fit_twfe(sample: pd.DataFrame, radius_km: float, label: str = "main") -> DidResult:
    """PanelOLS(delay_minutes ~ D + EntityEffects + TimeEffects), SEs clustered by station."""
    from linearmodels.panel import PanelOLS

    station = sample["station"].astype("category").cat.codes
    hour = pd.Series(_codes(sample["timestamp"]), index=sample.index)
    idx = pd.MultiIndex.from_arrays([station.to_numpy(), hour.to_numpy()], names=["s", "t"])
    y = pd.Series(sample["delay_minutes"].to_numpy(float), index=idx, name="delay_minutes")
    X = pd.DataFrame({"D": sample["D"].to_numpy(float)}, index=idx)
    res = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    ci = res.conf_int().loc["D"]
    by_station = sample.groupby("station")["treated"].first()
    return DidResult(
        effect=float(res.params["D"]),
        se=float(res.std_errors["D"]),
        ci_low=float(ci["lower"]),
        ci_high=float(ci["upper"]),
        p_value=float(res.pvalues["D"]),
        n_obs=int(res.nobs),
        n_treated_stations=int(by_station.sum()),
        n_control_stations=int((~by_station).sum()),
        radius_km=float(radius_km),
        label=label,
    )


def _codes(x) -> np.ndarray:
    """Integer group codes; datetimes are coded by their int64 value (much faster than
    factorizing tz-aware timestamps)."""
    s = pd.Series(x)
    if isinstance(s.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(s):
        values = pd.DatetimeIndex(s).asi8
    else:
        values = s.to_numpy()
    return pd.factorize(values, sort=True)[0]


def _two_way_demean(x, s_codes: np.ndarray, t_codes: np.ndarray) -> np.ndarray:
    """x - station mean - hour mean + grand mean, with integer group codes (fast bincount)."""
    x = np.asarray(x, float)
    s_mean = np.bincount(s_codes, x) / np.bincount(s_codes)
    t_mean = np.bincount(t_codes, x) / np.bincount(t_codes)
    return x - s_mean[s_codes] - t_mean[t_codes] + x.mean()


def twfe_point(y, D, station, time) -> float:
    """Exact TWFE coefficient on a balanced panel via two-way demeaning (Frisch-Waugh)."""
    s_codes, t_codes = _codes(station), _codes(time)
    if np.unique(np.bincount(t_codes)).size != 1:
        raise ValueError("twfe_point needs a balanced panel (same stations in every hour)")
    d = _two_way_demean(D, s_codes, t_codes)
    return float(np.dot(d, np.asarray(y, float)) / np.dot(d, d))


def randomization_p(real_effect: float, placebo_effects: np.ndarray) -> float:
    """Share of placebo draws at least as extreme as the real effect."""
    return float(np.mean(np.abs(np.asarray(placebo_effects)) >= abs(real_effect)))


def placebo_dates(
    game_dates: pd.DatetimeIndex, allowed: pd.DatetimeIndex, rng: np.random.Generator
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Map each real game date to a random non-game date with the same weekday and year
    (without replacement within each weekday-year when enough dates exist)."""
    games = pd.DatetimeIndex(game_dates).normalize().unique()
    taken = set(games)
    pool = pd.DatetimeIndex(
        [d for d in pd.DatetimeIndex(allowed).normalize().unique() if d not in taken]
    )
    out: dict[pd.Timestamp, pd.Timestamp] = {}
    for (year, dow), g in pd.Series(games, index=games).groupby([games.year, games.day_of_week]):
        cand = pool[(pool.year == year) & (pool.day_of_week == dow)]
        if len(cand) == 0:
            raise ValueError(f"no placebo candidates for year {year}, weekday {dow}")
        pick = rng.choice(len(cand), size=len(g), replace=len(cand) < len(g))
        out.update(dict(zip(g.index, cand[pick], strict=True)))
    return out


def placebo(
    sample: pd.DataFrame,
    events: pd.DataFrame,
    n_draws: int = N_PLACEBO,
    rng_seed: int = config.SEED,
) -> pd.DataFrame:
    """Re-estimate the effect after moving every game to a random non-game date (same weekday
    and year, same clock times). The sample rows stay the same; only D changes."""
    rng = np.random.default_rng(rng_seed)
    windows = event_windows(events)
    local = sample["timestamp"].dt.tz_localize(None)
    sample_ns = local.to_numpy("datetime64[ns]").astype("int64")
    hours, dates = [], []
    for s, e, start in zip(
        windows["win_start"], windows["win_end"], windows["event_start"], strict=True
    ):
        h = pd.date_range(s, e - pd.Timedelta(hours=1), freq="h").tz_localize(None)
        hours.append(h.asi8)
        dates.append(np.full(len(h), start.tz_localize(None).normalize().value))
    hours, dates = np.concatenate(hours), np.concatenate(dates)
    sample_dates = local.dt.normalize().unique()
    game_dates = pd.DatetimeIndex(np.unique(dates)).intersection(sample_dates)
    allowed = pd.DatetimeIndex(sample_dates)

    treated = sample["treated"].to_numpy()
    s_codes, t_codes = _codes(sample["station"]), _codes(sample["timestamp"])
    y_dm = _two_way_demean(sample["delay_minutes"], s_codes, t_codes)
    rows = []
    for draw in range(n_draws):
        m = placebo_dates(game_dates, allowed, rng)
        shift = pd.Series({k.value: v.value - k.value for k, v in m.items()})
        delta = pd.Series(dates).map(shift).to_numpy()
        ok = ~np.isnan(delta)
        fake_hours = np.unique(hours[ok] + delta[ok].astype("int64"))
        D = treated & np.isin(sample_ns, fake_hours)
        d = _two_way_demean(D, s_codes, t_codes)
        rows.append({"draw": draw, "effect": float(np.dot(d, y_dm) / np.dot(d, d))})
    return pd.DataFrame(rows)


def robustness(
    panel: pd.DataFrame, stations: pd.DataFrame, events: pd.DataFrame
) -> list[DidResult]:
    out = []
    for r in (config.TREAT_RADIUS_KM, *config.ROBUST_RADII_KM):
        label = "main" if r == config.TREAT_RADIUS_KM else f"radius_{r:g}km"
        out.append(fit_twfe(did_sample(panel, stations, events, r), r, label))
    return out


def _placebo_figure(draws: pd.DataFrame, real: float, p: float):
    from src import plotting

    plotting.apply_style()
    plt = plotting.plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(draws["effect"], bins=30, color=plotting.SLOTS[0], edgecolor=plotting.SURFACE)
    ax.axvline(real, color=plotting.INK, linewidth=2)
    ax.text(
        real,
        ax.get_ylim()[1],
        f"real estimate {real:.3f} \nrandomization p = {p:.3f} ",
        va="top",
        ha="right",
        fontsize=8,
        color=plotting.INK,
    )
    ax.set_xlabel("Placebo effect (delay minutes per station-hour)")
    ax.set_ylabel("Placebo draws")
    ax.set_title(f"Game-night effect vs {len(draws)} placebo date assignments")
    return fig


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    P = config.DATA_PROCESSED
    delays = pd.read_parquet(P / "delays.parquet")
    stations = pd.read_parquet(P / "stations.parquet")
    events = pd.read_parquet(P / "events.parquet")
    end = f"{delays['timestamp'].max().tz_localize(None).date()} 23:00"
    panel = station_hour_panel(delays, stations, config.START_DATE, end)
    return panel, stations, events


SNOW_LINES = ("YU", "BD", "SHP", "SRT")
SRT_LAST_DAY = "2023-07-23"  # Line 3 closed after this date


def run_snow() -> pd.DataFrame:
    """Snowstorm effect per line on daily minutes (2014 onward; SRT only while it ran)."""
    from src.causal.snow import matched_days, plot_snow_effects, snow_effects
    from src.eda import daily_minutes

    P = config.DATA_PROCESSED
    daily = daily_minutes(pd.read_parquet(P / "delays.parquet"))
    daily = daily[daily["line"].isin(SNOW_LINES)]
    daily = daily[~((daily["line"] == "SRT") & (daily["date"] > pd.Timestamp(SRT_LAST_DAY)))]
    matched = matched_days(pd.read_parquet(P / "weather_daily.parquet"), daily)
    res = snow_effects(matched)
    order = {ln: i for i, ln in enumerate(SNOW_LINES)}
    res = res.sort_values("line", key=lambda c: c.map(order)).reset_index(drop=True)
    res["dropped_storms"] = matched.attrs["dropped_storms"]
    plot_snow_effects(res)
    log.info("snow effects:\n%s", res.round(2).to_string(index=False))
    return res


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--placebo-draws", type=int, default=N_PLACEBO)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    panel, stations, events = load_inputs()
    results = robustness(panel, stations, events)
    # A placebo distribution per radius: the station-clustered SE is unreliable with 1-8
    # treated stations, so every radius gets a randomization p-value.
    all_draws, baselines = [], {}
    for r in results:
        sample = did_sample(panel, stations, events, r.radius_km)
        # Mean minutes per station-hour at treated stations outside game windows (scale).
        baselines[r.label] = float(
            sample.loc[sample["treated"] & ~sample["in_window"], "delay_minutes"].mean()
        )
        d = placebo(sample, events, n_draws=args.placebo_draws).assign(label=r.label)
        all_draws.append(d)
    draws = pd.concat(all_draws, ignore_index=True)

    metrics = config.REPORTS / "metrics"
    figures = config.REPORTS / "figures"
    metrics.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([asdict(r) for r in results])
    grouped = draws.groupby("label")["effect"]
    table["placebo_mean"] = table["label"].map(grouped.mean())
    table["baseline_mean"] = table["label"].map(baselines)
    table["placebo_p"] = [
        randomization_p(e, grouped.get_group(lb).to_numpy())
        for e, lb in zip(table["effect"], table["label"], strict=True)
    ]
    table.to_csv(metrics / "did_results.csv", index=False)
    draws[["label", "draw", "effect"]].to_csv(metrics / "placebo_draws.csv", index=False)
    main_res = results[0]
    main_draws = draws[draws["label"] == main_res.label]
    main_p = float(table.loc[table["label"] == main_res.label, "placebo_p"].iloc[0])
    fig = _placebo_figure(main_draws, main_res.effect, main_p)
    fig.savefig(figures / "placebo_hist.png")

    from src.causal.event_study import event_study, plot_event_study

    es = event_study(panel, stations, events, config.TREAT_RADIUS_KM)
    es.to_csv(metrics / "event_study_games.csv", index=False)
    plot_event_study(es)

    snow = run_snow()
    snow.to_csv(metrics / "snow_effects.csv", index=False)
    log.info("DiD results:\n%s", table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
