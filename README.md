# TTC subway delays: forecasting, causal effects and anomalies

A pipeline and dashboard built on Toronto's public subway delay logs (2014 to Oct 2026, 272,777
incidents), joined with hourly weather and every Leafs, Raptors and Blue Jays home game. It
forecasts next week's delay minutes per line and hour, and tests them honestly against simple
baselines. It also estimates whether home games and snowstorms *cause* extra delay, using
difference in differences with placebo tests, and flags unusual weeks at each station.

Several public TTC delay dashboards already exist, such as ttcdelayinsights.ca and the
SmartTransit repo. They are descriptive: charts of what happened. This project leads with what they
leave out: **forecasts scored against baselines, causal estimates with placebo tests, and
anomaly detection checked against the public record.**

**Live dashboard:** https://ttc-delays.streamlit.app

![Dashboard overview](reports/figures/dashboard.png)

## Key results

Every number below is read from `reports/key_results.json` (`python -m src.report_numbers`), and
`tests/test_readme.py` checks that they match.

- **Forecasting: better than "same as last week", but not better than a simple average.**
  Using only what is known a week ahead (typical weather for the time of year, not the real
  weather), LightGBM cuts hourly MAE by 22.3% compared with repeating the same hour last week
  (3.05 vs 3.92 minutes), and wins all 13 weekly backtest folds. However, a historical average
  for each weekday and hour does slightly better (22.9%, MAE 3.02), and LightGBM beats it in
  only 6 of 13 folds. Knowing the week's real weather would barely help (22.4%). Most of what can
  be predicted is the weekly rhythm. The 80% forecast interval covers 92.8% of hours, so it
  is wider than it needs to be.
- **Major delays can't be predicted better than the usual rate for each weekday and hour.**
  A LightGBM classifier for hours with 15+ delay minutes (3.8% of hours) ranks risky hours
  about as well as the historical weekday-and-hour rate (AUC 0.741 vs 0.736), and its
  probabilities are 0.4% less accurate (Brier score). Major delays look like one-off incidents
  that the calendar, weather and recent delays cannot foresee.
- **Game nights: no clear effect at the main 1 km radius.** At the 3 stations within 1 km of
  Scotiabank Arena and Rogers Centre, home games add an estimated 0.016 delay minutes per
  station-hour (confidence interval -0.020 to 0.053; placebo p = 0.095 from 200 placebo
  draws).
- **Union station on its own shows a small effect.** Within 0.5 km the estimate is 0.060 minutes
  per station-hour, 39% above Union's usual level, and 0 of 200 placebo draws were as large. In
  absolute terms it is small.
- **Snowstorms: every line's estimate is positive, but none is statistically clear.** Compared
  with matched calm days, storm days average from 3 extra delay minutes on Sheppard up to 98 on
  Yonge-University. All the confidence intervals include zero across 31 storms: a few storms
  shut down whole sections of a line, but most storm days look ordinary.
- **Unusual weeks match real events.** 4 of the 5 biggest station spikes line up with
  documented events (two major snowstorms, including Toronto's record single-day snowfall, and
  a Scarborough RT shutdown), and the detector finds 48 lasting level shifts.

## Data sources

| Data | Source |
|---|---|
| Subway delay logs (and the streetcar and bus logs, not yet used) | [City of Toronto Open Data: TTC subway delay data](https://open.toronto.ca/dataset/ttc-subway-delay-data/) |
| Station locations (GTFS) | [TTC routes and schedules](https://open.toronto.ca/dataset/ttc-routes-and-schedules/) |
| Hourly and daily weather | [Environment and Climate Change Canada, OGC API](https://api.weather.gc.ca/) (Toronto City, Billy Bishop, Pearson) |
| Maple Leafs schedule | [NHL web API](https://api-web.nhle.com/) |
| Raptors schedule | [nba_api](https://github.com/swar/nba_api) |
| Blue Jays schedule | [MLB-StatsAPI](https://github.com/toddrob99/MLB-StatsAPI) |

Downloads are cached in `data/raw/` and never edited. Details, quirks and how they were checked
are in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Method

- **Cleaning:** the yearly delay files are merged into one schema. Free-text station names are
  matched to GTFS stations, and mis-encoded cause descriptions are repaired.
- **Forecasting:** the target is delay minutes per line and hour for Lines 1, 2 and 4. Features
  are calendar, lag, weather and event features, all limited to what is known a week ahead:
  lags never look inside the test week, and the test week's weather is replaced by the recent
  average for that hour of the week. Seasonal naive, historical mean, Prophet and LightGBM
  (Tweedie loss, plus quantile models for intervals) are compared in a rolling-origin backtest.
  The COVID period is left out of training.
- **Major-delay risk:** a LightGBM classifier for hours with 15+ delay minutes, on the same folds
  and features, scored on ranking (AUC, hit rate in the riskiest 10% of hours) and probability
  accuracy (Brier score) against the historical weekday-and-hour rate.
- **Game nights:** two-way fixed-effects difference in differences on station-hours, with stations
  near the arenas compared against stations more than 5 km away. Includes an event study, a
  placebo test that moves games to random dates, and robustness checks at other radii.
- **Snowstorms:** storm days are matched to calm days on the same weekday, month and year, then
  compared with a regression per line.
- **Anomalies:** a robust z-score (median and MAD) on weekly minutes per station, plus PELT change
  points. The top spikes match documented events, such as the February 2025 storms and Toronto's
  record January 2026 snowfall.

Full write-up, assumptions and limitations: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). The
notebooks in `notebooks/` walk through the EDA, forecasting and causal results.

## How to run

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # uv sync
make data      # download, clean, build features (first run downloads a few hundred MB)
make train     # backtests, final model, next-week forecast, dashboard bundle
make causal    # difference in differences, placebo, event study, snowstorm effects
make anomaly   # station spikes and level shifts
make app       # streamlit run src/app/streamlit_app.py
make test      # pytest on the small samples in data/sample/
make all       # data train causal anomaly bundle
```

The dashboard reads only the small precomputed bundle in `reports/app/`, so `make app` works on a
fresh clone with no downloads. `src/app/requirements.txt` lists just the dashboard's packages.
Streamlit Community Cloud reads it before the root `uv.lock` because it sits next to the
entrypoint.

## Limitations and next steps

- **Forecast value:** neither the minutes forecast nor the major-delay risk model beats a
  weekday-and-hour average. Better gains probably need features the logs lack, such as planned
  closures, crowding, train counts or equipment age.
- **Game nights:** only a few stations are treated, so standard errors clustered by station are
  unreliable; the placebo test is the main evidence. There is no attendance data, and game end
  times are assumed to be start + 3 hours.
- **Snowstorms:** snowfall is measured at Pearson only, and storm impact is very uneven, so 13
  years of storms are still too few to pin down an average effect.
- **Station attribution:** delays are logged at the station where they were reported, which may
  not be where the problem started.
- **Next steps:** add streetcar and bus routes (the data is public; the plan's optional Phase 7),
  add planned weekend closures as a feature, and refresh the data monthly.
