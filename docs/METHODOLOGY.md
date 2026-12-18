# Methodology

## Forecast features and leakage

The forecasting table is `data/processed/panel_line_hour.parquet`, built by
`python -m src.features.build` (the last step of `make data`). It has one row per subway line
(`FORECAST_LINES`: YU, BD, SHP) per local clock hour from `START_DATE` to the last day of delay
data. Hours with no incidents are present with zero minutes. The grid follows Toronto local time,
so the spring daylight-saving day has 23 hours and the autumn one has 25.

**Target.** `delay_minutes` is the sum of `min_delay` for incidents whose timestamp falls in
the hour. `incident_count` counts every incident, including zero-minute ones.

**Lag anchoring rule.** Forecasts are made at an origin T for the next 168 hours (T, T+168].
Every lag and rolling feature reads targets at least 168 hours back from the row it describes:

| Feature | Definition (per line) |
|---|---|
| `lag_168` | target 168 h earlier (same hour last week) |
| `lag_336` | target 336 h earlier |
| `roll_7d` | mean of the 168 hours ending 168 h earlier (at least 24 non-missing) |
| `roll_28d` | mean of the 672 hours ending 168 h earlier (at least 168 non-missing) |

So for any row in (T, T+168], every one of these features uses only targets at or before T.
`tests/test_features.py::test_no_leakage_from_forecast_window` enforces this. It overwrites
every target after T and checks that no feature in the forecast window changes. It also
fails if a lag is shortened to 167 hours.

**Calendar.** Hour, day of week and month come from local time. `is_holiday` uses Ontario
statutory holidays (`holidays` package, `CA`/`ON`). `is_school_term` marks the school-term
*period*, weekends included. A term runs from the Tuesday after Labour Day to the last Friday
of June. It excludes winter break (Dec 24 to Jan 6) and March break. March break is the Monday
to Friday week whose Monday falls between Mar 11 and 17, which matches Ontario's dates for
2019 to 2026, except 2021, when it moved to April 12–16.

**Weather is observed, not forecast.** Temperature and precipitation are the observed hourly
values (ECCC Toronto City, gap-filled from nearby stations, forward-filled for up to 3 hours).
Snow on the ground and the snowstorm flag (10 cm or more of snowfall) are daily observed
values. A real forecast issued at T would only have a weather *forecast* for (T, T+168], which
is less accurate further out. The reported accuracy of models that use weather is therefore an
**upper bound** on what a deployed system would achieve. The weather-free models (seasonal
naive, Prophet without regressors) are not affected. ECCC reports snow on the ground as missing
in May to October, so it is set to 0 there; missing winter values stay missing.
`extreme_cold` is `temp_c < EXTREME_COLD_C` (-20 °C).

**Events are known in advance.** Leafs, Raptors and Blue Jays home schedules are published
months ahead, so event features may use the schedule for the forecast window. They are only
filled for `ARENA_LINES` (YU, which serves Union, King and St Andrew). Other lines get 0, or
missing for the hour counts. `game_in_progress` is 1 when the clock hour overlaps a game
(start to start + 3 h). `hours_to_event_start` is the time until the next game that starts
the same day. `hours_since_event_end` is the time since the last game ended, if within 6 hours.

**COVID.** The panel keeps 2020–2021. Forecast training excludes `COVID_EXCLUDE`
(2020-03-15 to 2021-12-31); see `reports/metrics/eda_summary.json` for why.

## Forecasting results and what they mean

Source: `reports/metrics/forecast_results.csv`, `interval_coverage.csv` and
`shap_importance.csv`, written by `make train`. There are 13 rolling-origin folds, one week
each, every 4 weeks from 2025-11-17 to 2026-10-19.

| Model | MAE, all lines | RMSE, all lines | MAE skill vs seasonal naive |
|---|---|---|---|
| Seasonal naive | 3.920 | 14.853 | 0 |
| Historical mean (line × day × hour) | 3.024 | 11.821 | +22.9% |
| Prophet | 3.153 | 11.896 | +19.6% |
| LightGBM (Tweedie) | 3.042 | 11.805 | +22.4% |

**LightGBM beats the seasonal-naive baseline** on MAE overall (+22.4%), on every line, and in
all 13 folds. **It does not beat the historical mean.** Its MAE is 0.6% worse and its RMSE
0.1% better, and it wins only 6 of 13 folds against it. Prophet is behind both.

Why a weekly average is this hard to beat:

* **The target is mostly zeros with rare large spikes.** 73.5% of test line-hours have no
  delay minutes. The large values come from one-off incidents (medical emergencies, people on
  the track, fires) that are close to unpredictable a week ahead. The best a forecaster can do
  is learn the *expected* level for each line, day and hour, and the historical mean already
  estimates exactly that.
* **The features that would add information are weak at this horizon.** The SHAP ranking is
  line, hour, the 28-day rolling mean, and day of week, the same structure the historical mean
  encodes. Weather has an effect, but snowstorm days are rare (32 in 2014–2026). Game hours
  only apply to YU, and the raw EDA difference on game nights was small
  (`reports/metrics/eda_summary.json`); Phase 5 estimates it causally.
* **"Same hour last week" is a poor baseline here.** It copies last week's random spikes
  forward, which is why every smoothed model gains 20–23% on it.

**Intervals.** The q10–q90 interval covers 92.7% of actual hours, against a nominal 80%. On
this target the 10th percentile is 0 in every forecast hour, so the interval is really
[0, q90]. It covers the many zero hours by construction and the upper bound sits high.
Treat it as a "plausible upper range" rather than a calibrated 80% band.

**Weather caveat.** LightGBM and Prophet use observed weather, so their backtest accuracy is an
upper bound (see above). Since LightGBM only ties the weather-free historical mean, this
caveat does not change the conclusion.
