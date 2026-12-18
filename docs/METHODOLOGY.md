# Methodology

The numbers quoted in this document come from the run of 2026-12-18 (delay data through
2026-10-31). The monthly refresh (`make refresh`, run by `.github/workflows/refresh.yml`) updates
the README's Key results, the notebooks and the dashboard, but not the prose here, so later
results may differ slightly.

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

**Weather: only what is known in advance.** The panel stores observed weather: hourly
temperature and precipitation (ECCC Toronto City, gap-filled from nearby stations,
forward-filled for up to 3 hours), plus daily snow on the ground and the snowstorm flag (10 cm or
more of snowfall). A forecast issued at T cannot know the weather in (T, T+168], so the backtest
replaces the test week's weather with climatology (`evaluate.climatology_weather`): the mean of
the last 4 training weeks at the same hour of the week, with the snowstorm flag set to 0. The
live next-week forecast uses exactly the same rule. For comparison, the same folds are also run
with the real weather (`reports/metrics/forecast_results_observed_weather.csv`); that is an upper
bound no real forecast can reach. ECCC reports snow on the ground as missing in May to October,
so it is set to 0 there; missing winter values stay missing.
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
| Prophet | 3.274 | 11.915 | +16.5% |
| LightGBM (Tweedie) | 3.046 | 11.803 | +22.3% |

All models see only weather knowable in advance (see above). **LightGBM beats the
seasonal-naive baseline** on MAE overall (+22.3%), on every line, and in all 13 folds. **It does
not beat the historical mean.** Its MAE is 0.7% worse and its RMSE 0.2% better, and it wins
only 6 of 13 folds against it. Prophet is behind both.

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

**Intervals.** The q10–q90 interval covers 92.8% of actual hours, against a nominal 80%. On
this target the 10th percentile is 0 in every forecast hour, so the interval is really
[0, q90]. It covers the many zero hours by construction and the upper bound sits high.
Treat it as a "plausible upper range" rather than a calibrated 80% band.

**Does knowing the weather help?** Barely. With the test week's real weather, LightGBM's skill
is +22.4% instead of +22.3% (`forecast_results_observed_weather.csv`). Weather matters on the
few storm days, but they are too rare to move a year of hourly errors.

## Major-delay risk

**Question.** Delay *minutes* are dominated by the weekly rhythm, but riders and operators care
most about disruptions. Can a model predict which hours will have a major delay, meaning at least
`MAJOR_DELAY_MIN` = 15 delay minutes on a line in that hour?

**Set-up** (`python -m src.models.risk`, part of `make train`). The same 13 folds, the same
features and the same weather rule as the minutes forecast. Two models are compared:
* the historical rate of major-delay hours for each line, weekday and hour;
* a LightGBM binary classifier.

**Scoring.**
* Brier score: probability accuracy, reported as skill against the historical rate.
* ROC AUC: ranking of risky hours above calm ones.
* Average precision.
* Hit rate in the 10% of hours each model rates riskiest.

**Results** (`reports/metrics/risk_results.csv`, all lines; 3.8% of test hours were major):

| Model | Brier skill | AUC | Hit rate, riskiest 10% | Lift |
|---|---|---|---|---|
| Historical weekday-and-hour rate | 0 | 0.736 | 8.9% | 2.4× |
| LightGBM classifier | −0.4% | 0.741 | 8.7% | 2.3× |

**Plain reading.** The classifier does not beat the historical rate. Its ranking is a hair
better, its probabilities a hair worse, and the difference is within noise. Both models' top
10% of hours have a major delay 2.3–2.4 times as often as the average hour, so the risk is real
and concentrated (5.9% of Line 1 hours and 4.9% of Line 2 hours, against 0.5% on Line 4), but
nothing beyond the weekday-and-hour pattern predicts it a week ahead. The top causes (disorderly patrons, people at track level, medical
emergencies) are one-off events. The model was not tuned against these test folds after
seeing this result, because that would overstate its accuracy. The calibration chart
(`reports/figures/risk_calibration.png`) shows where the worse Brier score comes from: the
classifier is overconfident in its riskiest hours, which come true less often than it predicts,
while the historical rate stays close to the diagonal.

## Game nights

**Question.** Do Leafs, Raptors and Blue Jays home games add delay at nearby subway stations?

**Design.** The unit is a station-hour, 2019 to Oct 2026, with the COVID window removed
because games without fans do not test the crowd mechanism.
* **Treated:** stations within 1 km of Scotiabank Arena or Rogers Centre (Union, King,
  St Andrew), during a game window: 2 hours before the start to 2 hours after the end of a
  *completed* home game.
* **Controls:** stations more than 5 km away. Stations in between are left out.
* **Comparison:** only the same weekday and clock hours as some game window, so a Tuesday
  7 p.m. game is compared with other Tuesday evenings.
* **Estimator:** two-way fixed effects (PanelOLS). Station effects absorb each station's
  normal level. Hourly-timestamp effects absorb anything city-wide in that hour (weather,
  system-wide incidents, the post-2021 rise). Standard errors are clustered by station.

**Assumptions.**
* *Parallel trends:* without games, treated and control stations would move together hour
  to hour. The event study checks this.
* *No spillover to controls:* stations more than 5 km away are not affected by the crowds.
* *SUTVA:* one station's treatment does not change another's outcome.

**Results** (`reports/metrics/did_results.csv`, 200 placebo draws per radius):

| Radius | Treated stations | Effect (min per station-hour) | 95% CI (station-clustered) | Placebo p | Usual level |
|---|---|---|---|---|---|
| 1 km (main) | 3 | +0.016 | −0.020 to 0.053 | 0.095 | 0.104 |
| 0.5 km | 1 (Union) | +0.060 | not reliable (1 cluster) | < 0.005 | 0.152 |
| 2 km | 8 | +0.015 | −0.003 to 0.034 | 0.010 | 0.102 |

**Plain reading.**
* **At the main 1 km radius there is no clear game-night effect.** The estimate is small
  (+0.016 minutes per station-hour) and the placebo p is 0.095.
* **At Union alone the estimate is +0.060 minutes per station-hour, about 39% above its usual
  evening level.** No placebo draw out of 200 was as large. In absolute terms that is under
  half a minute of extra delay across a 7-hour game window.
* **At 2 km the effect is similar in size to 1 km**, and the placebo p is 0.010.

Taken together: home games may add a small amount of delay at the stations closest to the
arenas, but the effect is small in minutes, and only Union shows it clearly.

**Event study** (`reports/metrics/event_study_games.csv`, `reports/figures/event_study_games.png`).
* The coefficients 4–6 hours before the start are close to zero (−0.037 to −0.018); one of the
  three has a 95% CI that excludes 0. This is roughly consistent with parallel pre-trends.
* There is no consistent rise during the game. The largest coefficient is +0.132 at four hours
  after the start, about when crowds leave, but its CI runs from −0.041 to 0.305.
* Coefficients are measured against a baseline made of the reference hour (−3) *and* every
  treated station-hour in the sample more than 6 hours before or 8 hours after a game start,
  which gets no dummy of its own. This is the standard binned set-up, but the chart's
  "reference: −3" label understates it.

**Placebo.** Every game is moved to a random non-game date with the same weekday and year,
keeping clock times, and the model is re-fitted 200 times
(`reports/metrics/placebo_draws.csv`). The p-value is the share of placebo effects at least as
large as the real one. With 1–8 treated stations, station-clustered standard errors can be far
too small (with one treated station they are meaningless), so the placebo p is the headline
significance measure.

**Limitations.**
* Few treated stations.
* No attendance data: every final game counts the same.
* Game end times are assumed to be start + 3 h.
* NBA start times would be imputed when missing (none were in this data).
* Delays are attributed to the station named in the log, which may not be where the crowd
  boards.

## Snowstorms

**Question.** Do snowstorms (10 cm or more of snowfall at Pearson) increase delays, and on
which lines most?

**Design.** Each storm day is matched to calm days (< 1 cm of snow) on the *same weekday in
the same month and year*, excluding the day after any storm. Storm days with no such control
are dropped (1 was). Per line: OLS of daily delay minutes on a storm indicator plus a
fixed effect per matched set, with standard errors clustered by matched set. The data cover
2014 to Oct 2026; the Scarborough RT is included only up to its closure on 2023-07-23.

**Results** (`reports/metrics/snow_effects.csv`):

| Line | Extra minutes per storm day | 95% CI | p | Storm days |
|---|---|---|---|---|
| YU | +97.6 | −48.1 to 243.2 | 0.19 | 31 |
| BD | +72.3 | −30.2 to 174.9 | 0.17 | 31 |
| SHP | +3.3 | −4.5 to 11.1 | 0.41 | 31 |
| SRT | +62.9 | −29.5 to 155.3 | 0.18 | 23 |

**Plain reading.**
* Every point estimate is positive, and they are large for the two main lines. But **no line
  shows a statistically clear effect**: every 95% CI includes zero.
* The reason is that storm impact is very uneven. A few storms caused very long delays,
  such as the 807–900-minute weather incidents on 2025-02-16 and the 827-minute ice/snow
  incident on 2026-01-26 (see Anomalies), while most storm days look ordinary.
* With 31 storms, that spread is too wide to pin down an average.
* Sheppard, short and mostly underground, shows almost nothing. The elevated Scarborough RT
  has a large point estimate on fewer storms.

**Limitations.**
* Snowfall is measured at Pearson, not along each line.
* "Storm" is a daily threshold, not a measure of timing or intensity.
* Pearson is the only nearby ECCC station that reports daily snowfall, so there is no
  second source to check it against.

## Anomalies

`python -m src.anomaly.detect` (`make anomaly`) works on weekly delay minutes per subway
station (Monday-start weeks, zero-filled).

**Spikes.** A week is flagged when its minutes exceed the median of the previous 26 weeks
plus 3 × MAD. The current week is never in its own baseline. The MAD is scaled by 1.4826,
so 3 means about three robust standard deviations, and floored at 5 minutes, so a quiet
station does not flag every week with any delay. Delay minutes are very heavy-tailed, so the
rule still flags 3,467 of the 48,300 station-weeks that have a baseline of at least 8 earlier
weeks (7.2%; counts in `reports/metrics/anomaly_summary.json`). The ranked list in
`reports/metrics/anomalies.csv` (top 50 by minutes above threshold) is the useful output,
not the raw count.

**Level shifts.** PELT change points (`ruptures`, rbf cost, penalty 10) on each station's
weekly series give 48 shifts in `reports/metrics/level_shifts.csv`.

**Checking the top 5 against the public record:**

| Station, week of | Minutes | What the data and public record show |
|---|---|---|
| McCowan, 2015-02-16 | 1,051 | One 999-minute "high voltage" incident on 2015-02-17 (Scarborough RT). An RT shutdown on Feb 17 was reported by [CTV News](https://toronto.ctvnews.ca/scarborough-rt-shuts-down-again-despite-recently-slowing-trains-1.2262889); the cause was not public at the time. **Match.** |
| Sheppard West, 2025-02-10 | 1,012 | A 900-minute "weather" incident on 2025-02-16, during the February 2025 storms (51 cm that week at Pearson). The TTC reported no Line 1 service between Eglinton and Bloor–Yonge on Feb 16 and network-wide residual delays ([CP24](https://cp24.com/weather/2025/02/16/live-updates-another-major-snowstorm-hits-the-gtha), [TTC](https://ttc.ca/news/2025/February/TTC-monitoring-weekend-weather)). **Match.** |
| Woodbine, 2026-01-26 | 907 | An 827-minute "ice/snow" incident on 2026-01-26, the day after Toronto's largest single-day snowfall on record. Line 2 west of Islington was suspended that morning ([CP24](https://www.cp24.com/local/toronto/2026/01/26/toronto-transit-pearson-airport-facing-disruptions-following-massive-snowfall/)). **Match.** |
| Eglinton, 2025-02-10 | 851 | An 807-minute "weather" incident on 2025-02-16, the same storm and Line 1 closure as Sheppard West. **Match.** |
| Kennedy, 2015-03-02 | 748 | A 389-minute "force majeure: weather or major event" incident on 2015-03-04. Pearson recorded 5 cm that week. **Not independently confirmed**; the delay log's own cause code is the only source found. |

The level shifts also line up with known events. The Line 1 extension to Vaughan opened on
2017-12-17, and five of its six new stations (Downsview Park, Finch West, Pioneer Village,
Highway 407, Vaughan Metropolitan Centre) get a change point in the week of 2017-12-04,
within two weeks of the opening. 25 of the 48 shifts fall in
2021–22, matching the post-COVID rise in delay minutes found in the EDA.
