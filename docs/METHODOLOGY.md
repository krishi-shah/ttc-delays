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
