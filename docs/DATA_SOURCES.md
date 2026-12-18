# Data sources

All sources are public and free. Checked live on **2026-12-18**. Resource URLs are discovered at
runtime through the CKAN API (`config.CKAN_BASE`), not hardcoded, because the "since 2025" files are
refreshed monthly. Downloads are cached in `data/raw/` with the resource's `last_modified` date in the
filename, so a refreshed file is downloaded again and a stale one is never reused.

## City of Toronto Open Data (CKAN)

API: `https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id=<package>`

### `ttc-subway-delay-data`

Portal: https://open.toronto.ca/dataset/ttc-subway-delay-data/ · last refreshed 2026-11-23 · 19 resources

| name | format | last_modified | datastore | resource id |
|---|---|---|---|---|
| ttc-subway-delay-codes | XLSX | 2022-04-06 |  | `3900e649-f31e-4b79-9f20-4731bbfd94f7` |
| ttc-subway-delay-data-readme | XLSX | 2022-04-06 |  | `ca43ac3d-3940-4315-889b-a9375e7b8aa4` |
| ttc-subway-delay-jan-2014-april-2017 | XLSX | 2022-04-06 |  | `8ca4a6ed-5e7e-4b9d-b950-bf45e4b2fe20` |
| ttc-subway-delay-may-december-2017 | XLSX | 2022-04-06 |  | `e2ee9f63-3130-4d6a-a259-ce79c9c2f1bc` |
| ttc-subway-delay-data-2018 | XLSX | 2022-04-06 |  | `32bd0973-e83d-4df1-8219-c8c55cf34c6d` |
| ttc-subway-delay-data-2019 | XLSX | 2022-04-06 |  | `1df6aace-fa16-40e9-a0d3-416a912bfaf1` |
| ttc-subway-delay-data-2020 | XLSX | 2022-04-06 |  | `1ba66ead-cddf-453d-859d-b349d3286f02` |
| ttc-subway-delay-data-2021 | XLSX | 2022-04-06 |  | `c6e4f5eb-6ed7-4db1-944f-87406faa5a09` |
| ttc-subway-delay-data-2022 | XLSX | 2023-01-23 |  | `441143ca-8194-44ce-a954-19f8141817c7` |
| ttc-subway-delay-data-2023 | XLSX | 2024-01-18 |  | `2fbec48b-33d9-4897-a572-96c9f002d66a` |
| ttc-subway-delay-data-2024 | XLSX | 2025-01-21 |  | `2ee1a65c-da06-4ad1-bdfb-b1a57701e46a` |
| TTC Subway Delay Data since 2025 | XLSX |  | yes | `6088e14f-e46e-4f5c-9daa-dea1359ad396` |
| TTC Subway Delay Data since 2025.csv | CSV | 2026-11-23 |  | `0b6e5c52-e993-46d6-8d74-8602ee224457` |
| TTC Subway Delay Data since 2025.xml | XML | 2026-11-23 |  | `021e6a9d-d31e-436a-bea5-72461f3faa3b` |
| TTC Subway Delay Data since 2025.json | JSON | 2026-11-23 |  | `fed58a09-14bc-403f-9166-00397c7822a7` |
| Code Descriptions | XLSX |  | yes | `9e9efbb6-3a2f-4934-ac94-9150ecaeb548` |
| Code Descriptions.csv | CSV | 2025-04-07 |  | `b2d8f5e0-0997-46b5-8abd-caa685a0290b` |
| Code Descriptions.xml | XML | 2025-04-07 |  | `17c3d86c-0691-4227-b546-eda280ef6fec` |
| Code Descriptions.json | JSON | 2025-04-07 |  | `5bfef644-1bd8-4b8a-849b-95697c845cdc` |

### `ttc-streetcar-delay-data`

Portal: https://open.toronto.ca/dataset/ttc-streetcar-delay-data/ · last refreshed 2026-11-23 · 21 resources

| name | format | last_modified | datastore | resource id |
|---|---|---|---|---|
| ttc-streetcar-delay-data-readme | XLSX | 2022-04-05 |  | `0fe61851-c67b-49bc-8c27-3a89b33b43af` |
| ttc-streetcar-delay-data-2014 | XLSX | 2022-04-05 |  | `09c9096f-b1bb-47fa-b2fd-55362d8e2bbd` |
| ttc-streetcar-delay-data-2015 | XLSX | 2022-04-05 |  | `1ca48483-80b3-473b-9b0b-8c633b071054` |
| ttc-streetcar-delay-data-2016 | XLSX | 2022-04-05 |  | `62714aea-ce26-4aac-9e61-c6bb9d09fc0e` |
| ttc-streetcar-delay-data-2017 | XLSX | 2022-04-05 |  | `a6a730a7-25d1-4e77-98e7-cc14e79fd5f6` |
| ttc-streetcar-delay-data-2018 | XLSX | 2022-04-05 |  | `75bae9cb-b5ec-483e-b339-ba2d0002dd88` |
| ttc-streetcar-delay-data-2019 | XLSX | 2022-04-05 |  | `437a5889-2bc9-4bd3-9561-0ae4a9722655` |
| ttc-streetcar-delay-data-2020\t | XLSX | 2022-04-12 |  | `71b8b735-8a89-45a9-afb0-3edc38b2fad9` |
| ttc-streetcar-delay-data-2021 | XLSX | 2022-04-06 |  | `ecc4f0a8-25e6-40d8-ae70-8006e38c4f9a` |
| ttc-streetcar-delay-data-2020 | XLSX | 2022-04-05 |  | `082d481b-f94f-4dee-9a5f-08eb9784053e` |
| ttc-streetcar-delay-data-2022 | XLSX | 2023-01-23 |  | `28547222-35fe-48b6-ac4b-ccc67d286393` |
| ttc-streetcar-delay-data-2023 | XLSX | 2024-01-18 |  | `472d838d-e41a-4616-a11b-585d26d59777` |
| ttc-streetcar-delay-data-2024 | XLSX | 2025-01-21 |  | `5f527714-2284-437b-958b-c02b6f21eb9d` |
| TTC Streetcar Delay Data since 2025 | XLSX |  | yes | `7d545629-745c-4fbf-a348-76692bb2772d` |
| TTC Streetcar Delay Data since 2025.csv | CSV | 2026-11-23 |  | `cf2fdd12-6f0e-4644-aae7-0bbfc31df031` |
| TTC Streetcar Delay Data since 2025.xml | XML | 2026-11-23 |  | `e0e35789-0ac4-4042-9c5b-d1cd9f7e180e` |
| TTC Streetcar Delay Data since 2025.json | JSON | 2026-11-23 |  | `6f3c2a92-a348-41e4-b31c-15dcb14d50bf` |
| Code Descriptions | XLSX |  | yes | `b1fc714c-c533-424c-8ce4-4994e9c6fb1d` |
| Code Descriptions.csv | CSV | 2025-04-07 |  | `06d13be4-a8b7-4365-ac68-2169de8e0630` |
| Code Descriptions.xml | XML | 2025-04-07 |  | `b52ce141-2d85-40b0-9eb8-d197619aa5ff` |
| Code Descriptions.json | JSON | 2025-04-07 |  | `4f2f6528-3c3b-4dd8-91c4-b71fba78f457` |

### `ttc-bus-delay-data`

Portal: https://open.toronto.ca/dataset/ttc-bus-delay-data/ · last refreshed 2026-11-23 · 20 resources

| name | format | last_modified | datastore | resource id |
|---|---|---|---|---|
| ttc-bus-delay-data-readme | XLSX | 2022-04-05 |  | `71bb1283-7388-4d23-aa4e-0f393a80abce` |
| ttc-bus-delay-data-2014 | XLSX | 2022-04-05 |  | `97b66e92-3587-4436-bd2b-bf12bc0cf683` |
| ttc-bus-delay-data-2015 | XLSX | 2022-04-05 |  | `8244e87c-e1fe-49d0-82d0-7facc3a07a7c` |
| ttc-bus-delay-data-2016 | XLSX | 2022-04-05 |  | `f01fd30e-c0f0-440e-a26a-fc35c4035710` |
| ttc-bus-delay-data-2017 | XLSX | 2022-04-05 |  | `f500350d-1fe0-40da-9da7-aeeba7af1f9f` |
| ttc-bus-delay-data-2018 | XLSX | 2022-04-05 |  | `99c5d4de-a959-4afc-9299-3699a2c193b9` |
| ttc-bus-delay-data-2019 | XLSX | 2022-04-05 |  | `b44b34c5-8dca-4e56-a70d-7d6666e02d3f` |
| ttc-bus-delay-data-2020 | XLSX | 2022-04-05 |  | `e5f6e6cb-2b9f-4436-aab7-283e9460bc8f` |
| ttc-bus-delay-data-2021 | XLSX | 2022-04-06 |  | `94c11eb2-1465-47a2-b321-61f1e258f5a3` |
| ttc-bus-delay-data-2022 | XLSX | 2023-01-23 |  | `3b3c2673-5231-4aac-8b6a-dc558dce588c` |
| ttc-bus-delay-data-2023 | XLSX | 2024-01-18 |  | `10802a64-9ac0-4f2e-9538-04800a399d1e` |
| ttc-bus-delay-data-2024 | XLSX | 2025-01-21 |  | `7823b829-9952-4e4c-ac8f-0fe2ef53901c` |
| TTC Bus Delay Data since 2025 | XLSX |  | yes | `c3451ac9-c04a-4645-bd80-0e2a3b7d7199` |
| TTC Bus Delay Data since 2025.csv | CSV | 2026-11-23 |  | `b5725365-9252-4bfe-b6f4-cda7ddf74341` |
| TTC Bus Delay Data since 2025.xml | XML | 2026-11-23 |  | `7124b998-bcaa-49a1-91d9-ee4e7137704f` |
| TTC Bus Delay Data since 2025.json | JSON | 2026-11-23 |  | `69a35f47-9f24-4080-8d52-708b040e6300` |
| Code Descriptions | XLSX |  | yes | `816f2214-97e2-4c4b-820e-24b425ed08e0` |
| Code Descriptions.csv | CSV | 2025-04-07 |  | `874ae66c-9f6f-443f-91e0-1d37d416e0d8` |
| Code Descriptions.xml | XML | 2025-04-07 |  | `efecb2d3-018f-49c9-887c-2d83d7c8f3c3` |
| Code Descriptions.json | JSON | 2025-04-07 |  | `1fd9edd5-fc3a-4c1d-b524-95efcdc8eb8a` |

### `ttc-routes-and-schedules`

Portal: https://open.toronto.ca/dataset/ttc-routes-and-schedules/ · last refreshed 2026-12-11 · 1 resources

| name | format | last_modified | datastore | resource id |
|---|---|---|---|---|
| TTC Routes and Schedules Data | ZIP | 2026-12-11 |  | `cfb6b2b8-6191-41e3-bda1-b175c51148cb` |

### Notes vs. the project brief (§3.1, §3.4)

* All four packages matched the brief on 2026-12-18; no config changes needed.
* Each "since 2025" table and "Code Descriptions" exists both as a CKAN datastore resource (URL is
  `.../datastore/dump/<id>`, no `last_modified`) and as CSV/JSON/XML files. The pipeline downloads the CSV;
  the datastore dump / `datastore_search` is the fallback if a download is refused.
* Streetcar has two 2020 resources: `ttc-streetcar-delay-data-2020\t` (trailing tab, file
  `ttc-streetcar-delay-data-202009.xlsx`) and `ttc-streetcar-delay-data-2020`. Names are stripped on load
  and rows are deduplicated after cleaning.
* Bus and streetcar code lookups exist only as "Code Descriptions" (no older codes XLSX); subway has both
  `ttc-subway-delay-codes` (XLSX) and "Code Descriptions".

### Delay file contents (checked 2026-12-18)

Raw rows read (all sheets, before cleaning): subway 273,049 (10 files), streetcar 180,937 (13 files),
bus 820,169 (12 files). Subway "since 2025" CSV: 50,682 rows, 2025-01-01 to 2026-10-31 (matches the brief).

**Header variants** (mapped in `config.COLUMN_MAP`; `_id` and `Incident ID` ignored via `config.IGNORED_COLUMNS`):

* Subway: one layout in every file, `Date, Time, Day, Station, Code, Min Delay, Min Gap, Bound, Line, Vehicle`;
  the CSV adds CKAN's `_id`.
* Streetcar and bus 2014 to 2019: `Report Date, Route, Time, Day, Location, Incident, Min Delay, Min Gap, Direction, Vehicle`.
  Some 2019 sheets use `Delay`/`Gap`, and April 2019 adds `Incident ID` (a numeric category id). One 2018 bus sheet has
  ` Min Delay` with a leading space.
* Streetcar and bus 2020 to 2024: `Date` replaces `Report Date`; streetcar (and two 2021 bus sheets) use `Line` and `Bound`.
* All modes since 2025: `Date, Line, Time, Day, Station, Code, Min Delay, Min Gap, Bound, Vehicle`.
* Older surface files have no cause code: `Incident` holds a category description (e.g. "Mechanical"), so it maps to
  `cause_desc` and `cause_code` is null for those years.
* One stray note ("eglinton east expr") sits in an unnamed column on one row of the bus Dec 2021 sheet; it is dropped.

**Subway `Line` values, since-2025 file** (raw counts): YU 25,688; BD 22,098; SHP 2,000; YU/BD 494; blank 202;
YUS/BD 117; YUS 13; YU/BD/SHP 11; SRT 7; plus about 40 one-off spellings (`LINE 2 - BLOOR DANFORT`, `LINE1/2`,
`YU & BD`, bus routes logged by mistake such as `95 YORK MILLS`, `TRANSIT CONTROL`, `999`). After `config.normalize_line`:
YU 25,702; BD 22,101; SHP 2,000; MULTI 653; OTHER 219; SRT 7.
Lines 5 (Eglinton, `EC`, 2 rows) and 6 (Finch West, 1 combined row) are effectively absent from this package, so no
new forecast lines are added.

### GTFS and station matching (checked 2026-12-18)

`opendata_ttc_schedules.zip` (refreshed 2026-12-11) holds the usual GTFS files. Subway stops are identified by
route type, not by name: a stop is a subway stop if any trip on a `route_type = 1` route (Lines 1, 2, 4) visits it.
That gives 148 platforms, grouped into 70 stations. Name-based filtering would not work: many bus stops are named
"<street> - UNION STATION", and Lines 5 and 6 (route type 0) have their own "... STATION ... PLATFORM" stops.

Naming quirks handled in `src/clean/stations.py`:

* Bloor-Yonge is "Bloor" on the Line 1 platforms and "Yonge" on the Line 2 platforms; both map to `BLOOR YONGE`.
* Renamed stations: Dundas is now `TMU`, Eglinton West is now `CEDARVALE`, Downsview is now `SHEPPARD WEST`.
  The delay logs mostly use the old names, so aliases map old to new.
* Line 3 (Scarborough RT) closed in July 2023 and is not in current GTFS. Its five stations (Lawrence East,
  Ellesmere, Midland, Scarborough Centre, McCowan) use hand-entered approximate coordinates (`SRT_STATIONS`,
  `source = manual` in `stations.parquet`). Kennedy comes from GTFS.

Matching result for 2014 to 2026 subway delays (`reports/metrics/station_coverage.json`): **98.39% of delay minutes**
mapped to one of 75 stations (target 95%). Of 2,245 distinct raw names, 1,007 stay unmatched. By minutes, they are
mostly yards, hostlers and carhouses, whole-line entries ("BLOOR DANFORTH SUBWAY", "SRT LINE", "LINE 1") and
multi-station descriptions ("ST CLAIR & BLOOR"). These are not single stations, so no alias is forced.
All 33 fuzzy matches (`fuzz.ratio` at least 90) were checked by hand and are correct typo fixes. The full table
is in `reports/station_map.csv`. Segments written "A TO B" are assigned to station A.

Venue proximity: only Union (0.27 km), King (0.62 km) and St Andrew (0.65 km) are within 1 km of a venue, and only
Union is within 0.5 km. 47 stations are more than 5 km away.

## Weather: Environment and Climate Change Canada (checked 2026-12-18)

**Source change.** The bulk CSV URL in the project brief
(`climate.weather.gc.ca/climate_data/bulk_data_e.html?...`) now answers `302 Found` with a redirect to the
historical-data search page, so it can no longer be scripted. The pipeline uses the official **OGC API** named in
the brief as the alternative: `https://api.weather.gc.ca/collections/climate-hourly/items` and
`.../climate-daily/items`, filtered by `CLIMATE_IDENTIFIER` and `datetime`, paged with `limit=10000` and `offset`
(`config.WEATHER_API`).

Stations (from the `climate-stations` collection; all have hourly and daily data through 2026-12-16):

| station | ECCC station id | climate id | role |
|---|---|---|---|
| Toronto City (downtown, 43.67 N, 79.40 W) | 31688 | 6158355 | primary |
| Billy Bishop Toronto City Airport | 48549 | 6158359 | fallback 1 |
| Toronto Pearson Intl | 51459 | 6158731 | fallback 2 |

* Gaps are filled column by column in that order (`src/ingest/weather.py::fill_gaps`). `source_station` records
  which station supplied the temperature (hourly) or the snowfall (daily). Shares are in
  `reports/metrics/weather_coverage.json`.
* Toronto City is automated. It reports temperature, precipitation and snow on the ground, but not wind,
  visibility or snowfall. Those come from Billy Bishop, then Pearson.
* **Snowfall:** for winter days 2014 to 2026, Toronto City and Billy Bishop report `TOTAL_SNOW` 0% of the time and
  Pearson about 99%. So `total_snow_cm`, and with it `snowstorm_day` (at least `config.SNOWSTORM_CM` = 10 cm),
  comes from Pearson. Pearson recorded 32 such days from 2014 to 2026. Pearson is about 20 km northwest of
  downtown, so a storm may be heavier or lighter downtown.
* **Time zone:** hourly records carry `UTC_DATE` and `LOCAL_DATE`. `LOCAL_DATE` is Local Standard Time (UTC-5 all
  year, no daylight saving). Timestamps are built from `UTC_DATE` and converted to `America/Toronto`; if
  `UTC_DATE` is missing, `LOCAL_DATE` is read as fixed UTC-5. Snow on the ground is daily only and lives in
  `weather_daily.parquet`.
* Raw API records are cached per station-year in `data/raw/weather/`. A year saved before it ended is
  re-downloaded once it is over a day old, so the current year never stays partial.

## Sports schedules (checked 2026-12-18)

| team | source | notes |
|---|---|---|
| Maple Leafs (NHL) | `https://api-web.nhle.com/v1/club-schedule-season/TOR/<season>` | `gameType` 2 = regular, 3 = playoffs; preseason (1) dropped; `gameScheduleState != OK` dropped |
| Raptors (NBA) | `nba_api` `ScheduleLeagueV2(season="2024-25")` | `gameId` prefix 002 = regular, 004 = playoffs, 005 = play-in; 001 preseason dropped |
| Blue Jays (MLB) | `MLB-StatsAPI` `statsapi.schedule(team=141, ...)` | `game_type` R = regular, F/D/L/W = postseason; spring training and exhibitions dropped; postponed, cancelled and suspended dropped |

All three sources give exact UTC start times for every season since 2013-14, so no start time is imputed
(`start_time_imputed` stays available for future gaps). The end time is start + 3 h (`config.EVENT_DEFAULT_HOURS`),
since no source gives one. Raw responses are cached in `data/raw/events/`; ongoing seasons refresh daily.

**Filtering by venue, not by home team** (`reports/metrics/events_summary.csv`). "Home" games played elsewhere
are dropped because they bring no crowd to the arenas:

* Raptors 2019-20: 10 games in the Orlando bubble. Raptors 2020-21: all 36 home games in Tampa (Amalie Arena).
* Blue Jays 2020: 31 home games in Buffalo (Sahlen Field) and other parks. Blue Jays 2021: 45 home games in
  Dunedin and Buffalo before returning to Rogers Centre on 2021-07-30.
* Maple Leafs 2016-17: the outdoor Centennial Classic at Exhibition Stadium.
* "Air Canada Centre" (the arena's name until July 2018) maps to Scotiabank Arena.

NBA `postponedStatus` is not a postponement flag: it is `A` for every game in some seasons (2013-14 to 2017-18,
2021-22, 2023-24) and `N` in the others. A game counts as postponed only if it is `P`/`Y` or its status text says
PPD, Postponed or Cancelled.

`stats.nba.com` refuses connections from cloud servers, including GitHub's Actions runners. The parsed
Raptors home games are therefore also committed as `data/reference/nba_raptors_home_games.csv` (558 games,
2013-14 to 2026-27, rewritten by every local run that reaches the API). The monthly refresh uses this copy only
when the live fetch fails. A season's full schedule is published in advance, so the copy covers the season in
progress. When the copy is used, its games dated before today count as played (`final`). A game postponed after
the last local run would be missed until the next one.

Result: 2,075 home games at the two venues from 2014-01-04 to 2027-04-07: Blue Jays 950, Maple Leafs 567,
Raptors 558. Of these, 50 are future games with `status = scheduled` (a schedule is known in advance, so
forecasts may use it; the causal analysis uses only `final` games). Games in 2020-21 (Leafs, the remaining
Raptors bubble season) were played without fans; the COVID-period decision is made in Phase 2.
