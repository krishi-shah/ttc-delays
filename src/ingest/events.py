"""Home games of the Maple Leafs (NHL), Raptors (NBA) and Blue Jays (MLB) at their Toronto venues.

Run: ``python -m src.ingest.events``
Writes ``data/processed/events.parquet`` and ``reports/metrics/events_summary.csv``.

Games are filtered by **venue**, not only by home team: "home" games played
elsewhere (Blue Jays 2020-21 in Buffalo/Dunedin, Raptors 2020-21 in Tampa, the
2020 NBA bubble, neutral-site preseason games) put no fans near the arenas.
Scheduled future games are kept with ``status = "scheduled"`` because a game
schedule is known in advance; postponed and cancelled games are dropped.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

import config
from src.io_utils import USER_AGENT

log = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "event_start",
    "event_end",
    "venue",
    "team",
    "league",
    "game_type",
    "status",
    "start_time_imputed",
    "game_id",
]
# Upper-cased API venue strings -> config.VENUES keys. Anything else is dropped.
VENUE_ALIASES: dict[str, str] = {
    "SCOTIABANK ARENA": "Scotiabank Arena",
    "AIR CANADA CENTRE": "Scotiabank Arena",  # name until July 2018
    "ROGERS CENTRE": "Rogers Centre",
}
NHL_URL = "https://api-web.nhle.com/v1/club-schedule-season/TOR/{season}"
BLUE_JAYS_ID = 141
NBA_IMPUTED_START = dt.time(19, 30)
# Parsed Raptors home games, committed to the repo. stats.nba.com refuses connections from
# cloud servers such as GitHub's runners, so the monthly refresh falls back to this copy when the
# live fetch fails. Each local run with a working connection rewrites it. A season's full
# schedule is published in advance, so the copy covers the season in progress too.
NBA_SNAPSHOT = config.ROOT / "data" / "reference" / "nba_raptors_home_games.csv"

_NHL_TYPES = {2: "regular", 3: "playoff"}
_MLB_TYPES = {"R": "regular", "F": "playoff", "D": "playoff", "L": "playoff", "W": "playoff"}
_MLB_FINAL = {"Final", "Game Over", "Completed Early"}
_MLB_DROP_PREFIXES = ("Postponed", "Cancelled", "Suspended")
_NBA_TYPES = {"002": "regular", "004": "playoff", "005": "playoff"}  # 005 = play-in


def _frame(rows: list[dict]) -> pd.DataFrame:
    cols = [c for c in EVENT_COLUMNS if c != "venue"] + ["venue_raw"]
    df = pd.DataFrame(rows, columns=cols)
    df["event_start"] = pd.to_datetime(df["event_start"], utc=True)
    df["event_end"] = pd.to_datetime(df["event_end"], utc=True)
    df["start_time_imputed"] = df["start_time_imputed"].astype(bool)
    return df


# --- parsers -------------------------------------------------------------------------


def parse_nhl(payload: dict) -> pd.DataFrame:
    """Leafs home regular-season and playoff games from a ``club-schedule-season`` payload."""
    rows = []
    for g in payload.get("games", []):
        if g["homeTeam"]["abbrev"] != "TOR" or g["gameType"] not in _NHL_TYPES:
            continue
        if g.get("gameScheduleState", "OK") != "OK":  # postponed / cancelled
            continue
        rows.append(
            {
                "event_start": g["startTimeUTC"],
                "event_end": None,
                "venue_raw": g["venue"]["default"],
                "team": "Maple Leafs",
                "league": "NHL",
                "game_type": _NHL_TYPES[g["gameType"]],
                "status": "final" if g.get("gameState") in {"OFF", "FINAL"} else "scheduled",
                "start_time_imputed": False,
                "game_id": str(g["id"]),
            }
        )
    return _frame(rows)


def parse_mlb(games: list[dict]) -> pd.DataFrame:
    """Blue Jays home regular-season and postseason games from ``statsapi.schedule`` output."""
    rows = []
    for g in games:
        if g["home_id"] != BLUE_JAYS_ID or g["game_type"] not in _MLB_TYPES:
            continue
        status = g["status"]
        if status.startswith(_MLB_DROP_PREFIXES):
            continue
        rows.append(
            {
                "event_start": g["game_datetime"],
                "event_end": None,
                "venue_raw": g["venue_name"],
                "team": "Blue Jays",
                "league": "MLB",
                "game_type": _MLB_TYPES[g["game_type"]],
                "status": "final" if status in _MLB_FINAL else "scheduled",
                "start_time_imputed": False,
                "game_id": str(g["game_id"]),
            }
        )
    return _frame(rows)


def _nba_start(g: dict) -> tuple[pd.Timestamp, bool]:
    if g.get("gameDateTimeUTC"):
        return pd.Timestamp(g["gameDateTimeUTC"]), False
    day = pd.Timestamp(g.get("gameDateEst") or g.get("gameDateTimeEst")).date()
    local = pd.Timestamp(dt.datetime.combine(day, NBA_IMPUTED_START), tz=config.TZ)
    return local.tz_convert("UTC"), True


def _nba_postponed(g: dict) -> bool:
    """True for a postponed/cancelled game.

    ``postponedStatus`` is "A" or "N" for every game of a season in the real
    payloads (a season-level code, not a postponement), so only "P"/"Y" or a
    "PPD"/"Postponed"/"Cancelled" status text count.
    """
    if (g.get("postponedStatus") or "").strip().upper() in {"P", "Y"}:
        return True
    text = (g.get("gameStatusText") or "").strip().upper()
    return text.startswith(("PPD", "POSTPONED", "CANCELLED", "CNCL"))


def parse_nba(payload: dict) -> pd.DataFrame:
    """Raptors home regular-season, play-in and playoff games from ``ScheduleLeagueV2``."""
    rows = []
    for day in payload["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            kind = _NBA_TYPES.get(str(g["gameId"])[:3])
            if g["homeTeam"]["teamTricode"] != "TOR" or kind is None:
                continue
            if _nba_postponed(g):
                continue
            start, imputed = _nba_start(g)
            rows.append(
                {
                    "event_start": start,
                    "event_end": None,
                    "venue_raw": g["arenaName"],
                    "team": "Raptors",
                    "league": "NBA",
                    "game_type": kind,
                    "status": "final" if g["gameStatus"] == 3 else "scheduled",
                    "start_time_imputed": imputed,
                    "game_id": str(g["gameId"]),
                }
            )
    return _frame(rows)


# --- finalize ------------------------------------------------------------------------


def map_venue(venue_raw: pd.Series) -> pd.Series:
    """Map raw venue names to ``config.VENUES`` keys; unknown venues become NA."""
    return venue_raw.astype("string").str.strip().str.upper().map(VENUE_ALIASES)


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Keep games at the two venues, convert to Toronto time, default the end, dedup and sort."""
    out = df.copy()
    out["venue"] = map_venue(out["venue_raw"])
    out = out[out["venue"].notna()]
    out["event_start"] = out["event_start"].dt.tz_convert(config.TZ)
    default_end = out["event_start"] + pd.Timedelta(hours=config.EVENT_DEFAULT_HOURS)
    end = out["event_end"]
    end = end.dt.tz_convert(config.TZ) if end.notna().any() else default_end
    out["event_end"] = end.where(end.notna(), default_end)
    out = out.drop_duplicates(["team", "event_start"])
    out = out.sort_values(["event_start", "team"]).reset_index(drop=True)
    out["venue"] = out["venue"].astype(str)
    return out[EVENT_COLUMNS]


# --- fetching ------------------------------------------------------------------------


def _cached_json(
    dest: Path,
    fetch: Callable[[], object],
    complete_after: dt.datetime,
    now: dt.datetime | None = None,
) -> object:
    """Return cached JSON unless it is missing, or was saved before the season was complete
    (``complete_after``) and is over a day old. A file saved mid-season is therefore refreshed
    once more after the season ends, so late games and playoffs are never frozen as scheduled.
    If a refresh fails and a cached copy exists, the cached copy is used (with a warning)."""
    if dest.exists():
        now = now or dt.datetime.now()
        saved = dt.datetime.fromtimestamp(dest.stat().st_mtime)
        if saved >= complete_after or now - saved < dt.timedelta(days=1):
            return json.loads(dest.read_text(encoding="utf-8"))
    try:
        payload = fetch()
    except Exception as exc:  # network / API errors: fall back to the last good copy
        if not dest.exists():
            raise
        log.warning("refresh of %s failed (%s); using cached copy", dest.name, exc)
        return json.loads(dest.read_text(encoding="utf-8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_text(json.dumps(payload, default=str), encoding="utf-8")
    part.replace(dest)
    return payload


def _season_end_year(today: dt.date) -> int:
    """End year of the NHL/NBA season running on ``today`` (seasons roll over on July 1)."""
    return today.year + 1 if today.month >= 7 else today.year


def fetch_nhl(season: str) -> dict:
    """Leafs schedule for a season id such as ``20242025`` (cached)."""

    def get() -> dict:
        resp = requests.get(
            NHL_URL.format(season=season), headers={"User-Agent": USER_AGENT}, timeout=60
        )
        resp.raise_for_status()
        return resp.json()

    complete = dt.datetime(int(season[4:]), 7, 1)
    return _cached_json(config.DATA_RAW / "events" / f"nhl_{season}.json", get, complete)


def fetch_mlb(year: int) -> list[dict]:
    """Blue Jays games in a calendar year via ``statsapi.schedule`` (cached)."""
    import statsapi

    def get() -> list[dict]:
        return statsapi.schedule(
            team=BLUE_JAYS_ID, start_date=f"{year}-01-01", end_date=f"{year}-12-31"
        )

    complete = dt.datetime(year, 12, 1)  # World Series ends by early November
    return _cached_json(config.DATA_RAW / "events" / f"mlb_{year}.json", get, complete)


# Set once stats.nba.com has failed every retry in this run; later seasons then skip the site
# and go straight to the cache or the snapshot instead of waiting minutes per season.
_nba_unreachable = False


def fetch_nba(season: str, retries: int = 3) -> dict:
    """League schedule for a season such as ``2024-25`` via ``nba_api`` (cached, with retries)."""
    from nba_api.stats.endpoints import scheduleleaguev2

    def get() -> dict:
        global _nba_unreachable
        if _nba_unreachable:
            raise ConnectionError("stats.nba.com unreachable earlier in this run; not retried")
        for attempt in range(retries):
            try:
                return scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=60).get_dict()
            except Exception as exc:  # nba_api raises plain requests/JSON errors
                if attempt == retries - 1:
                    _nba_unreachable = True
                    raise
                wait = 2 ** (attempt + 1)
                log.warning("nba_api %s failed (%s); retrying in %ss", season, exc, wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")

    complete = dt.datetime(2000 + int(season[-2:]), 7, 1)
    return _cached_json(config.DATA_RAW / "events" / f"nba_{season}.json", get, complete)


def write_nba_snapshot(seasons: dict[str, pd.DataFrame], path: Path | None = None) -> None:
    """Save parsed NBA games per season (``parse_nba`` output) as one CSV."""
    path = path or NBA_SNAPSHOT
    frames = [df.assign(season=season) for season, df in seasons.items() if not df.empty]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def read_nba_snapshot(season: str, path: Path | None = None) -> pd.DataFrame:
    """The snapshot rows for one season, in ``parse_nba``'s format (empty if absent)."""
    snap = pd.read_csv(path or NBA_SNAPSHOT, dtype={"game_id": str})
    rows = snap[snap["season"] == season].drop(columns="season")
    return _frame(rows.to_dict("records"))


def nba_games(season: str) -> tuple[pd.DataFrame, bool]:
    """Raptors home games for a season, and whether they came from the live source.

    Falls back to the committed snapshot only when the live fetch fails; a season the
    snapshot does not have re-raises the original error."""
    try:
        return parse_nba(fetch_nba(season)), True
    except Exception as exc:
        rows = read_nba_snapshot(season) if NBA_SNAPSHOT.exists() else pd.DataFrame()
        if rows.empty:
            raise
        log.warning("NBA %s unavailable (%s); using the committed snapshot", season, exc)
        # games scheduled when the snapshot was taken and now in the past have been played
        played = rows["event_start"] < pd.Timestamp.now(tz="UTC")
        rows.loc[played, "status"] = "final"
        return rows, False


# --- pipeline ------------------------------------------------------------------------


def _seasons(first_year: int, today: dt.date) -> list[int]:
    """Season start years from ``first_year - 1`` (covers January of ``first_year``) to now."""
    return list(range(first_year - 1, _season_end_year(today)))


def main() -> None:
    """Fetch and combine all three teams' home games since the EDA start date."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    today = dt.date.today()
    first = pd.Timestamp(config.EDA_START_DATE).year
    parsed: list[tuple[str, pd.DataFrame]] = []
    nba: dict[str, pd.DataFrame] = {}
    all_live = True
    for y in _seasons(first, today):
        season = f"{y}-{(y + 1) % 100:02d}"
        parsed.append((season, parse_nhl(fetch_nhl(f"{y}{y + 1}"))))
        nba[season], live = nba_games(season)
        all_live &= live
        parsed.append((season, nba[season]))
    if all_live:
        write_nba_snapshot(nba)
    for y in range(first, today.year + 1):
        parsed.append((str(y), parse_mlb(fetch_mlb(y))))

    summary = []
    for season, df in parsed:
        if df.empty:
            continue
        venue = map_venue(df["venue_raw"])
        for team, g in df.groupby("team"):
            v = venue[g.index]
            summary.append(
                {
                    "league": g["league"].iloc[0],
                    "team": team,
                    "season": season,
                    "home_games": len(g),
                    "kept": int(v.notna().sum()),
                    "dropped_other_venue": int(v.isna().sum()),
                    "other_venues": "; ".join(sorted(set(g.loc[v.isna(), "venue_raw"]))),
                    "final": int((g["status"] == "final").sum()),
                    "scheduled": int((g["status"] == "scheduled").sum()),
                    "imputed_start": int(g["start_time_imputed"].sum()),
                }
            )
    events = finalize(pd.concat([df for _, df in parsed if not df.empty], ignore_index=True))
    events = events[events["event_start"] >= pd.Timestamp(config.EDA_START_DATE, tz=config.TZ)]

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    events.to_parquet(config.DATA_PROCESSED / "events.parquet", index=False)
    config.METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(config.METRICS / "events_summary.csv", index=False)
    log.info("events: %d home games at Toronto venues", len(events))


if __name__ == "__main__":
    main()
