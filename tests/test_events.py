"""Tests for NHL / NBA / MLB home-game ingestion (offline, real trimmed fixtures)."""

import json

import pandas as pd
import pytest

from src.ingest.events import EVENT_COLUMNS, finalize, parse_mlb, parse_nba, parse_nhl

TZ = "America/Toronto"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def nhl(sample_dir):
    return parse_nhl(load(sample_dir / "nhl_schedule_sample.json"))


@pytest.fixture
def mlb(sample_dir):
    return parse_mlb(load(sample_dir / "mlb_schedule_sample.json"))


@pytest.fixture
def nba(sample_dir):
    return parse_nba(load(sample_dir / "nba_schedule_sample.json"))


# --- league parsers ------------------------------------------------------------------


def test_nhl_home_regular_and_playoff_only(nhl):
    # fixture: 1 home preseason, 4 home regular, 2 home playoff, 3 away
    assert len(nhl) == 6
    assert set(nhl["game_type"]) == {"regular", "playoff"}
    assert (nhl["venue_raw"] == "Scotiabank Arena").all()
    assert set(nhl["team"]) == {"Maple Leafs"} and set(nhl["league"]) == {"NHL"}
    assert str(nhl["event_start"].dt.tz) == "UTC"


def test_mlb_home_regular_and_postseason_only(mlb):
    assert (mlb["game_type"].isin({"regular", "playoff"})).all()
    assert "playoff" in set(mlb["game_type"])  # 2025 postseason at Rogers Centre
    assert set(mlb["team"]) == {"Blue Jays"}
    assert not mlb["game_id"].duplicated().any()


def test_postponed_mlb_dropped(mlb, sample_dir):
    raw = load(sample_dir / "mlb_schedule_sample.json")
    postponed = {g["game_id"] for g in raw if g["status"] == "Postponed"}
    assert postponed and not postponed & set(mlb["game_id"])


def test_nba_home_regular_and_playoff_only(nba):
    # fixture: 2 Tampa (1 preseason), 4 regular at Scotiabank, 2 preseason, 1 away
    assert len(nba) == 5
    assert set(nba["game_type"]) == {"regular"}
    assert set(nba["team"]) == {"Raptors"}
    assert not nba["start_time_imputed"].any()


@pytest.mark.parametrize(
    "prefix,kept,label",
    [
        ("001", False, None),
        ("002", True, "regular"),
        ("004", True, "playoff"),
        ("005", True, "playoff"),
    ],
)
def test_nba_game_id_prefix_sets_type(prefix, kept, label):
    game = {
        "gameId": f"{prefix}2400001",
        "gameStatus": 3,
        "gameDateTimeUTC": "2025-04-20T23:00:00Z",
        "gameDateTimeEst": "2025-04-20T19:00:00Z",
        "arenaName": "Scotiabank Arena",
        "postponedStatus": "N",
        "homeTeam": {"teamTricode": "TOR"},
        "awayTeam": {"teamTricode": "BOS"},
    }
    out = parse_nba({"leagueSchedule": {"gameDates": [{"games": [game]}]}})
    assert (len(out) == 1) is kept
    if kept:
        assert out["game_type"].iloc[0] == label


def test_nba_missing_start_time_imputed_at_1930_local():
    game = {
        "gameId": "0022400002",
        "gameStatus": 1,
        "gameDateTimeUTC": "",
        "gameDateEst": "2025-01-10T00:00:00Z",
        "arenaName": "Scotiabank Arena",
        "postponedStatus": "N",
        "homeTeam": {"teamTricode": "TOR"},
        "awayTeam": {"teamTricode": "NYK"},
    }
    out = finalize(parse_nba({"leagueSchedule": {"gameDates": [{"games": [game]}]}}))
    assert out["start_time_imputed"].iloc[0]
    assert out["event_start"].iloc[0] == pd.Timestamp("2025-01-10 19:30", tz=TZ)
    assert out["status"].iloc[0] == "scheduled"


def test_nba_postponed_dropped():
    game = {
        "gameId": "0022400003",
        "gameStatus": 1,
        "gameDateTimeUTC": "2025-01-11T00:30:00Z",
        "arenaName": "Scotiabank Arena",
        "postponedStatus": "Y",
        "homeTeam": {"teamTricode": "TOR"},
        "awayTeam": {"teamTricode": "NYK"},
    }
    assert parse_nba({"leagueSchedule": {"gameDates": [{"games": [game]}]}}).empty


def test_status_final_and_scheduled(nhl, mlb, nba):
    for df in (nhl, mlb, nba):
        assert set(df["status"]) <= {"final", "scheduled"}


# --- finalize ------------------------------------------------------------------------


def test_relocated_home_games_excluded(mlb, nba):
    m, n = finalize(mlb), finalize(nba)
    assert set(m["venue"]) == {"Rogers Centre"} and set(n["venue"]) == {"Scotiabank Arena"}
    assert len(n) == 4  # 2 Tampa games and the Montreal preseason game gone
    assert len(m) == len(mlb[mlb["venue_raw"] == "Rogers Centre"])


def test_old_arena_name_kept_as_scotiabank():
    df = pd.DataFrame(
        {
            "event_start": [pd.Timestamp("2017-10-05 23:00", tz="UTC")],
            "venue_raw": ["Air Canada Centre"],
            "team": ["Maple Leafs"],
        }
    )
    assert finalize(_complete(df))["venue"].tolist() == ["Scotiabank Arena"]


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    defaults = {
        "event_end": pd.NaT,
        "league": "NHL",
        "game_type": "regular",
        "status": "final",
        "start_time_imputed": False,
        "game_id": "x",
    }
    for k, v in defaults.items():
        if k not in df.columns:
            df[k] = v
    return df


def test_default_end_and_timezone():
    df = _complete(
        pd.DataFrame(
            {
                "event_start": [pd.Timestamp("2025-01-10 00:00", tz="UTC")],
                "venue_raw": ["Scotiabank Arena"],
                "team": ["Raptors"],
            }
        )
    )
    out = finalize(df)
    assert out["event_start"].iloc[0] == pd.Timestamp("2025-01-09 19:00", tz=TZ)
    assert out["event_end"].iloc[0] - out["event_start"].iloc[0] == pd.Timedelta(hours=3)
    assert list(out.columns) == EVENT_COLUMNS


def test_finalize_dedups_team_and_start():
    start = pd.Timestamp("2025-01-10 00:00", tz="UTC")
    df = _complete(
        pd.DataFrame(
            {
                "event_start": [start, start, start],
                "venue_raw": ["Scotiabank Arena"] * 3,
                "team": ["Raptors", "Raptors", "Maple Leafs"],
            }
        )
    )
    out = finalize(df)
    assert len(out) == 2 and out["event_start"].is_monotonic_increasing


@pytest.mark.parametrize("flag", ["A", "N", "", None])
def test_nba_season_level_postponed_flags_kept(flag):
    # Real payloads use "A" (2013-18, 2021-22, 2023-24) or "N" for every game of a season.
    game = {
        "gameId": "0022100004",
        "gameStatus": 3,
        "gameStatusText": "Final",
        "gameDateTimeUTC": "2021-10-27T23:30:00Z",
        "arenaName": "Scotiabank Arena",
        "postponedStatus": flag,
        "homeTeam": {"teamTricode": "TOR"},
        "awayTeam": {"teamTricode": "BOS"},
    }
    assert len(parse_nba({"leagueSchedule": {"gameDates": [{"games": [game]}]}})) == 1


def test_nba_postponed_status_text_dropped():
    game = {
        "gameId": "0022100005",
        "gameStatus": 1,
        "gameStatusText": "PPD",
        "gameDateTimeUTC": "2021-12-20T00:30:00Z",
        "arenaName": "Scotiabank Arena",
        "postponedStatus": "N",
        "homeTeam": {"teamTricode": "TOR"},
        "awayTeam": {"teamTricode": "BOS"},
    }
    assert parse_nba({"leagueSchedule": {"gameDates": [{"games": [game]}]}}).empty


def test_cache_saved_mid_season_refetched_after_season_ends(tmp_path):
    import datetime as dt
    import json
    import os

    from src.ingest.events import _cached_json

    dest = tmp_path / "nhl_20262027.json"
    dest.write_text(json.dumps({"v": "old"}))
    saved = dt.datetime(2026, 12, 18).timestamp()
    os.utime(dest, (saved, saved))
    season_over = dt.datetime(2027, 7, 1)
    fetched = []

    def fetch():
        fetched.append(1)
        return {"v": "new"}

    # Re-run in August 2027: the file predates the end of the season -> refetch.
    got = _cached_json(dest, fetch, season_over, now=dt.datetime(2027, 8, 1))
    assert got == {"v": "new"} and fetched == [1]
    # Saved after the season ended -> cached forever.
    after = dt.datetime(2027, 8, 1).timestamp()
    os.utime(dest, (after, after))
    assert _cached_json(dest, fetch, season_over, now=dt.datetime(2030, 1, 1)) == {"v": "new"}
    assert fetched == [1]


def test_cache_mid_season_fresh_within_a_day(tmp_path):
    import datetime as dt
    import json
    import os

    from src.ingest.events import _cached_json

    dest = tmp_path / "mlb_2027.json"
    dest.write_text(json.dumps([1]))
    saved = dt.datetime(2027, 5, 1, 8).timestamp()
    os.utime(dest, (saved, saved))
    end = dt.datetime(2027, 12, 1)
    assert _cached_json(dest, lambda: [2], end, now=dt.datetime(2027, 5, 1, 20)) == [1]
    assert _cached_json(dest, lambda: [2], end, now=dt.datetime(2027, 5, 3)) == [2]


def test_cache_used_when_refresh_fails(tmp_path, caplog):
    import datetime as dt
    import json
    import os

    import pytest

    from src.ingest.events import _cached_json

    dest = tmp_path / "nba_2026-27.json"
    dest.write_text(json.dumps({"v": "cached"}))
    old = dt.datetime(2026, 12, 1).timestamp()
    os.utime(dest, (old, old))

    def blocked():
        raise ConnectionError("blocked")

    got = _cached_json(dest, blocked, dt.datetime(2027, 7, 1), now=dt.datetime(2026, 12, 20))
    assert got == {"v": "cached"}
    assert "using cached copy" in caplog.text
    with pytest.raises(ConnectionError):
        _cached_json(tmp_path / "missing.json", blocked, dt.datetime(2027, 7, 1))


def test_nba_snapshot_round_trips(nba, tmp_path):
    from src.ingest.events import read_nba_snapshot, write_nba_snapshot

    path = tmp_path / "nba.csv"
    write_nba_snapshot({"2019-20": nba}, path)
    back = read_nba_snapshot("2019-20", path)
    pd.testing.assert_frame_equal(back.reset_index(drop=True), nba.reset_index(drop=True))
    assert read_nba_snapshot("2030-31", path).empty


def test_nba_games_falls_back_to_snapshot_only_when_fetch_fails(nba, tmp_path, monkeypatch):
    from src.ingest import events

    path = tmp_path / "nba.csv"
    events.write_nba_snapshot({"2019-20": nba}, path)
    monkeypatch.setattr(events, "NBA_SNAPSHOT", path)

    def blocked(season):
        raise ConnectionError("stats.nba.com timed out")

    monkeypatch.setattr(events, "fetch_nba", blocked)
    out, live = events.nba_games("2019-20")
    assert not live and len(out) == len(nba)
    with pytest.raises(ConnectionError):
        events.nba_games("2030-31")  # not in the snapshot: fail loudly

    payload = {"leagueSchedule": {"gameDates": []}}
    monkeypatch.setattr(events, "fetch_nba", lambda season: payload)
    out, live = events.nba_games("2019-20")
    assert live and out.empty  # live data wins over the snapshot


def test_snapshot_games_already_played_count_as_final(nba, tmp_path, monkeypatch):
    from src.ingest import events

    snap = nba.copy()
    snap["status"] = "scheduled"
    snap.loc[snap.index[-1], "event_start"] = pd.Timestamp("2099-01-01", tz="UTC")
    path = tmp_path / "nba.csv"
    events.write_nba_snapshot({"2019-20": snap}, path)
    monkeypatch.setattr(events, "NBA_SNAPSHOT", path)
    monkeypatch.setattr(events, "fetch_nba", lambda s: (_ for _ in ()).throw(OSError("blocked")))
    out, _ = events.nba_games("2019-20")
    assert (out["status"].iloc[:-1] == "final").all()
    assert out["status"].iloc[-1] == "scheduled"


def test_nba_site_skipped_after_first_failure_in_a_run(tmp_path, monkeypatch):
    """stats.nba.com blocks cloud runners: after one season fails, don't wait on the rest."""
    from nba_api.stats.endpoints import scheduleleaguev2

    import config
    from src.ingest import events

    calls = []

    def blocked(season, timeout):
        calls.append(season)
        raise ConnectionError("timed out")

    monkeypatch.setattr(config, "DATA_RAW", tmp_path)
    monkeypatch.setattr(events.time, "sleep", lambda s: None)
    monkeypatch.setattr(events, "_nba_unreachable", False)
    monkeypatch.setattr(scheduleleaguev2, "ScheduleLeagueV2", blocked)
    with pytest.raises(ConnectionError):
        events.fetch_nba("2019-20")
    assert len(calls) == 3  # the first season still gets its retries
    with pytest.raises(ConnectionError):
        events.fetch_nba("2020-21")
    assert len(calls) == 3  # later seasons skip the site
