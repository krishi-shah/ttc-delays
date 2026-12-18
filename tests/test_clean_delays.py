"""Tests for delay cleaning: timestamps, minutes, codes, schema and drop logging."""

import datetime as dt
import logging
from datetime import datetime

import pandas as pd
import pytest

from src.clean.delays import (
    CLEAN_COLUMNS,
    apply_column_map,
    cast_minutes,
    clean_mode,
    load_cause_codes,
    parse_timestamp,
)

TZ = "America/Toronto"


def _raw(rows: list[dict]) -> pd.DataFrame:
    """Raw subway frame as ``read_delay_file`` returns it (lowercase headers)."""
    base = {
        "date": "2025-01-01",
        "time": "02:10",
        "day": "Wednesday",
        "station": "BATHURST STATION",
        "code": "MUSAN",
        "min delay": "5",
        "min gap": "9",
        "bound": "E",
        "line": "BD",
        "vehicle": "5227",
        "source_file": "f.csv",
        "source_sheet": None,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


@pytest.fixture
def codes_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {"code": ["MUSAN", "EUAC"], "cause_desc": ["UNSANITARY VEHICLE", "AIR CONDITIONING"]}
    )


@pytest.fixture
def raw_subway_fixture() -> pd.DataFrame:
    return _raw(
        [
            {},
            {
                "time": "17:45",
                "station": "UNION STATION",
                "min delay": "0",
                "min gap": "0",
                "vehicle": "0",
            },
            {"time": "08:00", "line": "YU/BD", "code": "EUAC", "min delay": "12", "bound": None},
            {"time": "09:00", "min delay": "abc"},
            {"time": "10:00", "line": "B/D", "code": "XXXX"},
        ]
    )


# --- timestamps -----------------------------------------------------------------


@pytest.mark.parametrize(
    "date,time",
    [
        ("2025-01-01", "02:10"),
        ("2025-01-01", "2:10"),
        ("2025-01-01", "02:10:00"),
        (datetime(2025, 1, 1), dt.time(2, 10)),
        (datetime(2025, 1, 1), 0.0902777778),  # Excel day fraction
        (datetime(2025, 1, 1), datetime(1899, 12, 30, 2, 10)),  # Excel time stored as datetime
        (datetime(2025, 1, 1, 2, 10), None),
        (pd.Timestamp("2025-01-01"), " 02:10 "),
    ],
)
def test_parse_time_variants(date, time):
    out = parse_timestamp(pd.Series([date], dtype=object), pd.Series([time], dtype=object))
    assert out.iloc[0] == pd.Timestamp("2025-01-01 02:10", tz=TZ)


def test_parse_mixed_types_in_one_column():
    dates = pd.Series([datetime(2016, 5, 1), "2025-06-01", datetime(2019, 1, 2)], dtype=object)
    times = pd.Series([dt.time(23, 59), "7:05", 0.5], dtype=object)
    out = parse_timestamp(dates, times)
    assert out.tolist() == [
        pd.Timestamp("2016-05-01 23:59", tz=TZ),
        pd.Timestamp("2025-06-01 07:05", tz=TZ),
        pd.Timestamp("2019-01-02 12:00", tz=TZ),
    ]


def test_dst_nonexistent_and_ambiguous_times():
    out = parse_timestamp(pd.Series(["2025-03-09", "2025-11-02"]), pd.Series(["02:30", "01:30"]))
    assert out.notna().all()
    assert out.iloc[0] == pd.Timestamp("2025-03-09 03:00", tz=TZ)
    assert out.iloc[1].utcoffset() == pd.Timedelta(hours=-4)


@pytest.mark.parametrize(
    "date,time",
    [("not a date", "02:10"), ("2025-01-01", "noon"), (None, "02:10"), ("2025-01-01", "25:10")],
)
def test_unparseable_becomes_nat(date, time):
    out = parse_timestamp(pd.Series([date], dtype=object), pd.Series([time], dtype=object))
    assert out.isna().all()
    assert str(out.dt.tz) == TZ


# --- minutes ---------------------------------------------------------------------


def test_cast_minutes_text_and_failures(caplog):
    caplog.set_level(logging.WARNING)
    out = cast_minutes(pd.Series(["5", " 0 ", "abc", None, "-3"], dtype=object), "min_delay")
    assert out.tolist()[:2] == [5, 0] and out.isna().sum() == 3
    assert str(out.dtype) == "Int64"
    assert "abc" in caplog.text and "-3" in caplog.text


def test_cast_minutes_accepts_excel_numbers():
    out = cast_minutes(pd.Series([5, 12.0, None], dtype=object), "min_delay")
    assert out.tolist()[:2] == [5, 12] and out.isna().sum() == 1


# --- column map ------------------------------------------------------------------


def test_unknown_header_raises():
    raw = _raw([{}]).assign(**{"mystery col": "x"})
    with pytest.raises(ValueError, match="mystery col.*f.csv"):
        apply_column_map(raw, "subway")


def test_ignored_and_unnamed_columns_dropped(caplog):
    caplog.set_level(logging.WARNING)
    raw = _raw([{}, {}]).assign(**{"_id": [1, 2], "unnamed: 10": ["stray note", None]})
    out = apply_column_map(raw, "subway")
    assert "_id" not in out.columns and "unnamed: 10" not in out.columns
    assert "1 non-empty" in caplog.text


def test_header_variants_coalesce():
    a = pd.DataFrame(
        {"report date": ["2019-01-01"], "delay": [5], "source_file": "a", "source_sheet": "x"}
    )
    b = pd.DataFrame(
        {"date": ["2020-01-01"], "min delay": [7], "source_file": "b", "source_sheet": "y"}
    )
    out = apply_column_map(pd.concat([a, b], ignore_index=True), "bus")
    assert out["date"].tolist() == ["2019-01-01", "2020-01-01"]
    assert out["min_delay"].tolist() == [5, 7]


# --- cause codes -----------------------------------------------------------------


def test_load_cause_codes_merges_old_side_by_side_xlsx_and_new_csv(tmp_path):
    old = tmp_path / "ttc-subway-delay-codes__2022-04-06.xlsx"
    layout = [
        [
            None,
            None,
            "SUB RMENU CODE",
            "CODE DESCRIPTION",
            None,
            None,
            "SRT RMENU CODE",
            "CODE DESCRIPTION",
        ],
        [None, 1, "EUAC", "Air Conditioning", None, 1, "ERAC", "Air Conditioning"],
        [None, 2, "OLDONLY", "Old Only Cause", None, 2, "ERBO", "Body"],
    ]
    pd.DataFrame(layout).to_excel(old, header=False, index=False)
    new = tmp_path / "code-descriptions__2025-04-07.csv"
    pd.DataFrame(
        {
            "_id": [1, 2],
            "CODE": [" euac ", "NEWONLY"],
            "DESCRIPTION": ["AIR CONDITIONING SYSTEM", "NEW ONLY"],
        }
    ).to_csv(new, index=False)
    codes = load_cause_codes([new, old]).set_index("code")["cause_desc"]
    assert codes["EUAC"] == "AIR CONDITIONING SYSTEM"  # newer CSV wins
    assert codes["OLDONLY"] == "OLD ONLY CAUSE"
    assert codes["ERBO"] == "BODY"  # SRT table read too
    assert codes["NEWONLY"] == "NEW ONLY"
    assert codes.index.is_unique


# --- clean_mode ------------------------------------------------------------------


def test_clean_schema_tz_and_no_negatives(raw_subway_fixture, codes_fixture):
    df, log = clean_mode("subway", raw_subway_fixture, codes_fixture)
    assert list(df.columns) == CLEAN_COLUMNS
    assert str(df["timestamp"].dt.tz) == TZ
    assert (df["min_delay"].dropna() >= 0).all()
    assert df["is_zero_delay"].sum() == (df["min_delay"] == 0).sum() == 1
    assert set(df["mode"]) == {"subway"}
    assert df["line"].tolist() == ["BD", "BD", "MULTI", "BD", "BD"]
    assert log["bad_min_delay"] == 1


def test_zero_delay_rows_kept(raw_subway_fixture, codes_fixture):
    df, _ = clean_mode("subway", raw_subway_fixture, codes_fixture)
    zero = df[df["is_zero_delay"]]
    assert len(zero) == 1 and zero["vehicle"].iloc[0] == "0"


def test_cause_desc_from_codes(raw_subway_fixture, codes_fixture):
    df, _ = clean_mode("subway", raw_subway_fixture, codes_fixture)
    desc = dict(zip(df["cause_code"], df["cause_desc"], strict=False))
    assert desc["MUSAN"] == "UNSANITARY VEHICLE" and desc["EUAC"] == "AIR CONDITIONING"
    assert pd.isna(desc["XXXX"])


def test_surface_incident_text_is_cause_desc(codes_fixture):
    raw = pd.DataFrame(
        {
            "report date": [datetime(2016, 5, 1)],
            "route": [504],
            "time": [dt.time(8, 15)],
            "day": ["Sunday"],
            "location": ["KING AND SPADINA"],
            "incident": ["Mechanical"],
            "min delay": [10],
            "min gap": [20],
            "direction": ["E/B"],
            "vehicle": [4401],
            "source_file": "s.xlsx",
            "source_sheet": "May 2016",
        }
    )
    df, _ = clean_mode("streetcar", raw, codes_fixture)
    row = df.iloc[0]
    assert row["line"] == "504" and row["cause_desc"] == "MECHANICAL" and pd.isna(row["cause_code"])
    assert row["direction"] == "E" and row["vehicle"] == "4401"


def test_drops_logged():
    raw = _raw(
        [
            {},
            {},  # exact duplicate of row 0
            {"time": "05:00"},
            {"time": "05:00", "source_sheet": "other"},  # duplicate apart from provenance
            {"date": "garbage"},  # missing timestamp
            {"time": "06:00", "vehicle": "9999"},  # same incident, different vehicle: kept
        ]
    )
    df, log = clean_mode("subway", raw, pd.DataFrame(columns=["code", "cause_desc"]))
    assert log["exact_duplicates"] == 2 and log["missing_timestamp"] == 1
    assert log["rows_in"] == 6 and log["rows_out"] == 3 == len(df)
    assert log["rows_in"] - log["exact_duplicates"] - log["missing_timestamp"] == log["rows_out"]


def test_clean_real_raw_sample(sample_dir):
    """Characterisation on 2,000 real raw rows spanning 2014 to 2026 (committed sample)."""
    raw = pd.read_csv(sample_dir / "subway_delays_sample.csv", dtype=str)
    codes = pd.DataFrame({"code": pd.Series(dtype=str), "cause_desc": pd.Series(dtype=str)})
    df, log = clean_mode("subway", raw, codes)
    assert log["rows_in"] == 2000 and log["missing_timestamp"] == 0
    assert log["bad_min_delay"] == 0
    assert df["timestamp"].dt.year.nunique() >= 12
    assert set(df["line"]) <= {"YU", "BD", "SHP", "SRT", "MULTI", "OTHER"}


def test_load_cause_codes_repairs_double_encoded_dash(tmp_path):
    # Real bytes from the portal's Code Descriptions.csv: an en dash UTF-8-encoded twice.
    p = tmp_path / "code-descriptions__2025-04-07.csv"
    p.write_bytes(
        b"_id,CODE,DESCRIPTION\r\n"
        b"1,MUFS,FIRE/SMOKE PLAN B \xc3\xa2\xc2\x80\xc2\x93 SOURCE EXTERNAL TO TTC\r\n"
        b"2,EUAC,AIR CONDITIONING\r\n"
    )
    codes = load_cause_codes([p]).set_index("code")["cause_desc"]
    assert codes["MUFS"] == "FIRE/SMOKE PLAN B - SOURCE EXTERNAL TO TTC"
    assert codes["EUAC"] == "AIR CONDITIONING"
