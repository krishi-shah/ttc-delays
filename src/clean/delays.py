"""Clean raw TTC delay logs into one tidy table.

Run: ``python -m src.clean.delays [--modes subway streetcar bus]``
Writes ``data/processed/delays.parquet`` and ``reports/metrics/cleaning_log.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.ingest.ttc import fetch_mode, read_delay_file

log = logging.getLogger(__name__)

# Canonical raw columns after apply_column_map (always present, NA if a file lacks one).
CANONICAL = [
    "date",
    "time",
    "day",
    "line_raw",
    "station_raw",
    "cause_code",
    "cause_desc",
    "min_delay",
    "min_gap",
    "direction",
    "vehicle",
]
# Output of clean_mode; Task 5 inserts ``station`` after ``line``.
CLEAN_COLUMNS = [
    "timestamp",
    "mode",
    "line",
    "station_raw",
    "cause_code",
    "cause_desc",
    "min_delay",
    "min_gap",
    "direction",
    "vehicle",
    "is_zero_delay",
]
_PROVENANCE = ("source_file", "source_sheet")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_INVALID = -1.0


# --- columns -----------------------------------------------------------------------


def apply_column_map(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Rename raw headers to canonical names, coalescing header variants.

    ``config.IGNORED_COLUMNS`` and ``unnamed:*`` columns are dropped (non-empty
    unnamed cells are counted in a warning). Any other unknown header raises
    ``ValueError`` naming the column and the files it came from.
    """
    mapping = config.COLUMN_MAP[mode]
    unnamed = [c for c in df.columns if c.startswith("unnamed:")]
    unknown = [
        c
        for c in df.columns
        if c not in mapping
        and c not in config.IGNORED_COLUMNS
        and c not in _PROVENANCE
        and c not in unnamed
    ]
    if unknown:
        files = sorted(
            df.loc[df[unknown].notna().any(axis=1), "source_file"].dropna().astype(str).unique()
        )
        raise ValueError(f"unmapped columns {unknown} (mode {mode}) in files {files}")
    if unnamed:
        n = int(df[unnamed].notna().sum().sum())
        if n:
            log.warning("dropped %d non-empty values in unnamed columns %s", n, unnamed)

    out = pd.DataFrame(index=df.index)
    for canon in CANONICAL:
        sources = [c for c in df.columns if mapping.get(c) == canon]
        if not sources:
            out[canon] = pd.Series(pd.NA, index=df.index, dtype=object)
            continue
        col = df[sources[0]]
        for other in sources[1:]:
            col = col.where(col.notna(), df[other])
        out[canon] = col
    for c in _PROVENANCE:
        out[c] = df[c] if c in df.columns else None
    return out


# --- timestamps --------------------------------------------------------------------


def _time_seconds(v: object) -> float:
    """Seconds after midnight; NaN if no time given, ``_INVALID`` if unparseable."""
    if v is None or v is pd.NaT:
        return math.nan
    if isinstance(v, dt.datetime):  # includes pd.Timestamp; Excel times stored as datetimes
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool):
        if math.isnan(v):
            return math.nan
        return float(round(v * 86400)) if 0 <= v < 1 else _INVALID  # Excel day fraction
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return math.nan
        m = _TIME_RE.match(s)
        if not m:
            return _INVALID
        h, mnt, sec = int(m[1]), int(m[2]), int(m[3] or 0)
        if h > 24 or mnt > 59 or sec > 59:
            return _INVALID
        return float(h * 3600 + mnt * 60 + sec)
    return _INVALID


def _parse_dates(date: pd.Series) -> pd.Series:
    """Parse a mixed object column of datetimes and strings to naive datetimes."""
    is_str = date.map(lambda v: isinstance(v, str))
    out = pd.Series(pd.NaT, index=date.index, dtype="datetime64[ns]")
    if (~is_str).any():
        out[~is_str] = pd.to_datetime(date[~is_str], errors="coerce")
    if is_str.any():
        s = date[is_str].str.strip()
        parsed = pd.to_datetime(s, errors="coerce", format="ISO8601")
        retry = parsed.isna() & s.ne("")
        if retry.any():
            parsed[retry] = pd.to_datetime(s[retry], errors="coerce", format="mixed")
        out[is_str] = parsed
    return out


def parse_timestamp(date: pd.Series, time: pd.Series) -> pd.Series:
    """Combine raw date and time cells into tz-aware ``America/Toronto`` timestamps.

    Handles ISO/date strings, Excel datetimes, ``"H:MM"``/``"HH:MM:SS"`` text,
    ``datetime.time``, Excel day fractions, and a datetime in ``date`` when
    ``time`` is empty. DST gaps shift forward; repeated hours take the first
    (daylight-time) occurrence. Unparseable values become ``NaT``.
    """
    full = _parse_dates(date)
    seconds = time.map(_time_seconds).astype(float)
    combined = full.dt.normalize() + pd.to_timedelta(seconds.clip(lower=0), unit="s")
    naive = combined.where(seconds >= 0, full.where(seconds.isna()))
    return naive.dt.tz_localize(
        config.TZ, nonexistent="shift_forward", ambiguous=np.ones(len(naive), dtype=bool)
    )


# --- values ------------------------------------------------------------------------


def cast_minutes(s: pd.Series, name: str) -> pd.Series:
    """Cast text or numeric minutes to ``Int64``; unparseable or negative become NA (logged)."""
    text = s.astype("string").str.strip()
    present = text.notna() & text.ne("")
    num = pd.to_numeric(text.where(present), errors="coerce")
    failed = present & num.isna()
    negative = num < 0
    if failed.any():
        log.warning(
            "%s: %d values not numeric, e.g. %s", name, failed.sum(), text[failed].head(5).tolist()
        )
    if negative.any():
        log.warning(
            "%s: %d negative values, e.g. %s", name, negative.sum(), text[negative].head(5).tolist()
        )
    return num.where(~negative).round().astype("Int64")


def _to_str(v: object) -> object:
    """Stringify a cell: integral floats lose ``.0``; blanks become NA."""
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return pd.NA
    if isinstance(v, float | np.floating) and float(v).is_integer():
        return str(int(v))
    s = str(v).strip()
    return s if s else pd.NA


def _as_text(s: pd.Series, upper: bool = False) -> pd.Series:
    out = s.map(_to_str).astype("string")
    return out.str.upper() if upper else out


_DIRECTION_RE = re.compile(r"^([NSEW])\s*/?\s*B?$")


def _normalize_direction(s: pd.Series) -> pd.Series:
    """``N/B``, ``NB`` and ``N`` all become ``N``; other values are kept uppercased."""
    text = _as_text(s, upper=True)
    return text.str.replace(_DIRECTION_RE, r"\1", regex=True)


def _fix_text(v: object) -> object:
    """Repair double-encoded UTF-8 (an en dash stored as "\u00e2\x80\x93"); tidy dashes/spaces."""
    if not isinstance(v, str):
        return v
    if any(ch in v for ch in "\u00e2\u00c3\u00c2"):
        try:
            v = v.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    v = v.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", v).strip()


def load_cause_codes(paths: list[Path]) -> pd.DataFrame:
    """Merge cause-code lookups into ``[code, cause_desc]`` (uppercased, one row per code).

    The old subway XLSX holds side-by-side ``... RMENU CODE | CODE DESCRIPTION``
    tables (subway and SRT); the newer ``Code Descriptions`` CSV has ``CODE,
    DESCRIPTION``. On conflict the CSV wins.
    """
    old, new = [], []
    for path in paths:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
            df.columns = [c.strip().lower() for c in df.columns]
            new.append(df.rename(columns={"description": "cause_desc"})[["code", "cause_desc"]])
        else:
            for sheet in pd.read_excel(path, sheet_name=None, header=None, dtype=object).values():
                old.extend(_side_by_side_tables(sheet))
    frames = [f for f in old + new if len(f)]
    if not frames:
        return pd.DataFrame(
            {"code": pd.Series(dtype="string"), "cause_desc": pd.Series(dtype="string")}
        )
    codes = pd.concat(frames, ignore_index=True)
    codes["code"] = _as_text(codes["code"], upper=True)
    codes["cause_desc"] = _as_text(codes["cause_desc"].map(_fix_text), upper=True)
    codes = codes.dropna(subset=["code"]).drop_duplicates("code", keep="last")
    return codes.sort_values("code").reset_index(drop=True)


def _side_by_side_tables(sheet: pd.DataFrame) -> list[pd.DataFrame]:
    """Find every ``<...> CODE`` header cell followed by a ``DESCRIPTION`` cell; read below it."""
    tables = []
    for r in range(len(sheet)):
        for c in range(sheet.shape[1] - 1):
            head, nxt = str(sheet.iat[r, c]).upper().strip(), str(sheet.iat[r, c + 1]).upper()
            if head.endswith("CODE") and "DESCRIPTION" in nxt:
                body = sheet.iloc[r + 1 :, [c, c + 1]].dropna(how="all")
                body.columns = ["code", "cause_desc"]
                tables.append(body)
    return tables


# --- pipeline ----------------------------------------------------------------------


def clean_mode(
    mode: str, raw: pd.DataFrame, codes: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalise one mode's raw rows to ``CLEAN_COLUMNS`` and return a drop log.

    Rows without a timestamp are dropped, then exact duplicates (on the cleaned
    columns, so provenance-only differences collapse). Zero-minute rows stay and
    are flagged ``is_zero_delay``.
    """
    df = apply_column_map(raw, mode)
    stats = {"rows_in": len(df)}

    min_delay = cast_minutes(df["min_delay"], "min_delay")
    min_gap = cast_minutes(df["min_gap"], "min_gap")
    for name, parsed in (("min_delay", min_delay), ("min_gap", min_gap)):
        given = _as_text(df[name]).notna()
        stats[f"bad_{name}"] = int((given & parsed.isna()).sum())

    if mode == "subway":
        line = df["line_raw"].map(config.normalize_line).astype("string")
    else:
        line = _as_text(df["line_raw"], upper=True)
    cause_code = _as_text(df["cause_code"], upper=True)
    lookup = dict(zip(codes["code"], codes["cause_desc"], strict=True))
    cause_desc = (
        cause_code.map(lookup).astype("string").fillna(_as_text(df["cause_desc"], upper=True))
    )

    out = pd.DataFrame(
        {
            "timestamp": parse_timestamp(df["date"], df["time"]),
            "mode": pd.Series(mode, index=df.index, dtype="string"),
            "line": line,
            "station_raw": _as_text(df["station_raw"], upper=True),
            "cause_code": cause_code,
            "cause_desc": cause_desc,
            "min_delay": min_delay,
            "min_gap": min_gap,
            "direction": _normalize_direction(df["direction"]),
            "vehicle": _as_text(df["vehicle"]),
        }
    )
    missing = out["timestamp"].isna()
    stats["missing_timestamp"] = int(missing.sum())
    out = out[~missing]
    before = len(out)
    out = out.drop_duplicates()
    stats["exact_duplicates"] = before - len(out)
    out["is_zero_delay"] = out["min_delay"].eq(0).fillna(False).astype(bool)
    stats["rows_out"] = len(out)
    log.info("%s: %s", mode, stats)
    return out[CLEAN_COLUMNS].reset_index(drop=True), stats


def main(argv: list[str] | None = None) -> None:
    """Clean the requested modes and write the delays table and cleaning log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=["subway"], choices=list(config.TTC_PACKAGES))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    frames, logs = [], {}
    start = pd.Timestamp(config.EDA_START_DATE, tz=config.TZ)
    for mode in args.modes:
        paths = fetch_mode(mode)
        raw = pd.concat([read_delay_file(p) for p in paths["delays"]], ignore_index=True)
        df, stats = clean_mode(mode, raw, load_cause_codes(paths["codes"]))
        early = df["timestamp"] < start
        stats["before_eda_start"] = int(early.sum())
        df = df[~early]
        stats["rows_written"] = len(df)
        stats["min_timestamp"] = str(df["timestamp"].min())
        stats["max_timestamp"] = str(df["timestamp"].max())
        frames.append(df)
        logs[mode] = stats

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.METRICS.mkdir(parents=True, exist_ok=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(config.DATA_PROCESSED / "delays.parquet", index=False)
    (config.METRICS / "cleaning_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    log.info("wrote %d rows to %s", len(out), config.DATA_PROCESSED / "delays.parquet")


if __name__ == "__main__":
    main()
