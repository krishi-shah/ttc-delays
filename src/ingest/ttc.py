"""Download and read TTC delay logs (subway, streetcar, bus) from Toronto Open Data.

Run: ``python -m src.ingest.ttc [--modes subway streetcar bus]``
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Literal

import pandas as pd

import config
from src.ingest.ckan import Resource, fetch_resource, list_resources

log = logging.getLogger(__name__)

Mode = Literal["subway", "streetcar", "bus"]
_DELAY_FORMATS = {"XLSX", "CSV"}


def _is_readme(r: Resource) -> bool:
    return "readme" in r.name.lower()


def _is_codes(r: Resource) -> bool:
    return "code" in r.name.lower()


def select_resources(resources: list[Resource]) -> dict[str, list[Resource]]:
    """Split a package's resources into delay files, cause-code lookups and the readme.

    Delay files are the yearly XLSX files plus the "since 2025" CSV; JSON/XML
    copies and datastore tables (download fallbacks only) are skipped.
    """
    files = [r for r in resources if not r.datastore_active and r.format.upper() in _DELAY_FORMATS]
    delays = [
        r
        for r in files
        if not _is_readme(r)
        and not _is_codes(r)
        and (r.format.upper() == "XLSX" or "since 2025" in r.name.lower())
    ]
    return {
        "delays": delays,
        "codes": [r for r in files if _is_codes(r) and not _is_readme(r)],
        "readme": [r for r in files if _is_readme(r)],
    }


def datastore_twins(resources: list[Resource]) -> dict[str, str]:
    """Map each ``<name>.csv`` resource id to the id of its datastore table ``<name>``."""
    tables = {r.name.lower(): r.id for r in resources if r.datastore_active}
    twins = {}
    for r in resources:
        name = r.name.lower()
        if name.endswith(".csv") and name.removesuffix(".csv") in tables:
            twins[r.id] = tables[name.removesuffix(".csv")]
    return twins


def fetch_mode(mode: Mode) -> dict[str, list[Path]]:
    """Download (or reuse cached) delay files, code lookups and readme for one mode."""
    resources = list_resources(config.TTC_PACKAGES[mode])
    twins = datastore_twins(resources)
    out: dict[str, list[Path]] = {}
    for key, selected in select_resources(resources).items():
        out[key] = [
            fetch_resource(r, f"ttc/{mode}", fallback_resource_id=twins.get(r.id)) for r in selected
        ]
    log.info("%s: %s", mode, {k: len(v) for k, v in out.items()})
    return out


def _normalize_header(name: object) -> str:
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def _clean_sheet(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=_normalize_header)
    empty_unnamed = [
        c
        for c in df.columns
        if c.startswith("unnamed:")
        and df[c].map(lambda v: pd.isna(v) or str(v).strip() == "").all()
    ]
    return df.drop(columns=empty_unnamed)


def read_delay_file(path: Path) -> pd.DataFrame:
    """Read one delay file as raw values with normalised (lowercase) headers.

    XLSX: every sheet, original cell types kept (``dtype=object``), so dates and
    times arrive as whatever Excel stored. CSV: all text. Adds ``source_file``
    and ``source_sheet`` (null for CSV). Fully empty ``unnamed`` columns are dropped.
    """
    if path.suffix.lower() == ".csv":
        frames = {None: pd.read_csv(path, dtype=str, encoding="utf-8-sig")}
    else:
        frames = pd.read_excel(path, sheet_name=None, dtype=object)
    parts = []
    for sheet, df in frames.items():
        df = _clean_sheet(df)
        df["source_file"] = path.name
        df["source_sheet"] = sheet
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """Fetch the delay files for the requested modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=["subway"], choices=list(config.TTC_PACKAGES))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for mode in args.modes:
        fetch_mode(mode)


if __name__ == "__main__":
    main()
