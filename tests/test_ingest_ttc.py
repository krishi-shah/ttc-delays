"""Tests for TTC delay file selection, fetching and reading (offline)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ingest import ckan, ttc
from src.ingest.ckan import Resource
from src.ingest.ttc import datastore_twins, read_delay_file, select_resources


@pytest.fixture
def subway_resources(monkeypatch, sample_dir) -> list[Resource]:
    payload = json.loads((sample_dir / "ckan_subway_package.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ckan, "package_show", lambda _id: payload["result"])
    return ckan.list_resources("ttc-subway-delay-data")


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-01", "2025-01-02"],
            "Time": ["02:10", "05:30", "17:45"],
            "Station": ["BATHURST STATION", "KIPLING STATION", "UNION STATION"],
            "Min Delay": ["5", "0", "12"],
        }
    )


def test_select_resources_keeps_csv_drops_json_xml(subway_resources):
    sel = select_resources(subway_resources)
    fmts = {r.format.upper() for r in sel["delays"]}
    assert fmts <= {"XLSX", "CSV"}
    assert len([r for r in sel["delays"] if "2025" in r.name]) == 1
    assert not any(r.datastore_active for r in sel["delays"])
    assert len(sel["delays"]) == 10  # 9 yearly/period XLSX + since-2025 CSV
    assert {r.name for r in sel["codes"]} == {"ttc-subway-delay-codes", "Code Descriptions.csv"}
    assert [r.name for r in sel["readme"]] == ["ttc-subway-delay-data-readme"]


def test_datastore_twins_pairs_csv_with_datastore_table(subway_resources):
    twins = datastore_twins(subway_resources)
    csv = next(r for r in subway_resources if r.name == "TTC Subway Delay Data since 2025.csv")
    assert twins[csv.id] == "6088e14f-e46e-4f5c-9daa-dea1359ad396"


def test_fetch_mode_passes_fallback_and_groups_paths(monkeypatch, subway_resources, tmp_path):
    monkeypatch.setattr(ttc, "list_resources", lambda _pkg: subway_resources)
    calls = []

    def fake_fetch(res, subdir, *, fallback_resource_id=None, session=None):
        calls.append((res.name, subdir, fallback_resource_id))
        return tmp_path / f"{res.id}.bin"

    monkeypatch.setattr(ttc, "fetch_resource", fake_fetch)
    out = ttc.fetch_mode("subway")
    assert set(out) == {"delays", "codes", "readme"} and len(out["delays"]) == 10
    assert all(isinstance(p, Path) for p in out["delays"])
    assert all(subdir == "ttc/subway" for _, subdir, _ in calls)
    fb = {name: f for name, _, f in calls}
    assert fb["TTC Subway Delay Data since 2025.csv"] == "6088e14f-e46e-4f5c-9daa-dea1359ad396"
    assert fb["ttc-subway-delay-data-2024"] is None


def test_read_delay_file_reads_every_sheet(tmp_path):
    p = tmp_path / "x.xlsx"
    with pd.ExcelWriter(p) as w:
        _frame().to_excel(w, sheet_name="Jan", index=False)
        _frame().to_excel(w, sheet_name="Feb ", index=False)
    out = read_delay_file(p)
    assert len(out) == 6
    assert set(out["source_sheet"]) == {"Jan", "Feb "}
    assert set(out["source_file"]) == {"x.xlsx"}


def test_read_delay_file_normalizes_headers_and_drops_empty_unnamed(tmp_path):
    p = tmp_path / "x.xlsx"
    df = _frame().rename(columns={"Min Delay": " Min  Delay"})
    df["Unnamed: 9"] = None
    df.to_excel(p, index=False)
    out = read_delay_file(p)
    assert [c for c in out.columns if not c.startswith("source_")] == [
        "date",
        "time",
        "station",
        "min delay",
    ]


def test_read_delay_file_keeps_nonempty_unnamed_column(tmp_path):
    p = tmp_path / "x.xlsx"
    df = _frame()
    df["Unnamed: 9"] = ["a", None, None]
    df.to_excel(p, index=False)
    assert "unnamed: 9" in read_delay_file(p).columns


def test_read_delay_file_csv_all_text(tmp_path):
    p = tmp_path / "x.csv"
    df = _frame()
    df.insert(0, "_id", [1, 2, 3])
    df.to_csv(p, index=False, encoding="utf-8-sig")
    out = read_delay_file(p)
    assert out["min delay"].tolist() == ["5", "0", "12"]
    assert "_id" in out.columns  # dropped later by apply_column_map via IGNORED_COLUMNS
    assert set(out["source_sheet"].isna()) == {True}
