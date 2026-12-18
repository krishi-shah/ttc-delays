"""Tests for the CKAN client (offline)."""

import dataclasses
import json
import os
import time

import pandas as pd
import pytest

import config
from src.ingest import ckan
from src.ingest.ckan import Resource, cached_path, datastore_dump, fetch_resource, list_resources
from tests.fakes import FakeResponse, FakeSession, json_response


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    return config.DATA_RAW


def test_cache_key_changes_with_last_modified(raw_dir):
    r1 = Resource("id", "Subway since 2025", "CSV", "http://h/x.csv", "2026-10-20T00:00:00", False)
    r2 = dataclasses.replace(r1, last_modified="2026-11-23T00:00:00")
    assert cached_path(r1, "ttc") != cached_path(r2, "ttc")
    assert cached_path(r1, "ttc").parent == raw_dir / "ttc"
    assert cached_path(r1, "ttc").name == "subway-since-2025__2026-10-20.csv"


def test_cached_path_for_datastore_dump_is_csv_nodate(raw_dir):
    r = Resource(
        "abc", "TTC Subway Delay Data since 2025", "XLSX", "http://h/datastore/dump/abc", None, True
    )
    assert cached_path(r, "ttc").name == "ttc-subway-delay-data-since-2025__nodate.csv"


def test_list_resources_from_fixture(monkeypatch, sample_dir):
    payload = json.loads((sample_dir / "ckan_subway_package.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ckan, "package_show", lambda _id: payload["result"])
    resources = list_resources("ttc-subway-delay-data")
    names = [r.name for r in resources]
    assert any("2024" in n for n in names) and any("since 2025" in n.lower() for n in names)
    ds = [r for r in resources if r.id == config.SUBWAY_DATASTORE_ID]
    assert len(ds) == 1 and ds[0].datastore_active


def test_list_resources_strips_trailing_tab(monkeypatch):
    res = {
        "id": "i",
        "name": "ttc-streetcar-delay-data-2020\t",
        "format": "XLSX",
        "url": "http://h/a.xlsx",
        "last_modified": "2022-04-12T00:00:00",
        "datastore_active": False,
    }
    monkeypatch.setattr(ckan, "package_show", lambda _id: {"resources": [res]})
    assert list_resources("x")[0].name == "ttc-streetcar-delay-data-2020"


def test_package_show_uses_fresh_cache(raw_dir):
    cache = raw_dir / "ckan" / "pkg.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"success": True, "result": {"resources": []}}))
    session = FakeSession(lambda url, params: pytest.fail("should not hit network"))
    assert ckan.package_show("pkg", session=session) == {"resources": []}


def test_package_show_refreshes_stale_cache(raw_dir):
    cache = raw_dir / "ckan" / "pkg.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"success": True, "result": {"resources": ["old"]}}))
    old = time.time() - 2 * 86400
    os.utime(cache, (old, old))
    session = FakeSession(
        lambda url, params: json_response({"success": True, "result": {"resources": []}})
    )
    assert ckan.package_show("pkg", session=session) == {"resources": []}
    assert session.calls == 1 and session.requests[0][1] == {"id": "pkg"}


def _paging_handler(total: int, dump_status: int = 500):
    def handler(url, params):
        if "/datastore/dump/" in url:
            return FakeResponse(status=dump_status)
        offset, limit = params["offset"], params["limit"]
        n = max(0, min(limit, total - offset))
        records = [
            {"_id": offset + i + 1, "Date": "2025-01-01", "Min Delay": "5"} for i in range(n)
        ]
        fields = [{"id": "_id"}, {"id": "Date"}, {"id": "Min Delay"}]
        return json_response({"success": True, "result": {"records": records, "fields": fields}})

    return handler


def test_datastore_search_paginates(tmp_path):
    session = FakeSession(_paging_handler(64005))
    out = datastore_dump("rid", tmp_path / "d.csv", session=session)
    df = pd.read_csv(out)
    assert len(df) == 64005
    assert list(df.columns) == ["Date", "Min Delay"]
    offsets = [p["offset"] for _, p, _ in session.requests if p]
    assert offsets == [0, 32000, 64000]


def test_datastore_dump_prefers_dump_endpoint(tmp_path):
    session = FakeSession(
        lambda url, params: FakeResponse(chunks=[b"Date,Min Delay\n2025-01-01,5\n"])
    )
    out = datastore_dump("rid", tmp_path / "d.csv", session=session)
    assert session.calls == 1 and session.requests[0][0].endswith("/datastore/dump/rid")
    assert len(pd.read_csv(out)) == 1


@pytest.mark.parametrize("status", [403, 404])
def test_fetch_resource_falls_back_to_datastore(raw_dir, status):
    def handler(url, params):
        if url.endswith(".csv"):
            return FakeResponse(status=status)
        return FakeResponse(chunks=[b"Date\n2025-01-01\n"])

    session = FakeSession(handler)
    r = Resource(
        "csvid", "Subway since 2025.csv", "CSV", "http://h/a.csv", "2026-11-23T00:00:00", False
    )
    path = fetch_resource(r, "ttc", fallback_resource_id="dsid", session=session)
    assert path.exists() and path == cached_path(r, "ttc")
    assert session.requests[-1][0].endswith("/datastore/dump/dsid")


def test_fetch_resource_without_fallback_reraises(raw_dir):
    session = FakeSession(lambda url, params: FakeResponse(status=403))
    r = Resource("csvid", "x.csv", "CSV", "http://h/a.csv", None, False)
    with pytest.raises(Exception, match="403"):
        fetch_resource(r, "ttc", session=session)
