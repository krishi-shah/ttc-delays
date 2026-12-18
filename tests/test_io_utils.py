"""Tests for the cached download helper."""

import pytest
import requests

from src.io_utils import USER_AGENT, download
from tests.fakes import FakeResponse, FakeSession


def test_download_skips_existing(tmp_path):
    session = FakeSession(lambda url, params: FakeResponse())
    dest = tmp_path / "a.csv"
    dest.write_text("x")
    assert download("http://x", dest, session=session) == dest
    assert session.calls == 0
    assert dest.read_text() == "x"


def test_download_writes_streamed_body_with_generic_user_agent(tmp_path):
    session = FakeSession(lambda url, params: FakeResponse(chunks=[b"a,b\n", b"1,2\n"]))
    dest = tmp_path / "sub" / "a.csv"
    download("http://x", dest, session=session)
    assert dest.read_bytes() == b"a,b\n1,2\n"
    assert session.requests[0][2]["User-Agent"] == USER_AGENT
    assert "@" not in USER_AGENT


def test_partial_download_not_cached(tmp_path):
    session = FakeSession(lambda url, params: FakeResponse(chunks=[b"a", b"b"], fail_after=1))
    dest = tmp_path / "a.csv"
    with pytest.raises(requests.ConnectionError):
        download("http://x", dest, session=session)
    assert not dest.exists()
    assert not dest.with_suffix(".csv.part").exists()


def test_http_error_leaves_no_file(tmp_path):
    session = FakeSession(lambda url, params: FakeResponse(status=404))
    dest = tmp_path / "a.csv"
    with pytest.raises(requests.HTTPError):
        download("http://x", dest, session=session)
    assert list(tmp_path.iterdir()) == []
