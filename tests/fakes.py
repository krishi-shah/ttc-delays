"""Offline stand-ins for ``requests.Session`` used by ingest tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator

import requests


class FakeResponse:
    """Minimal response: status code, body chunks, optional mid-stream failure."""

    def __init__(
        self, status: int = 200, chunks: list[bytes] | None = None, fail_after: int | None = None
    ):
        self.status_code = status
        self._chunks = chunks if chunks is not None else [b"ok"]
        self._fail_after = fail_after

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"{self.status_code} error")
            err.response = self  # type: ignore[assignment]
            raise err

    def iter_content(self, chunk_size: int = 1) -> Iterator[bytes]:
        for i, chunk in enumerate(self._chunks):
            if self._fail_after is not None and i >= self._fail_after:
                raise requests.ConnectionError("connection dropped mid-stream")
            yield chunk

    def json(self) -> object:
        return json.loads(b"".join(self._chunks))

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeSession:
    """Routes each GET to ``handler(url, params)`` and records the calls."""

    def __init__(self, handler: Callable[[str, dict | None], FakeResponse]):
        self.handler = handler
        self.requests: list[tuple[str, dict | None, dict | None]] = []

    @property
    def calls(self) -> int:
        return len(self.requests)

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, **_: object):
        self.requests.append((url, params, headers))
        return self.handler(url, params)


def json_response(payload: object, status: int = 200) -> FakeResponse:
    return FakeResponse(status, [json.dumps(payload).encode()])
