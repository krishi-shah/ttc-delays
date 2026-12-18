"""Shared I/O helpers: cached, atomic HTTP downloads."""

from __future__ import annotations

import logging
from pathlib import Path

import requests

log = logging.getLogger(__name__)

USER_AGENT = "ttc-delays-research/0.1"
_CHUNK = 1 << 20


def download(
    url: str,
    dest: Path,
    *,
    timeout: int = 60,
    session: requests.Session | None = None,
) -> Path:
    """Download ``url`` to ``dest`` unless ``dest`` already exists.

    The body is streamed to ``<dest>.part`` and renamed only after the whole
    response has been read, so an interrupted download never looks cached.
    """
    if dest.exists():
        log.debug("cached: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    http = session or requests.Session()
    log.info("downloading %s -> %s", url, dest)
    try:
        resp = http.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest
