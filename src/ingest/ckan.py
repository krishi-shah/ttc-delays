"""Client for the City of Toronto CKAN open data API.

Resource URLs are discovered at runtime with ``package_show`` because some
files are refreshed monthly. If a file download is refused, the CKAN
datastore (``datastore/dump`` or paginated ``datastore_search``) is the fallback.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

import config
from src.io_utils import USER_AGENT, download

log = logging.getLogger(__name__)

PACKAGE_CACHE_MAX_AGE_S = 86_400
DATASTORE_PAGE = 32_000


@dataclass(frozen=True)
class Resource:
    """One downloadable resource of a CKAN package."""

    id: str
    name: str
    format: str
    url: str
    last_modified: str | None
    datastore_active: bool


def _site_root() -> str:
    """CKAN site root (``CKAN_BASE`` without ``/api/3/action``)."""
    return config.CKAN_BASE.split("/api/")[0]


def _get_json(url: str, params: dict, session: requests.Session | None) -> dict:
    http = session or requests.Session()
    resp = http.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN call failed: {url} {params}")
    return payload


def package_show(package_id: str, *, session: requests.Session | None = None) -> dict:
    """Return the ``result`` of CKAN ``package_show``, cached for one day."""
    cache = config.DATA_RAW / "ckan" / f"{package_id}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < PACKAGE_CACHE_MAX_AGE_S:
        return json.loads(cache.read_text(encoding="utf-8"))["result"]
    payload = _get_json(f"{config.CKAN_BASE}/package_show", {"id": package_id}, session)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload), encoding="utf-8")
    return payload["result"]


def list_resources(package_id: str) -> list[Resource]:
    """List a package's resources with whitespace-stripped names."""
    result = package_show(package_id)
    return [
        Resource(
            id=r["id"],
            name=r["name"].strip(),
            format=(r.get("format") or "").strip(),
            url=r["url"],
            last_modified=r.get("last_modified"),
            datastore_active=bool(r.get("datastore_active")),
        )
        for r in result["resources"]
    ]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cached_path(res: Resource, subdir: str) -> Path:
    """Cache location: ``data/raw/<subdir>/<slug>__<last_modified date|nodate>.<ext>``.

    The extension of the name is dropped from the slug; datastore dumps are CSV.
    """
    url_path = urlparse(res.url).path
    if "/datastore/dump/" in url_path:
        ext = "csv"
    else:
        ext = Path(url_path).suffix.lstrip(".").lower() or res.format.lower() or "bin"
    stem = re.sub(rf"\.{re.escape(ext)}$", "", res.name, flags=re.IGNORECASE)
    stamp = res.last_modified[:10] if res.last_modified else "nodate"
    return config.DATA_RAW / subdir / f"{_slug(stem)}__{stamp}.{ext}"


def datastore_dump(
    resource_id: str, dest: Path, *, session: requests.Session | None = None
) -> Path:
    """Save a datastore table as CSV: ``datastore/dump`` first, then paginated search."""
    try:
        return download(f"{_site_root()}/datastore/dump/{resource_id}", dest, session=session)
    except requests.RequestException as exc:
        log.warning("datastore dump failed (%s); paginating datastore_search", exc)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    offset, columns, writer = 0, None, None
    try:
        with open(part, "w", newline="", encoding="utf-8") as fh:
            while True:
                params = {"resource_id": resource_id, "limit": DATASTORE_PAGE, "offset": offset}
                result = _get_json(f"{config.CKAN_BASE}/datastore_search", params, session)[
                    "result"
                ]
                if columns is None:
                    columns = [f["id"] for f in result["fields"] if f["id"] != "_id"]
                    writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
                    writer.writeheader()
                records = result["records"]
                writer.writerows(records)
                offset += len(records)
                if len(records) < DATASTORE_PAGE:
                    break
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    log.info("wrote %d datastore rows to %s", offset, dest)
    return dest


def fetch_resource(
    res: Resource,
    subdir: str,
    *,
    fallback_resource_id: str | None = None,
    session: requests.Session | None = None,
) -> Path:
    """Download a resource into the cache, falling back to the datastore on 403/404.

    ``fallback_resource_id`` names the datastore twin of a file resource (CKAN
    stores them as separate resources); a datastore-active resource is its own fallback.
    """
    dest = cached_path(res, subdir)
    try:
        return download(res.url, dest, session=session)
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        fallback = fallback_resource_id or (res.id if res.datastore_active else None)
        if status not in (403, 404) or fallback is None:
            raise
        log.warning("download refused (%s) for %s; using datastore %s", status, res.name, fallback)
        return datastore_dump(fallback, dest, session=session)
