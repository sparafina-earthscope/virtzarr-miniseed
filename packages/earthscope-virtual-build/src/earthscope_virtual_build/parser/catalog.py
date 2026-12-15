"""EarthScope catalog ``/miniseed/content``: where each channel lives in a station-day object.

For every channel in an object the catalog gives the byte range
(``byte_offset`` / ``byte_count``), the first and last sample time, and an
hourly index (``ts_time_byteoffset``: the start time and offset of the record
about each hour boundary). It indexes the *internal* repository objects; each
public open-data object names the one it was copied from in its S3 metadata::

    x-amz-meta-source-object-key: miniseed/IU/2026/002/ANMO.IU.2026.002#3
    x-amz-meta-source-version-id: s.vyirEUJEdHKK8k3khIAq6l4FNtEEDl

Republished objects keep their original key in the public bucket but get a
``#N`` key internally, so the catalog must be asked for exactly that key and
version: the public key alone finds the original publication, whose offsets
no longer match. :class:`CatalogClient` does that, checks every item's
``object_version_id`` against the public object's source version, and
returns :class:`~.manifest.ManifestEntry` objects for the public object (with
its ETag and version id from the same ``HEAD`` request).
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any
from urllib.parse import quote, urlparse

import httpx
from pymseed import sourceid2nslc

from .._time import NS_PER_DAY, day_start_ns
from .manifest import Manifest, ManifestEntry, _epoch_ns, day_from_url

logger = logging.getLogger(__name__)

DEFAULT_CATALOG_URL = "https://catalog-api.prod.earthscope.org"
SOURCE_ROOT = "s3://repository-prod-us-east-2-035e3gc5kiwt/"
PAGE_SIZE = 500
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class ObjectSource:
    """A public station-day object and the internal object it was copied from."""

    url: str  # the public object, e.g. s3://earthscope-geophysical-data/miniseed/...
    etag: str | None
    version_id: str | None
    source_key: str  # internal key, with any "#N" republication suffix
    source_version_id: str


SourceLookup = Callable[[str], ObjectSource | None]


def s3_source_lookup(client: httpx.Client, region: str = "us-east-2") -> SourceLookup:
    """Look up a public object's source with an anonymous ``HEAD`` request (None if it has none)."""

    def lookup(url: str) -> ObjectSource | None:
        parsed = urlparse(url)
        response = client.head(f"https://{parsed.netloc}.s3.{region}.amazonaws.com/{quote(parsed.path.lstrip('/'))}")
        response.raise_for_status()
        headers = response.headers
        key, version = headers.get("x-amz-meta-source-object-key"), headers.get("x-amz-meta-source-version-id")
        if not key or not version:
            return None
        return ObjectSource(
            url=url,
            etag=(headers.get("etag") or "").strip('"') or None,
            version_id=headers.get("x-amz-version-id"),
            source_key=key,
            source_version_id=version,
        )

    return lookup


def catalog_content_url(
    source: ObjectSource, *, base_url: str = DEFAULT_CATALOG_URL, offset: int = 0, limit: int = PAGE_SIZE
) -> str:
    path = quote(SOURCE_ROOT + source.source_key, safe="")
    return (
        f"{base_url.rstrip('/')}/miniseed/content?path={path}&version_id={quote(source.source_version_id, safe='')}"
        f"&offset={offset}&limit={limit}&total=false"
    )


def parse_catalog_items(
    items: Iterable[Mapping[str, Any]], source: ObjectSource
) -> tuple[list[ManifestEntry], list[tuple[str, str]]]:
    """Entries for the public object from the catalog's items; ``(source_id, reason)`` for the rest.

    Several items for one channel (records split across the object) become
    one byte range covering them all; the codec decodes only that channel's
    records. Items whose data lies entirely outside the object's day are
    left out.
    """
    day = day_from_url(source.url)
    if day is None:
        raise ValueError(f"not a station-day object: {source.url}")
    lo_ns = day_start_ns(day)
    entries: dict[str, ManifestEntry] = {}
    rejected: list[tuple[str, str]] = []
    for item in items:
        sid = str(item.get("source_id", "?"))
        try:
            if item["object_version_id"] != source.source_version_id:
                rejected.append((sid, f"catalog version differs from the public object's source "
                                      f"(catalog {item['object_version_id']}, object {source.source_version_id})"))
                continue
            start, end = _epoch_ns(item["start"]), _epoch_ns(item["end"])
            assert start is not None and end is not None
            if end < lo_ns or start >= lo_ns + NS_PER_DAY:
                rejected.append((sid, f"data outside the object's day ({item['start']}..{item['end']}, {day})"))
                continue
            network, station, location, channel = sourceid2nslc(sid)
            marks = tuple(sorted(_epoch_ns(m["timestamp"]) for m in item.get("ts_time_byteoffset") or ()))  # type: ignore[type-var]
            tears, ordered = item.get("discontinuity_count"), item.get("time_ordered_records")
            entry = ManifestEntry(
                source_id=sid,
                network=network,
                station=station,
                location=location,
                channel=channel,
                day=day,
                url=source.url,
                offset=int(item["byte_offset"]),
                length=int(item["byte_count"]),
                etag=source.etag,
                version_id=source.version_id,
                start_ns=start,
                end_ns=end,
                marks=marks,  # type: ignore[arg-type]
                discontinuities=None if tears is None else int(tears),
                time_ordered=None if ordered is None else bool(ordered),
            )
        except (KeyError, ValueError, TypeError, AssertionError) as e:
            rejected.append((sid, f"unusable catalog item ({e!r})"))
            continue
        entries[sid] = _merge(entries[sid], entry) if sid in entries else entry
    return list(entries.values()), rejected


def _merge(a: ManifestEntry, b: ManifestEntry) -> ManifestEntry:
    lo, hi = min(a.offset, b.offset), max(a.offset + a.length, b.offset + b.length)
    return replace(
        a,
        offset=lo,
        length=hi - lo,
        start_ns=min(a.start_ns, b.start_ns),  # type: ignore[type-var]
        end_ns=max(a.end_ns, b.end_ns),  # type: ignore[type-var]
        marks=tuple(sorted(a.marks + b.marks)),
        discontinuities=None if a.discontinuities is None or b.discontinuities is None
        else a.discontinuities + b.discontinuities,
        time_ordered=None if a.time_ordered is None or b.time_ordered is None else a.time_ordered and b.time_ordered,
    )


class CatalogClient:
    """Catalog entries for public station-day objects, gently.

    Each object costs one ``HEAD`` (through ``lookup``) and one catalog request
    per 500 channels. :meth:`manifest` sends a call's ``HEAD`` requests up
    front, up to ``head_workers`` at once (they go to S3, not the catalog),
    then the catalog requests. At most ``max_active_requests`` catalog
    requests are in flight across all threads; transient failures (timeouts,
    connection errors, 429 and 5xx) are retried with exponential backoff,
    keeping the slot so the whole build pauses.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_CATALOG_URL,
        *,
        lookup: SourceLookup | None = None,
        client: httpx.Client | None = None,
        region: str = "us-east-2",
        max_active_requests: int = 1,
        head_workers: int = 16,
        retries: int = 5,
        backoff_seconds: float = 2.0,
        timeout: float = 120.0,
    ) -> None:
        if max_active_requests < 1:
            raise ValueError(f"max_active_requests must be at least 1, got {max_active_requests}")
        if head_workers < 1:
            raise ValueError(f"head_workers must be at least 1, got {head_workers}")
        self.head_workers = head_workers
        self.base_url = base_url
        self._own_client = client is None
        self._client = client or httpx.Client(timeout=timeout)
        self.lookup = lookup or s3_source_lookup(self._client, region)
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self._slots = threading.BoundedSemaphore(max_active_requests)

    def entries(self, url: str) -> tuple[list[ManifestEntry], list[tuple[str, str]]]:
        """Entries for one public station-day object, and ``(what, reason)`` for anything left out."""
        return self._content(url, self._source(url))

    def _source(self, url: str) -> ObjectSource | None:
        return self._retry(lambda: self.lookup(url), f"HEAD {url}", hold_slot=False)  # type: ignore[no-any-return]

    def _content(
        self, url: str, source: ObjectSource | None
    ) -> tuple[list[ManifestEntry], list[tuple[str, str]]]:
        if source is None:
            return [], [(url, "public object has no source object metadata")]
        items: list[Mapping[str, Any]] = []
        offset = 0
        while True:
            page_url = catalog_content_url(source, base_url=self.base_url, offset=offset, limit=PAGE_SIZE)
            page = self._retry(lambda: self._get_json(page_url), f"catalog {source.source_key}")
            items.extend(page.get("items") or [])
            if not page.get("has_next"):
                break
            offset += PAGE_SIZE
        if not items:
            return [], [(url, f"not in the catalog ({source.source_key} version {source.source_version_id})")]
        return parse_catalog_items(items, source)

    def manifest(self, urls: Iterable[str], start: date, end: date) -> Manifest:
        """A :class:`Manifest` of every channel in the given objects (days ``start``..``end``).

        Objects that don't exist (403/404 on ``HEAD``) are reported in ``rejected``.
        """
        urls = list(urls)
        entries: list[ManifestEntry] = []
        rejected: list[tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(self.head_workers, len(urls)))) as pool:
            sources = list(pool.map(self._source_or_missing, urls))
        for url, source in zip(urls, sources):
            if isinstance(source, str):
                rejected.append((url, source))
                continue
            got, problems = self._content(url, source)
            entries.extend(got)
            rejected.extend(problems)
        entries.sort(key=lambda e: (e.network, e.station, e.location, e.channel, e.day))
        return Manifest(entries=tuple(entries), start=start, end=end, rejected=tuple(rejected))

    def _source_or_missing(self, url: str) -> ObjectSource | None | str:
        """The object's source, or why there is no object (403/404 on ``HEAD``)."""
        try:
            return self._source(url)
        except httpx.HTTPStatusError as e:
            if e.response.status_code not in (403, 404):
                raise
            return f"no object ({e.response.status_code})"

    def _get_json(self, url: str) -> Any:
        response = self._client.get(url, headers={"Accept": "application/json"})
        response.raise_for_status()
        return response.json()

    def _retry(self, call: Callable[[], Any], what: str, *, hold_slot: bool = True) -> Any:
        if hold_slot:
            with self._slots:
                return self._attempts(call, what)
        return self._attempts(call, what)

    def _attempts(self, call: Callable[[], Any], what: str) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return call()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                if attempt == self.retries or (status is not None and status not in _RETRY_STATUS):
                    raise
                delay = self.backoff_seconds * 2**attempt * (0.5 + random.random())
                logger.warning("%s failed (%s); retrying in %.1fs", what, e, delay)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def close(self) -> None:
        if self._own_client:
            self._client.close()


def catalog_manifest(
    network: str,
    station: str,
    start: date,
    end: date,
    *,
    archive_root: str = "s3://earthscope-geophysical-data/",
    client: CatalogClient | None = None,
) -> Manifest:
    """Catalog entries for one station's public objects on days ``start``..``end`` (inclusive)."""
    own = client is None
    client = client or CatalogClient()
    days = (start + timedelta(days=i) for i in range((end - start).days + 1))
    urls = [f"{archive_root}miniseed/{network}/{d:%Y}/{d:%j}/{station}.{network}.{d:%Y}.{d:%j}" for d in days]
    try:
        return client.manifest(urls, start, end)
    finally:
        if own:
            client.close()
