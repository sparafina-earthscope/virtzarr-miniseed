"""FDSN StationXML from EarthScope's ``fdsnws-station`` service, for the inventory.

The service is the source of truth for station metadata. Repositories keep
only a few discovery fields per channel in their ``/meta`` inventory (see
:func:`earthscope_virtual_build.processing.refresh_metadata`), refreshed from here
so revisions are picked up. For processing (orientation, instrument
response), query the service for the time window being processed instead.

One ``level=channel`` request per station returns the network, every station
epoch and every channel epoch, so a separate ``level=station`` request would
be redundant. :class:`StationXMLClient` caches one :class:`StationDocument`
per station, with at most ``max_active_requests`` in flight across threads
and retries on transient errors.
"""

from __future__ import annotations

import logging
import random
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field

import httpx
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_STATION_BASE_URL = "https://service.earthscope.org"
NS = {"s": "http://www.fdsn.org/xml/station/1"}
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
_MIN_NS = int(np.iinfo(np.int64).min)


@dataclass(frozen=True)
class ChannelMetadata:
    """Discovery fields for one channel epoch (``None`` where StationXML has no value)."""

    site: str | None
    latitude: float | None
    longitude: float | None
    elevation: float | None
    sensor: str | None
    units: str | None
    sample_rate: float | None
    epoch_start: str | None
    epoch_end: str | None


@dataclass(frozen=True)
class StationDocument:
    """A parsed ``level=channel`` StationXML document for one station."""

    network: str
    station: str
    xml: bytes = field(repr=False)
    root: ET.Element = field(repr=False, compare=False)

    @classmethod
    def from_xml(cls, network: str, station: str, xml: bytes) -> StationDocument:
        return cls(network, station, xml, ET.fromstring(xml))

    def channel_metadata(self, location: str, channel: str, at_ns: int) -> ChannelMetadata | None:
        """Metadata for the channel epoch in force at ``at_ns`` (epoch ns); ``None`` if no such channel.

        Epochs are compared by full timestamp: an epoch covers ``[start, end)``.
        If none covers ``at_ns``, the latest one starting before it is used,
        else the earliest.
        """
        network = self._network()
        if network is None:
            return None
        stations = network.findall("s:Station", NS)
        channels = [
            ch
            for st in stations
            for ch in st.findall("s:Channel", NS)
            if ch.get("code") == channel and (ch.get("locationCode") or "") == location
        ]
        element = _epoch_at(channels, at_ns)
        if element is None:
            return None
        station = _epoch_at(stations, at_ns)
        return ChannelMetadata(
            site=_text(station, "s:Site/s:Name") if station is not None else None,
            latitude=_float(element, "s:Latitude"),
            longitude=_float(element, "s:Longitude"),
            elevation=_float(element, "s:Elevation"),
            sensor=_text(element, "s:Sensor/s:Description") or _text(element, "s:Sensor/s:Type"),
            units=_text(element, "s:Response/s:InstrumentSensitivity/s:InputUnits/s:Name"),
            sample_rate=_float(element, "s:SampleRate"),
            epoch_start=element.get("startDate"),
            epoch_end=element.get("endDate"),
        )

    def _network(self) -> ET.Element | None:
        for element in self.root.iterfind("s:Network", NS):
            if element.get("code") == self.network:
                return element
        return None


class StationXMLClient:
    """Cached, thread-safe, rate-limited client for ``fdsnws-station``.

    Parameters
    ----------
    max_active_requests
        Requests in flight at once across all threads. A request backing off
        after a 429/5xx keeps its slot, so all callers pause.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_STATION_BASE_URL,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 60.0,
        max_active_requests: int = 1,
        retries: int = 5,
        backoff_seconds: float = 2.0,
    ) -> None:
        if max_active_requests < 1:
            raise ValueError(f"max_active_requests must be at least 1, got {max_active_requests}")
        self.base_url = base_url.rstrip("/")
        self.max_active_requests = max_active_requests
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout)
        self._slots = threading.BoundedSemaphore(max_active_requests)
        self._cache: dict[tuple[str, str], StationDocument | None] = {}
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> StationXMLClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def document(self, network: str, station: str) -> StationDocument | None:
        """The station's document, fetched once per client; ``None`` if the service has none."""
        key = (network, station)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:  # one fetch per station even when several threads ask at once
            with self._lock:
                if key in self._cache:
                    return self._cache[key]
            xml = self._fetch(network, station)
            doc = StationDocument.from_xml(network, station, xml) if xml is not None else None
            with self._lock:
                self._cache[key] = doc
            return doc

    def _fetch(self, network: str, station: str) -> bytes | None:
        params = {
            "net": network,
            "sta": station,
            "level": "channel",
            "format": "xml",
            "includecomments": "true",
            "nodata": "404",
        }
        url = f"{self.base_url}/fdsnws/station/1/query"
        with self._slots:
            for attempt in range(self.retries + 1):
                try:
                    response = self._client.get(url, params=params)
                    if response.status_code in (204, 404):
                        return None
                    response.raise_for_status()
                    return response.content
                except (httpx.TransportError, httpx.HTTPStatusError) as e:
                    status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                    if attempt == self.retries or (status is not None and status not in _RETRY_STATUS):
                        raise
                    delay = self.backoff_seconds * 2**attempt * (0.5 + random.random())
                    logger.warning("StationXML %s.%s failed (%s); retrying in %.1fs", network, station, e, delay)
                    time.sleep(delay)  # still holding the slot: all callers back off
        raise AssertionError("unreachable")


def fetch_documents(
    client: StationXMLClient, keys: Iterable[tuple[str, str]]
) -> tuple[dict[tuple[str, str], StationDocument], set[tuple[str, str]], dict[tuple[str, str], str]]:
    """Fetch documents for ``(network, station)`` keys.

    Returns ``(documents, unavailable, failed)``: the documents, the stations
    the service has no metadata for, and the stations whose request failed
    (with the error).
    """
    documents: dict[tuple[str, str], StationDocument] = {}
    unavailable: set[tuple[str, str]] = set()
    failed: dict[tuple[str, str], str] = {}
    for network, station in sorted(set(keys)):
        try:
            doc = client.document(network, station)
        except Exception as e:
            logger.warning("StationXML for %s.%s failed: %s", network, station, e)
            failed[(network, station)] = f"{type(e).__name__}: {e}"
            continue
        if doc is None:
            unavailable.add((network, station))
        else:
            documents[(network, station)] = doc
    return documents, unavailable, failed


def _epoch_ns(value: str | None) -> int | None:
    if not value:
        return None
    return int(np.datetime64(value.removesuffix("Z"), "ns").astype("int64"))


def _epoch_at(elements: list[ET.Element], at_ns: int) -> ET.Element | None:
    if not elements:
        return None
    spans = [(_epoch_ns(e.get("startDate")) or _MIN_NS, _epoch_ns(e.get("endDate")), e) for e in elements]
    covering = [(start, e) for start, end, e in spans if start <= at_ns and (end is None or at_ns < end)]
    if covering:
        return max(covering, key=lambda x: x[0])[1]
    before = [(start, e) for start, _, e in spans if start <= at_ns]
    if before:
        return max(before, key=lambda x: x[0])[1]
    return min(spans, key=lambda x: x[0])[2]


def _text(element: ET.Element, path: str) -> str | None:
    node = element.find(path, NS)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def _float(element: ET.Element, path: str) -> float | None:
    text = _text(element, path)
    return float(text) if text is not None else None
