"""Shared test helpers and fixtures (imported by conftest.py)."""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import obstore as obs
import pytest
from pymseed import DataEncoding, MS3Record

from earthscope_virtual_build.parser import CatalogClient, Manifest, ObjectSource, parse_catalog_items
from earthscope_virtual_build.parser.catalog import SOURCE_ROOT
from earthscope_virtual_build.processing import OpenDataArchive

DATA_DIR = Path(__file__).parent / "data"

STATION_URL_RE = re.compile(r"^https://service\.earthscope\.org/fdsnws/station/1/query")


@pytest.fixture(autouse=True)
def _no_live_stationxml(request, monkeypatch):
    """Fail any StationXML request a test didn't mock (live tests excepted)."""
    if request.node.get_closest_marker("network") or "httpx_mock" in request.fixturenames:
        return
    from earthscope_virtual_build.parser import stationxml

    def refuse(self, network, station):
        # pytest.fail raises a BaseException, so fetch_documents can't swallow it.
        pytest.fail(f"unmocked StationXML request for {network}.{station}; pass stationxml=False")

    monkeypatch.setattr(stationxml.StationXMLClient, "_fetch", refuse)


@pytest.fixture(scope="session")
def sample_mseed_path() -> Path:
    """Path to the bundled multi-record mseed fixture (3000 int32 samples @100Hz)."""
    return DATA_DIR / "sample.mseed"


@pytest.fixture(scope="session")
def sample_mseed_bytes(sample_mseed_path) -> bytes:
    return sample_mseed_path.read_bytes()


def synth_mseed(
    samples: np.ndarray,
    *,
    sourceid: str = "FDSN:XX_TEST__H_H_Z",
    starttime_str: str = "2024-10-02T06:30:00Z",
    samprate: float = 100.0,
    encoding: DataEncoding | None = None,
    reclen: int = 512,
) -> bytes:
    """Synthesize a multi-record miniSEED buffer for the given samples.

    Encoding/sample-type are inferred from the array dtype unless overridden.
    """
    if np.issubdtype(samples.dtype, np.integer):
        sample_type, default_encoding = "i", DataEncoding.STEIM2
        data = samples.astype(np.int32, copy=False).tolist()
    elif samples.dtype == np.float32:
        sample_type, default_encoding = "f", DataEncoding.FLOAT32
        data = samples.tolist()
    elif samples.dtype == np.float64:
        sample_type, default_encoding = "d", DataEncoding.FLOAT64
        data = samples.tolist()
    else:
        raise TypeError(f"unsupported sample dtype: {samples.dtype!r}")

    msr = MS3Record()
    msr.sourceid = sourceid
    msr.set_starttime_str(starttime_str)
    msr.samprate = samprate
    msr.encoding = encoding if encoding is not None else default_encoding
    msr.reclen = reclen
    return b"".join(msr.generate(data_samples=data, sample_type=sample_type))


@pytest.fixture(name="synth_mseed")
def synth_mseed_fixture() -> Callable[..., bytes]:
    """Factory that synthesizes a multi-record miniSEED buffer for tests."""
    return synth_mseed


@dataclass(frozen=True)
class Trace:
    """One channel's samples inside a synthetic station-day object."""

    location: str
    channel: str
    start: str  # "HH:MM:SS" within the object's day
    sample_rate: float
    samples: np.ndarray

    def source_id(self, network: str, station: str) -> str:
        band, inst, orient = self.channel
        return f"FDSN:{network}_{station}_{self.location}_{band}_{inst}_{orient}"


class LocalArchive:
    """Writes synthetic station-day objects in the open-data key layout.

    :meth:`catalog_items` then describes them the way the catalog's
    ``/miniseed/content`` endpoint would, :meth:`source` stands in for the
    ``HEAD`` of a public object, and :meth:`manifest` / :meth:`catalog_client`
    combine the two. ETags are left empty: Icechunk's local-filesystem store
    cannot verify them, so local refs use the last-modified fallback pin (ETag
    pinning is covered against S3 in ``test_live.py``).
    """

    SOURCE_VERSION = "source-v1"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.archive = OpenDataArchive.local(root)
        self.objects: dict[str, date] = {}

    def write(
        self,
        network: str,
        station: str,
        day: date,
        traces: Sequence[Trace],
        *,
        interleave: bool = False,
    ) -> str:
        """Write one object; channels are contiguous unless ``interleave``."""
        per_channel = [
            synth_mseed(
                t.samples,
                sourceid=t.source_id(network, station),
                starttime_str=f"{day.isoformat()}T{t.start}Z",
                samprate=t.sample_rate,
            )
            for t in traces
        ]
        payload = interleave_records(*per_channel) if interleave else b"".join(per_channel)
        path = self.root / self.archive.key(network, station, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        url = self.archive.url(network, station, day)
        self.objects[url] = day
        return url

    def key(self, url: str) -> str:
        return url.removeprefix(self.archive.root_url)

    def source(self, url: str) -> ObjectSource:
        """What a ``HEAD`` of the public object would say (404 for unknown objects)."""
        if url not in self.objects:
            request = httpx.Request("HEAD", url)
            raise httpx.HTTPStatusError("not found", request=request, response=httpx.Response(404, request=request))
        etag = str(obs.head(self.archive.object_store, self.key(url))["e_tag"]).strip('"')
        return ObjectSource(url=url, etag=None, version_id=f"version-{etag}",
                            source_key=self.key(url), source_version_id=self.SOURCE_VERSION)

    def catalog_items(self, url: str) -> list[dict]:
        """The catalog's items for one object: each channel's byte span, sample times and record marks."""
        data = (self.root / self.key(url)).read_bytes()
        spans: dict[str, dict] = {}
        offset = 0
        for record in MS3Record.from_buffer(data):
            span = spans.setdefault(record.sourceid, {"first": offset, "start": record.starttime,
                                                      "end": record.endtime, "marks": []})
            span["last"] = offset + record.reclen
            span["start"], span["end"] = min(span["start"], record.starttime), max(span["end"], record.endtime)
            span["marks"].append({"timestamp": _iso(record.starttime), "offset": offset})
            offset += record.reclen
        return [
            {
                "source_id": sid,
                "start": _iso(span["start"]),
                "end": _iso(span["end"]),
                "byte_offset": span["first"],
                "byte_count": span["last"] - span["first"],
                "object_version_id": self.SOURCE_VERSION,
                "time_ordered_records": True,
                "ts_time_byteoffset": span["marks"],  # every record; the real index has ~one per hour
                "discontinuity_count": 0,
            }
            for sid, span in spans.items()
        ]

    def manifest(self, start: date, end: date) -> Manifest:
        """Catalog entries for every written object in ``[start, end]``, without HTTP."""
        entries, rejected = [], []
        for url, day in sorted(self.objects.items()):
            if start <= day <= end:
                got, problems = parse_catalog_items(self.catalog_items(url), self.source(url))
                entries.extend(got)
                rejected.extend(problems)
        entries.sort(key=lambda e: (e.network, e.station, e.location, e.channel, e.day))
        return Manifest(entries=tuple(entries), start=start, end=end, rejected=tuple(rejected))

    def catalog_client(self, **kwargs) -> CatalogClient:
        """A :class:`CatalogClient` whose ``HEAD`` and catalog requests are answered by this archive.

        ``lookup=`` replaces :meth:`source` (e.g. to report another source version).
        """
        by_path = {}

        def handler(request: httpx.Request) -> httpx.Response:
            params = request.url.params
            url = by_path.get(params["path"])
            items = self.catalog_items(url) if url else []
            offset, limit = int(params["offset"]), int(params["limit"])
            return httpx.Response(200, json={"items": items[offset : offset + limit],
                                             "has_next": offset + limit < len(items)})

        override = kwargs.pop("lookup", None)

        def lookup(url: str) -> ObjectSource:
            source = (override or self.source)(url)
            by_path[SOURCE_ROOT + source.source_key] = url
            return source

        client = httpx.Client(transport=httpx.MockTransport(handler))
        return CatalogClient(lookup=lookup, client=client, **kwargs)


def _iso(ns: int) -> str:
    """Microsecond ISO time, like the catalog."""
    return np.datetime_as_string(np.datetime64(ns, "ns").astype("datetime64[us]"), unit="us") + "Z"


def anmo_catalog() -> Manifest:
    """The saved catalog content for IU.ANMO 2026-09-07 (day 250) in the public bucket."""
    import json

    doc = json.loads((DATA_DIR / "anmo_catalog.json").read_text())
    source = ObjectSource(**doc["source"])
    entries, rejected = parse_catalog_items(doc["items"], source)
    day = entries[0].day
    return Manifest(entries=tuple(entries), start=day, end=day, rejected=tuple(rejected))


def split_records(buf: bytes) -> list[bytes]:
    """Split a miniSEED buffer into its (possibly variable-length) records."""
    out, offset = [], 0
    for record in MS3Record.from_buffer(buf):
        out.append(buf[offset : offset + record.reclen])
        offset += record.reclen
    return out


def interleave_records(*buffers: bytes) -> bytes:
    """Round-robin the records of several buffers, as a non-sorted object would."""
    split = [split_records(b) for b in buffers]
    return b"".join(
        recs[i] for i in range(max(len(s) for s in split)) for recs in split if i < len(recs)
    )


def default_traces(station: str, day: date) -> list[Trace]:
    """Deterministic channels: 20 Hz BHZ (10 min) and 1 Hz LHZ (1 h)."""
    rng = np.random.default_rng(zlib.crc32(f"{station}{day}".encode()))
    return [
        Trace("", "BHZ", "06:00:00", 20.0, rng.integers(-1000, 1000, 12_000, dtype=np.int32)),
        Trace("00", "LHZ", "00:00:00", 1.0, rng.integers(-500, 500, 3_600, dtype=np.int32)),
    ]


@pytest.fixture
def local_archive(tmp_path) -> LocalArchive:
    return LocalArchive(tmp_path / "archive")
