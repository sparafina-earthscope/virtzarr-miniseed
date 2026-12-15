"""Turn manifest entries into channel segments ready to become Zarr arrays.

The manifest says *where* each channel's records are, but not their sample
rate or encoding, which fix the array's shape and dtype. Those come from one
small range read of the first record per channel (a "peek"). By default each
channel is peeked once, on its earliest day; ``verify_every_day=True`` peeks
every entry, which also catches mid-window sample-rate changes.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

import obstore as obs
from pymseed import DataEncoding, MS3Record
from pymseed.exceptions import MiniSEEDError

from .._time import TimeGrid, TimeGridError, grid_for_rate, sample_offset_ns
from .manifest import ManifestEntry

if TYPE_CHECKING:
    from obspec_utils.registry import ObjectStoreRegistry

logger = logging.getLogger(__name__)

DEFAULT_PEEK_BYTES = 8192
DEFAULT_MAX_WORKERS = 16

# libmseed unpacks every integer encoding to int32 and the GEOSCOPE gain-ranged
# encodings to float32.
ENCODING_TO_DTYPE: dict[int, str] = {
    DataEncoding.INT16: "int32",
    DataEncoding.INT32: "int32",
    DataEncoding.STEIM1: "int32",
    DataEncoding.STEIM2: "int32",
    DataEncoding.GEOSCOPE24: "int32",
    DataEncoding.CDSN: "int32",
    DataEncoding.SRO: "int32",
    DataEncoding.DWWSSN: "int32",
    DataEncoding.GEOSCOPE163: "float32",
    DataEncoding.GEOSCOPE164: "float32",
    DataEncoding.FLOAT32: "float32",
    DataEncoding.FLOAT64: "float64",
}


class SkipChannel(Exception):
    """A channel-day that cannot be represented; the message is the reason."""


@dataclass(frozen=True)
class ChannelProperties:
    sample_rate: float
    grid: TimeGrid
    dtype: str
    encoding: int
    time_offset_ns: int = 0  # sampling offset from the day boundary, from the first record


@dataclass(frozen=True)
class ChannelSegment:
    """A manifest entry plus the record properties that fix its array layout."""

    entry: ManifestEntry
    properties: ChannelProperties

    # Flattened accessors used throughout the array builders.
    @property
    def source_id(self) -> str:
        return self.entry.source_id

    @property
    def day(self) -> date:
        return self.entry.day

    @property
    def url(self) -> str:
        return self.entry.url

    @property
    def offset(self) -> int:
        return self.entry.offset

    @property
    def length(self) -> int:
        return self.entry.length

    @property
    def etag(self) -> str | None:
        return self.entry.etag

    @property
    def grid(self) -> TimeGrid:
        return self.properties.grid

    @property
    def dtype(self) -> str:
        return self.properties.dtype


@dataclass(frozen=True)
class SkippedChannel:
    url: str
    source_id: str
    reason: str


def first_record_properties(data: Any, source_id: str) -> ChannelProperties:
    """Properties of the first record in ``data``; raises :class:`SkipChannel` if unusable."""
    record = next(MS3Record.from_buffer(data, unpack_data=False), None)
    if record is None:
        raise SkipChannel("no miniSEED record at the manifest offset")
    if record.sourceid != source_id:
        raise SkipChannel(f"record at the manifest offset is {record.sourceid}, not {source_id}")
    encoding = int(record.encoding)
    if encoding == DataEncoding.TEXT:
        raise SkipChannel("text (log) channel")
    if encoding not in ENCODING_TO_DTYPE:
        raise SkipChannel(f"unsupported encoding {encoding}")
    sample_rate = float(record.samprate)
    try:
        grid = grid_for_rate(sample_rate)
    except TimeGridError as e:
        raise SkipChannel(str(e)) from None
    offset = sample_offset_ns(int(record.starttime), grid.dt_ns)
    return ChannelProperties(sample_rate, grid, ENCODING_TO_DTYPE[encoding], encoding, offset)


def peek_properties(
    registry: ObjectStoreRegistry, entry: ManifestEntry, peek_bytes: int = DEFAULT_PEEK_BYTES
) -> ChannelProperties:
    """Range-read the start of ``entry`` and parse its first record."""
    store, path = registry.resolve(entry.url)
    length = min(entry.length, peek_bytes)
    while True:
        data = obs.get_range(store, str(path), start=entry.offset, length=length)
        try:
            return first_record_properties(memoryview(data), entry.source_id)
        except MiniSEEDError:
            # First record is longer than the peek (rare for station-day data).
            if length >= entry.length:
                raise
            length = min(entry.length, length * 8)


def resolve_segments(
    entries: Iterable[ManifestEntry],
    registry: ObjectStoreRegistry,
    *,
    verify_every_day: bool = False,
    executor: Executor | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    peek_bytes: int = DEFAULT_PEEK_BYTES,
) -> tuple[list[ChannelSegment], list[SkippedChannel]]:
    """Attach record properties to manifest entries, peeking concurrently."""
    entries = list(entries)
    if verify_every_day:
        to_peek = entries
    else:
        earliest: dict[str, ManifestEntry] = {}
        for entry in entries:
            if entry.source_id not in earliest or entry.day < earliest[entry.source_id].day:
                earliest[entry.source_id] = entry
        to_peek = list(earliest.values())

    own = executor is None
    pool = executor or ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {e: pool.submit(peek_properties, registry, e, peek_bytes) for e in to_peek}
        peeked: dict[ManifestEntry, ChannelProperties | str] = {}
        for entry, future in futures.items():
            try:
                peeked[entry] = future.result()
            except SkipChannel as e:
                peeked[entry] = str(e)
            except Exception as e:  # one unreadable object must not sink the batch
                logger.warning("peek failed for %s in %s: %s", entry.source_id, entry.url, e)
                peeked[entry] = f"peek failed: {type(e).__name__}: {e}"
    finally:
        if own:
            pool.shutdown()

    by_source = {e.source_id: p for e, p in peeked.items()}
    segments: list[ChannelSegment] = []
    skipped: list[SkippedChannel] = []
    for entry in entries:
        props = peeked[entry] if verify_every_day else by_source[entry.source_id]
        if isinstance(props, str):
            skipped.append(SkippedChannel(entry.url, entry.source_id, props))
        else:
            segments.append(ChannelSegment(entry, props))
    return segments, skipped
