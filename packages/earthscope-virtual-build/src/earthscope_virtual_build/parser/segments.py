"""Turn manifest entries into channel segments ready to become Zarr arrays.

The manifest says *where* each channel's records are, but not their sample
rate or encoding, which fix the array's shape and dtype. Those come from one
small range read of the first record of a channel-day (a "peek").

How many days are peeked is set by ``verify`` (:data:`Verify`):

* ``"first"``: each channel's earliest day only; every later day is assumed
  to match it;
* ``"ends"`` (default): each channel's earliest and latest day; if they
  disagree on sample rate or dtype, or either peek fails, every day of that
  channel is peeked, so a change partway through the window is caught;
* ``"every"``: every channel-day.

Days that are not peeked take the earliest day's properties. A change that
reverts before the window ends is only caught by ``"every"``; otherwise the
trace codec refuses to decode such a day (``MseedLayoutError``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any, Literal, get_args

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

# Which channel-days to peek (see the module docstring).
Verify = Literal["first", "ends", "every"]
VERIFY_MODES: tuple[str, ...] = get_args(Verify)
DEFAULT_VERIFY: Verify = "ends"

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


_Peeked = ChannelProperties | str  # properties, or why the day is skipped


def _same_layout(a: _Peeked, b: _Peeked) -> bool:
    """Whether two peeks give the same array layout (sample rate and dtype; offsets may differ)."""
    return (
        isinstance(a, ChannelProperties)
        and isinstance(b, ChannelProperties)
        and a.grid == b.grid
        and a.dtype == b.dtype
    )


def _peek_all(
    pool: Executor, registry: ObjectStoreRegistry, entries: Iterable[ManifestEntry], peek_bytes: int
) -> dict[ManifestEntry, _Peeked]:
    futures = {e: pool.submit(peek_properties, registry, e, peek_bytes) for e in entries}
    peeked: dict[ManifestEntry, _Peeked] = {}
    for entry, future in futures.items():
        try:
            peeked[entry] = future.result()
        except SkipChannel as e:
            peeked[entry] = str(e)
        except Exception as e:  # one unreadable object must not sink the batch
            logger.warning("peek failed for %s in %s: %s", entry.source_id, entry.url, e)
            peeked[entry] = f"peek failed: {type(e).__name__}: {e}"
    return peeked


def resolve_segments(
    entries: Iterable[ManifestEntry],
    registry: ObjectStoreRegistry,
    *,
    verify: Verify = DEFAULT_VERIFY,
    verify_every_day: bool = False,
    executor: Executor | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    peek_bytes: int = DEFAULT_PEEK_BYTES,
) -> tuple[list[ChannelSegment], list[SkippedChannel]]:
    """Attach record properties to manifest entries, peeking concurrently.

    ``verify`` picks which channel-days are peeked (see the module docstring);
    ``verify_every_day=True`` is the older spelling of ``verify="every"``.
    """
    if verify_every_day:
        verify = "every"
    if verify not in VERIFY_MODES:
        raise ValueError(f"verify must be one of {VERIFY_MODES}, got {verify!r}")
    entries = list(entries)
    by_source: dict[str, list[ManifestEntry]] = {}
    for entry in entries:
        by_source.setdefault(entry.source_id, []).append(entry)
    for days in by_source.values():
        days.sort(key=lambda e: e.day)

    if verify == "every":
        to_peek = entries
    elif verify == "ends":
        to_peek = [e for days in by_source.values() for e in {days[0]: None, days[-1]: None}]
    else:
        to_peek = [days[0] for days in by_source.values()]

    own = executor is None
    pool = executor or ThreadPoolExecutor(max_workers=max_workers)
    try:
        peeked = _peek_all(pool, registry, to_peek, peek_bytes)
        if verify == "ends":
            # The ends disagree (or a peek failed): the change happened somewhere
            # in between, so look at every day of that channel.
            unsure = [
                e
                for days in by_source.values()
                if not _same_layout(peeked[days[0]], peeked[days[-1]])
                for e in days
                if e not in peeked
            ]
            if unsure:
                logger.info("peeking %d more channel-days whose first and last days disagree", len(unsure))
                peeked.update(_peek_all(pool, registry, unsure, peek_bytes))
    finally:
        if own:
            pool.shutdown()

    segments: list[ChannelSegment] = []
    skipped: list[SkippedChannel] = []
    for entry in entries:
        props = peeked.get(entry, peeked[by_source[entry.source_id][0]])
        if isinstance(props, str):
            skipped.append(SkippedChannel(entry.url, entry.source_id, props))
        else:
            segments.append(ChannelSegment(entry, props))
    return segments, skipped
