"""Build VirtualiZarr manifest arrays and groups from channel segments.

Layout: ``/<network>/<station>/<location>.<channel>``. Each leaf group holds

* ``trace``: one chunk per UTC day, each a byte range in that day's
  station-day object, decoded by the ``earthscope.mseed`` codec;
* ``day_times``: each channel-day's first and last sample time and hour
  marks (from the manifest / catalog entry);
* ``day_catalog``: each channel-day's catalog discontinuity count and
  time-order flag (-1 where unknown);

plus leaf attributes recording the time-axis origin and spacing; the reader
builds its lazy time index from these (see :mod:`earthscope_virtual.conventions`).
Leaves written before per-day origins have a ``time`` array instead: int64
epoch nanoseconds, one 8-byte inlined header per chunk, expanded by the
``earthscope.synthetic_time`` codec.

Each day's chunk starts at that day's sampling offset, not exactly at
midnight, so timestamps match the real sample times.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
from virtualizarr.manifests import ChunkManifest, ManifestArray, ManifestGroup
from virtualizarr.manifests.manifest import INLINED_CHUNK_PATH, MISSING_CHUNK_PATH
from virtualizarr.manifests.utils import create_v3_array_metadata

from earthscope_virtual.codecs import MSEED_CODEC_NAME, SYNTHETIC_TIME_CODEC_NAME
from earthscope_virtual.codecs.synthetic_time import encode_header
from earthscope_virtual.conventions import (
    CATALOG_FIELD_DIM,
    CATALOG_FIELDS,
    CATALOG_UNKNOWN,
    DAY_CATALOG_ARRAY,
    DAY_DIM,
    DAY_TIMES_ARRAY,
    FIRST_MARK,
    HOUR_MARK0,
    HOURS_PER_DAY,
    LAST_MARK,
    LEAF_DT_ATTR,
    LEAF_T0_ATTR,
    MARK_DIM,
    DISCONTINUITIES,
    N_MARKS,
    TIME_ATTRS,
    TIME_ORDERED,
    day_origin_ns,
    hour_marks_ns,
)

from .._time import SECONDS_PER_DAY, TimeGrid, day_start_ns
from .segments import ChannelSegment, SkippedChannel

__all__ = [
    "LEAF_DT_ATTR",
    "LEAF_T0_ATTR",
    "ChannelSeries",
    "ChannelSpec",
    "build_channel_group",
    "build_day_catalog_array",
    "build_day_times_array",
    "build_hierarchy",
    "build_time_array",
    "build_trace_array",
    "day_catalog_values",
    "day_times_values",
    "group_channels",
    "leaf_attributes",
]

DAY_DTYPE = np.dtype("datetime64[ns]")
DAY_TIMES_ATTRS: dict[str, Any] = {
    "long_name": "first sample, last sample and hour marks of each channel-day",
    "marks": ["first", "last", *(f"hour_{h:02d}" for h in range(HOURS_PER_DAY))],
}
CATALOG_DTYPE = np.dtype("int32")
DAY_CATALOG_ATTRS: dict[str, Any] = {
    "long_name": "the EarthScope catalog's discontinuity count and time-order flag of each channel-day",
    "fields": list(CATALOG_FIELDS),
    "unknown": CATALOG_UNKNOWN,
}


@dataclass(frozen=True)
class ChannelSpec:
    """The time-invariant properties of one channel's Zarr arrays."""

    source_id: str
    network: str
    station: str
    location: str
    channel: str
    sample_rate: float
    grid: TimeGrid
    dtype: str
    time_offset_ns: int = 0  # default sampling offset from each day's start, in [0, grid.dt_ns)
    # Per-day origins (data_start arrays, codec time_origin="first_sample"); False
    # only when appending to arrays written before them.
    per_day_origins: bool = True

    @classmethod
    def from_segment(cls, segment: ChannelSegment) -> ChannelSpec:
        return cls(
            source_id=segment.source_id,
            network=segment.entry.network,
            station=segment.entry.station,
            location=segment.entry.location,
            channel=segment.entry.channel,
            sample_rate=segment.properties.sample_rate,
            grid=segment.grid,
            dtype=segment.dtype,
            time_offset_ns=segment.properties.time_offset_ns,
        )

    @property
    def key(self) -> str:
        return f"{self.location}.{self.channel}"

    @property
    def path(self) -> str:
        return f"{self.network}/{self.station}/{self.key}"

    @property
    def fill_value(self) -> int | float:
        dtype = np.dtype(self.dtype)
        if np.issubdtype(dtype, np.integer):
            return int(np.iinfo(dtype).min)
        return float("nan")

    def day_origin_ns(self, day: date, segment: ChannelSegment | None = None) -> int:
        """Time of slot 0 of ``day``'s chunk: from the day's first sample when known."""
        first = segment.entry.start_ns if segment is not None and self.per_day_origins else None
        return day_origin_ns(day_start_ns(day), first, self.grid.dt_ns, self.time_offset_ns)

    def matches(self, segment: ChannelSegment) -> bool:
        """Whether ``segment`` can be stored in this channel's arrays.

        A different sampling offset still fits (its samples are rounded to
        the nearest grid point); see :attr:`time_offset_ns`.
        """
        return (
            segment.source_id == self.source_id
            and segment.grid == self.grid
            and segment.dtype == self.dtype
        )


def leaf_attributes(spec: ChannelSpec, t0_ns: int) -> dict[str, Any]:
    return {LEAF_T0_ATTR: t0_ns, LEAF_DT_ATTR: spec.grid.dt_ns}


def trace_description(spec: ChannelSpec) -> dict[str, str]:
    """``trace``'s descriptive attributes: ``long_name``, and ``units`` for integer traces.

    Integer encodings are raw digitizer counts; float ones may already be in
    physical units, which only the channel's response says, so they get none.
    """
    description = {"long_name": f"{spec.network}.{spec.station}.{spec.location}.{spec.channel} samples"}
    if np.issubdtype(np.dtype(spec.dtype), np.integer):
        description["units"] = "counts"
    return description


def build_trace_array(
    spec: ChannelSpec,
    start: date,
    n_days: int,
    segments: Mapping[date, ChannelSegment],
    *,
    attributes: Mapping[str, Any] | None = None,
) -> ManifestArray:
    """Virtual ``trace`` array whose chunk ``i`` is day ``start + i``; absent days are missing chunks."""
    paths = np.full(n_days, MISSING_CHUNK_PATH, dtype=np.dtypes.StringDType())
    offsets = np.zeros(n_days, dtype=np.uint64)
    lengths = np.zeros(n_days, dtype=np.uint64)
    for day, segment in segments.items():
        i = (day - start).days
        if not 0 <= i < n_days:
            raise ValueError(f"segment for {day} lies outside [{start}, +{n_days} days)")
        if not spec.matches(segment):
            raise ValueError(f"segment {segment.source_id} on {day} does not match {spec}")
        paths[i] = segment.url
        offsets[i] = segment.offset
        lengths[i] = segment.length
    manifest = ChunkManifest.from_arrays(
        paths=paths, offsets=offsets, lengths=lengths, validate_paths=False
    )

    fill_value = spec.fill_value
    # `_FillValue` as an attribute opts integer arrays into xarray's CF masking
    # on read: they decode to float64 with NaN in gaps. Float traces already
    # hold NaN in gaps (the zarr fill value) and must not carry it: xarray
    # expects a float `_FillValue` attribute to be base64-encoded.
    integer = np.issubdtype(np.dtype(spec.dtype), np.integer)
    attrs = {
        **({"_FillValue": fill_value} if integer else {}),
        **trace_description(spec),
        "sample_rate": spec.sample_rate,
        "fdsn_source_id": spec.source_id,
        "network": spec.network,
        "station": spec.station,
        "location": spec.location,
        "channel": spec.channel,
        **(attributes or {}),
    }
    metadata = create_v3_array_metadata(
        shape=(n_days * spec.grid.samples_per_day,),
        data_type=np.dtype(spec.dtype),
        chunk_shape=(spec.grid.samples_per_day,),
        fill_value=fill_value,
        codecs=[
            {
                "name": MSEED_CODEC_NAME,
                "configuration": {
                    "source_id": spec.source_id,
                    "chunk_duration_seconds": SECONDS_PER_DAY,
                    **({"time_offset_ns": spec.time_offset_ns} if spec.time_offset_ns else {}),
                    **({"time_origin": "first_sample"} if spec.per_day_origins else {}),
                },
            }
        ],
        dimension_names=["time"],
        attributes=attrs,
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest)


def build_time_array(
    spec: ChannelSpec, start: date, n_days: int, segments: Mapping[date, ChannelSegment] | None = None
) -> ManifestArray:
    """Lazy int64-nanosecond ``time`` array: one inlined 8-byte origin per daily chunk."""
    segments = segments or {}
    days = [start + timedelta(days=i) for i in range(n_days)]
    inlined: dict[tuple[int, ...], bytes] = {
        (i,): encode_header(spec.day_origin_ns(day, segments.get(day))) for i, day in enumerate(days)
    }
    manifest = ChunkManifest.from_arrays(
        paths=np.full(n_days, INLINED_CHUNK_PATH, dtype=np.dtypes.StringDType()),
        offsets=np.zeros(n_days, dtype=np.uint64),
        lengths=np.full(n_days, 8, dtype=np.uint64),
        inlined=inlined,
        validate_paths=False,
    )
    metadata = create_v3_array_metadata(
        shape=(n_days * spec.grid.samples_per_day,),
        data_type=np.dtype("int64"),
        chunk_shape=(spec.grid.samples_per_day,),
        fill_value=0,
        codecs=[{"name": SYNTHETIC_TIME_CODEC_NAME, "configuration": {"dt_ns": spec.grid.dt_ns}}],
        dimension_names=["time"],
        attributes=dict(TIME_ATTRS),
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest)


def day_times_values(
    start: date, n_days: int, segments: Mapping[date, ChannelSegment]
) -> np.ndarray:
    """``day_times`` for days ``[start, start + n_days)``: ``(n_days, N_MARKS)``, NaT where unknown.

    Columns: first sample, last sample, then the 24 hour marks (from the
    entry's record start times, e.g. the catalog's hourly index; NaT without).
    """
    values = np.full((n_days, N_MARKS), np.datetime64("NaT"), dtype=DAY_DTYPE)
    for day, segment in segments.items():
        i = (day - start).days
        if not 0 <= i < n_days:
            continue
        entry = segment.entry
        if entry.start_ns is not None:
            values[i, FIRST_MARK] = np.datetime64(entry.start_ns, "ns")
        if entry.end_ns is not None:
            values[i, LAST_MARK] = np.datetime64(entry.end_ns, "ns")
        if entry.marks:
            marks = hour_marks_ns(day_start_ns(day), entry.marks)
            values[i, HOUR_MARK0:] = [np.datetime64("NaT") if m is None else np.datetime64(m, "ns") for m in marks]
    return values


def day_catalog_values(
    start: date, n_days: int, segments: Mapping[date, ChannelSegment]
) -> np.ndarray:
    """``day_catalog`` for days ``[start, start + n_days)``: ``(n_days, 2)`` int32, -1 where unknown."""
    values = np.full((n_days, len(CATALOG_FIELDS)), CATALOG_UNKNOWN, dtype=CATALOG_DTYPE)
    for day, segment in segments.items():
        i = (day - start).days
        if not 0 <= i < n_days:
            continue
        entry = segment.entry
        if entry.discontinuities is not None:
            values[i, DISCONTINUITIES] = entry.discontinuities
        if entry.time_ordered is not None:
            values[i, TIME_ORDERED] = int(entry.time_ordered)
    return values


def build_day_catalog_array(
    start: date, n_days: int, segments: Mapping[date, ChannelSegment]
) -> ManifestArray:
    """``day_catalog`` as a single inlined chunk (for in-memory stores)."""
    values = day_catalog_values(start, n_days, segments)
    manifest = ChunkManifest.from_arrays(
        paths=np.full((1, 1), INLINED_CHUNK_PATH, dtype=np.dtypes.StringDType()),
        offsets=np.zeros((1, 1), dtype=np.uint64),
        lengths=np.array([[values.nbytes]], dtype=np.uint64),
        inlined={(0, 0): values.astype("<i4").tobytes()},
        validate_paths=False,
    )
    metadata = create_v3_array_metadata(
        shape=values.shape,
        data_type=CATALOG_DTYPE,
        chunk_shape=values.shape,
        fill_value=CATALOG_UNKNOWN,
        codecs=[{"name": "bytes", "configuration": {"endian": "little"}}],
        dimension_names=[DAY_DIM, CATALOG_FIELD_DIM],
        attributes=dict(DAY_CATALOG_ATTRS),
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest)


def build_day_times_array(
    start: date, n_days: int, segments: Mapping[date, ChannelSegment]
) -> ManifestArray:
    """``day_times`` as a single inlined chunk (for in-memory stores)."""
    values = day_times_values(start, n_days, segments)
    manifest = ChunkManifest.from_arrays(
        paths=np.full((1, 1), INLINED_CHUNK_PATH, dtype=np.dtypes.StringDType()),
        offsets=np.zeros((1, 1), dtype=np.uint64),
        lengths=np.array([[values.nbytes]], dtype=np.uint64),
        inlined={(0, 0): values.astype("<M8[ns]").tobytes()},
        validate_paths=False,
    )
    metadata = create_v3_array_metadata(
        shape=(n_days, N_MARKS),
        data_type=DAY_DTYPE,
        chunk_shape=(n_days, N_MARKS),
        fill_value=np.datetime64("NaT", "ns"),
        codecs=[{"name": "bytes", "configuration": {"endian": "little"}}],
        dimension_names=[DAY_DIM, MARK_DIM],
        attributes=dict(DAY_TIMES_ATTRS),
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest)


def build_channel_group(
    spec: ChannelSpec,
    start: date,
    n_days: int,
    segments: Mapping[date, ChannelSegment],
    *,
    t0_ns: int | None = None,
    attributes: Mapping[str, Any] | None = None,
    day_arrays: bool = True,
) -> ManifestGroup:
    """Leaf group covering days ``[start, start + n_days)``.

    ``t0_ns`` is the time origin recorded in the leaf attributes. It defaults
    to the start of ``start`` plus the channel's default offset; pass the
    existing origin when the group will be appended to an array that begins
    earlier. ``day_arrays=False`` leaves out ``day_times`` and ``day_catalog``
    (Icechunk ingest writes them natively). Only leaves written before per-day origins have a
    ``time`` array; it is built here when appending to one.
    """
    if n_days < 1:
        raise ValueError(f"n_days must be at least 1, got {n_days}")
    arrays = {"trace": build_trace_array(spec, start, n_days, segments, attributes=attributes)}
    if not spec.per_day_origins:
        arrays["time"] = build_time_array(spec, start, n_days, segments)
    elif day_arrays:
        arrays[DAY_TIMES_ARRAY] = build_day_times_array(start, n_days, segments)
        arrays[DAY_CATALOG_ARRAY] = build_day_catalog_array(start, n_days, segments)
    return ManifestGroup(
        arrays=arrays,
        attributes=leaf_attributes(spec, day_start_ns(start) + spec.time_offset_ns if t0_ns is None else t0_ns),
    )


def build_hierarchy(
    leaves: Iterable[tuple[ChannelSpec, ManifestGroup]],
    attributes: Mapping[str, Any] | None = None,
) -> ManifestGroup:
    """Nest leaf groups under ``/<network>/<station>/<location>.<channel>``."""
    tree: dict[str, dict[str, dict[str, ManifestGroup]]] = {}
    for spec, leaf in leaves:
        tree.setdefault(spec.network, {}).setdefault(spec.station, {})[spec.key] = leaf
    return ManifestGroup(
        groups={
            net: ManifestGroup(
                groups={sta: ManifestGroup(groups=dict(chans)) for sta, chans in sorted(stations.items())}
            )
            for net, stations in sorted(tree.items())
        },
        attributes=dict(attributes or {}),
    )


@dataclass(frozen=True)
class ChannelSeries:
    """One channel's segments over a window, all sharing one :class:`ChannelSpec`."""

    spec: ChannelSpec
    segments: dict[date, ChannelSegment]


def group_channels(
    segments: Sequence[ChannelSegment],
) -> tuple[list[ChannelSeries], list[SkippedChannel]]:
    """Group segments by channel.

    A channel's spec (sample rate, dtype) is taken from its earliest day; days
    that disagree cannot share the same arrays and are returned as skipped.
    """
    by_source: dict[str, dict[date, ChannelSegment]] = {}
    for segment in segments:
        by_source.setdefault(segment.source_id, {})[segment.day] = segment

    series: list[ChannelSeries] = []
    skipped: list[SkippedChannel] = []
    for source_id in sorted(by_source):
        days = dict(sorted(by_source[source_id].items()))
        spec = ChannelSpec.from_segment(next(iter(days.values())))
        kept = {}
        for day, segment in days.items():
            if spec.matches(segment):
                kept[day] = segment
            else:
                skipped.append(
                    SkippedChannel(
                        segment.url,
                        source_id,
                        f"sample rate/dtype changed to {segment.properties.sample_rate} Hz/"
                        f"{segment.dtype} (array is {spec.sample_rate} Hz/{spec.dtype})",
                    )
                )
        series.append(ChannelSeries(spec, kept))
    return series, skipped
