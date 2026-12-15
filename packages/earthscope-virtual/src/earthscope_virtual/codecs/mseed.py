"""Zarr v3 ArrayBytesCodec that decodes miniSEED chunk bytes to numpy samples.

Architecture: one Zarr chunk == one byte range from one station-day miniSEED
object, covering one UTC day. The codec decodes the whole range with a single
libmseed call (:class:`pymseed.MS3TraceList`), which also merges contiguous
records into continuous segments; each segment's samples are then placed at
their offset from the chunk's start, and gaps keep the fill value. The codec
performs no I/O.

Decoding in one C call (rather than iterating ~30k records in Python) is
about 3x faster single-threaded and, because CFFI releases the GIL for the
duration of the call, scales across threads.

The grid is ``day_start + offset + i / sample_rate``: channels sample at a
sub-sample offset from the second (e.g. 19.538 ms past each 25 ms step), and
each chunk spans ``[day_start + offset, next day_start + offset)``, so
samples on that grid are placed exactly and a day's last sample stays in its
own chunk. With ``time_origin="first_sample"`` the offset is each chunk's own,
from its earliest sample (the same sample the catalog reports as
the channel-day's start, so readers can compute it without decoding); with
``"fixed"`` (arrays written before per-day origins) it is ``time_offset_ns``
for every chunk. Residual jitter is rounded to the nearest grid point.

The chunk's shape and ``chunk_duration_seconds`` fix the sample rate the
array was built for, and its dtype fixes the sample type. Records that
disagree (e.g. a channel switched from 40 to 100 Hz, or from integer to float
encoding, after the array was laid out) cannot be placed on the grid, so the
codec raises :class:`MseedLayoutError` rather than return misplaced or
silently cast samples.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pymseed import MS3TraceList
from zarr.abc.codec import ArrayBytesCodec
from zarr.core.common import parse_named_configuration

from ..conventions import sample_offset_ns

if TYPE_CHECKING:
    from typing import Self

    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.common import JSON

CODEC_NAME = "earthscope.mseed"
DEFAULT_CHUNK_DURATION_SECONDS = 86400
TIME_ORIGINS = ("fixed", "first_sample")
# Relative difference within which a record's sample rate counts as the
# array's: libmseed's own tolerance for joining records into one segment.
SAMPLE_RATE_RTOL = 1e-4


class MseedLayoutError(ValueError):
    """A chunk's records don't fit its array: a different sample rate or sample type."""


def _parse_fill_value(value: Any) -> Any:
    """Accept the JSON-serialized "NaN" / "Infinity" sentinels alongside floats."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "nan":
            return float("nan")
        if lowered in {"infinity", "inf"}:
            return float("inf")
        if lowered in {"-infinity", "-inf"}:
            return float("-inf")
    return value


def _fill_value_to_json(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


@dataclass(frozen=True)
class MseedCodec(ArrayBytesCodec):
    """Decode miniSEED records (one byte range per chunk) into a numpy array.

    Parameters
    ----------
    source_id
        FDSN source identifier of the channel this array holds. When set, any
        record from a different channel inside the chunk's byte range is
        ignored, which keeps decoding correct even when a channel's records
        are interleaved with other channels in the station-day object.
    fill_value
        Value used to pad samples not covered by any record. Defaults to the
        array's own fill value.
    chunk_duration_seconds
        Logical duration of a chunk along the time axis (one UTC day).
    time_offset_ns
        The channel's sampling offset from the chunk boundaries, in
        ``[0, sample period)``; 0 for arrays written before offsets were
        recorded. With ``time_origin="first_sample"`` it is only a fallback.
    time_origin
        ``"first_sample"``: each chunk's offset comes from its earliest sample.
        ``"fixed"`` (default, for older arrays): every chunk uses
        ``time_offset_ns``.
    """

    is_fixed_size = False

    source_id: str | None
    fill_value: Any
    chunk_duration_seconds: int
    time_offset_ns: int
    time_origin: str

    def __init__(
        self,
        *,
        source_id: str | None = None,
        fill_value: Any = None,
        chunk_duration_seconds: int = DEFAULT_CHUNK_DURATION_SECONDS,
        time_offset_ns: int = 0,
        time_origin: str = "fixed",
    ) -> None:
        if time_origin not in TIME_ORIGINS:
            raise ValueError(f"time_origin must be one of {TIME_ORIGINS}, got {time_origin!r}")
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "fill_value", _parse_fill_value(fill_value))
        object.__setattr__(self, "chunk_duration_seconds", int(chunk_duration_seconds))
        object.__setattr__(self, "time_offset_ns", int(time_offset_ns))
        object.__setattr__(self, "time_origin", time_origin)

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        _, configuration = parse_named_configuration(
            data, CODEC_NAME, require_configuration=False
        )
        return cls(**(configuration or {}))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, JSON]:
        configuration: dict[str, Any] = {
            "chunk_duration_seconds": self.chunk_duration_seconds
        }
        if self.source_id is not None:
            configuration["source_id"] = self.source_id
        if self.fill_value is not None:
            configuration["fill_value"] = _fill_value_to_json(self.fill_value)
        if self.time_offset_ns:
            configuration["time_offset_ns"] = self.time_offset_ns
        if self.time_origin != "fixed":
            configuration["time_origin"] = self.time_origin
        return {"name": CODEC_NAME, "configuration": configuration}

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        raise NotImplementedError("earthscope.mseed is a read-only codec")

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        # Decoding is one GIL-releasing libmseed call, so running it on a
        # thread lets zarr decode chunks in parallel (~2x faster than inline).
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)

    async def _encode_single(
        self, chunk_data: NDBuffer, chunk_spec: ArraySpec
    ) -> Buffer | None:
        return self._encode_sync(chunk_data, chunk_spec)

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        raise NotImplementedError("earthscope.mseed is a read-only codec")

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        np_dtype = chunk_spec.dtype.to_native_dtype()
        fill_value = self.fill_value if self.fill_value is not None else chunk_spec.fill_value
        array = np.full(chunk_spec.shape, fill_value, dtype=np_dtype)

        raw = chunk_data.as_numpy_array()
        if raw.size:
            with MS3TraceList.from_buffer(raw, unpack_data=True, sourceid=self.source_id) as traces:
                segments = [
                    (seg.starttime, seg.endtime, seg.samprate, seg.np_datasamples)
                    for trace in traces
                    for seg in trace
                    if seg.samplecnt > 0 and seg.samprate > 0
                ]
                if segments:
                    _check_layout(segments, chunk_spec.shape[0], self.chunk_duration_seconds, np_dtype, self.source_id)
                    chunk_ns = self.chunk_duration_seconds * 1_000_000_000
                    _place_segments(array, segments, _anchor(segments, chunk_ns, self._offset(segments)))
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(array)


    def _offset(self, segments: list[_Segment]) -> int:
        if self.time_origin == "fixed":
            return self.time_offset_ns
        start_ns, _, sample_rate, _ = min(segments, key=lambda seg: seg[0])
        return sample_offset_ns(start_ns, round(1e9 / sample_rate))


_Segment = tuple[int, int, float, np.ndarray]


def _check_layout(
    segments: list[_Segment], chunk_length: int, duration_s: int, dtype: np.dtype, source_id: str | None
) -> None:
    """Raise :class:`MseedLayoutError` if any segment's rate or sample type differs from the array's."""
    expected_rate = chunk_length / duration_s
    for start_ns, _, sample_rate, samples in segments:
        where = f"{source_id or 'records'} at {np.datetime64(start_ns, 'ns')}"
        if abs(sample_rate - expected_rate) > SAMPLE_RATE_RTOL * expected_rate:
            raise MseedLayoutError(
                f"{where}: sample rate is {sample_rate:g} Hz, but the array holds "
                f"{expected_rate:g} Hz ({chunk_length} samples per {duration_s} s). "
                "The channel's sample rate changed after the array was laid out; "
                "re-ingest these days into a separate array."
            )
        if samples.dtype != dtype:
            raise MseedLayoutError(
                f"{where}: samples decode as {samples.dtype}, but the array holds {dtype}. "
                "The channel's encoding changed after the array was laid out; "
                "re-ingest these days into a separate array."
            )


def _anchor(segments: list[_Segment], chunk_ns: int, offset_ns: int = 0) -> int:
    """Start of the chunk window (``k * chunk_ns + offset_ns``) that the segments cover most.

    Station-day objects can carry a little spill-over from the neighbouring
    days, and a segment may start just before midnight and run all day, so
    weight each window by how much of each segment falls inside it.
    """
    coverage: dict[int, int] = {}
    for start, end, _, _ in segments:
        start, end = start - offset_ns, end - offset_ns
        for window in range(start // chunk_ns, end // chunk_ns + 1):
            lo, hi = max(start, window * chunk_ns), min(end, (window + 1) * chunk_ns)
            coverage[window] = coverage.get(window, 0) + max(0, hi - lo) + 1
    return max(coverage, key=coverage.__getitem__) * chunk_ns + offset_ns


def _place_segments(array: np.ndarray, segments: list[_Segment], chunk_start_ns: int) -> None:
    """Copy each segment's samples to its offset from ``chunk_start_ns``, clipped to the chunk."""
    chunk_length = array.shape[0]
    for start_ns, _, sample_rate, samples in segments:
        start = round((start_ns - chunk_start_ns) * sample_rate / 1e9)
        end = start + samples.size
        if end <= 0 or start >= chunk_length:
            continue
        src_start = max(0, -start)
        src_end = samples.size - max(0, end - chunk_length)
        array[max(0, start) : min(end, chunk_length)] = samples[src_start:src_end]
