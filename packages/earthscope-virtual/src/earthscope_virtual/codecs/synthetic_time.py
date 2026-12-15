"""Zarr v3 ArrayBytesCodec that synthesizes a regular time axis on read.

Each chunk's encoded form is 8 little-endian bytes holding the chunk's start
time (epoch ns); the sample spacing ``dt_ns`` lives in the codec config.
Decoding produces ``np.arange(N) * dt_ns + chunk_start_ns``. The manifest
therefore carries 8 inlined bytes per chunk regardless of sample rate, which
keeps dask task graphs small enough to ship over ``dask.distributed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from zarr.abc.codec import ArrayBytesCodec
from zarr.core.common import parse_named_configuration

if TYPE_CHECKING:
    from typing import Self

    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.common import JSON

CODEC_NAME = "earthscope.synthetic_time"
HEADER_DTYPE = "<i8"


def encode_header(chunk_start_ns: int) -> bytes:
    """The 8-byte encoded form of a chunk starting at ``chunk_start_ns``."""
    return np.array([chunk_start_ns], dtype=HEADER_DTYPE).tobytes()


@dataclass(frozen=True)
class SyntheticTimeCodec(ArrayBytesCodec):
    """Generate an int64-nanoseconds time chunk from an 8-byte start-time header."""

    is_fixed_size = True

    dt_ns: int

    def __init__(self, *, dt_ns: int) -> None:
        if int(dt_ns) <= 0:
            raise ValueError(f"dt_ns must be positive, got {dt_ns!r}")
        object.__setattr__(self, "dt_ns", int(dt_ns))

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        _, configuration = parse_named_configuration(data, CODEC_NAME)
        return cls(**(configuration or {}))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, JSON]:
        return {"name": CODEC_NAME, "configuration": {"dt_ns": self.dt_ns}}

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        return 8

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_data, chunk_spec)

    async def _encode_single(
        self, chunk_data: NDBuffer, chunk_spec: ArraySpec
    ) -> Buffer | None:
        return self._encode_sync(chunk_data, chunk_spec)

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        # Lossy unless the input is a regular `arange(N) * dt_ns + start` grid;
        # spot-check the first stride to catch obvious misuse.
        arr = np.asarray(chunk_data.as_ndarray_like())
        if arr.dtype.kind == "M":
            arr = arr.view("int64")
        chunk_start_ns = int(arr.flat[0]) if arr.size else 0
        if arr.size > 1:
            stride = int(arr.flat[1]) - chunk_start_ns
            if stride != self.dt_ns:
                raise ValueError(
                    "synthetic_time codec can only encode regularly-spaced arrays "
                    f"at dt_ns={self.dt_ns}; got first stride {stride}"
                )
        return chunk_spec.prototype.buffer.from_bytes(encode_header(chunk_start_ns))

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        raw = chunk_data.to_bytes()
        if len(raw) < 8:
            raise ValueError(
                f"synthetic time codec expects an 8-byte chunk_start_ns header; got {len(raw)} bytes"
            )
        chunk_start_ns = int(np.frombuffer(raw[:8], dtype=HEADER_DTYPE)[0])
        out = np.arange(chunk_spec.shape[0], dtype="int64") * self.dt_ns + chunk_start_ns
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(out)
