"""An xarray index for a time axis that is regular within each chunk.

Each index chunk (one channel-day, or one hour of it) holds ``per_chunk``
samples spaced ``dt_ns`` apart, starting at its own *origin*: its start plus
the sub-sample offset at which the channel sampled then (see
:mod:`earthscope_virtual.conventions`). Global slot ``g`` lies in chunk
``g // per_chunk`` at ``origins[g // per_chunk] + (g % per_chunk) * dt_ns``.

The index stores only the per-chunk origins (8 bytes per day or hour) and answers
``.sel`` with a binary search over them plus arithmetic, so the time
coordinate stays a lazy dask array and nothing is decoded to select. Origins
increase strictly (an offset is less than one sample period), so the axis is
monotonic.

``block`` is the dask chunk length in samples (a whole number of days); the
emitted coordinate breaks at the same boundaries as the data, also after
slicing.

Like :class:`RegularTimeIndex`, ``method="nearest"`` is not implemented, a
scalar label selects the sample at or before it, and integer / stepped
``isel`` drops the index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping

import numpy as np
import pandas as pd
from xarray import Index, Variable
from xarray.core.indexing import IndexSelResult

_TIME_ATTRS = {"units": "nanoseconds since 1970-01-01T00:00:00", "calendar": "proleptic_gregorian"}


@dataclass(frozen=True, eq=False)
class ChunkedTimeIndex(Index):
    """xarray index for a time axis made of regular chunks with their own origins."""

    origins: np.ndarray  # int64 ns, time of slot 0 of each index chunk
    dt_ns: int
    per_chunk: int  # samples per index chunk (a day or an hour)
    start: int = 0  # global slot of position 0 (after slicing)
    n: int | None = None  # length; default: every slot of every chunk
    dim: str = "time"
    block: int | None = None  # dask chunk length in samples

    def __post_init__(self) -> None:
        origins = np.asarray(self.origins, dtype="int64")
        object.__setattr__(self, "origins", origins)
        if self.n is None:
            object.__setattr__(self, "n", origins.size * self.per_chunk - self.start)
        if self.dt_ns <= 0 or self.per_chunk <= 0:
            raise ValueError("dt_ns and per_chunk must be positive")
        if self.start < 0 or self.start + self.size > origins.size * self.per_chunk:
            raise ValueError("slots out of range of the chunk origins")
        if origins.size > 1 and np.any(np.diff(origins) <= 0):
            raise ValueError("chunk origins must increase")

    @property
    def size(self) -> int:
        assert self.n is not None
        return self.n

    @property
    def t0_ns(self) -> int:
        """Time of the first sample."""
        return self._slot_time(self.start)

    def _slot_time(self, slot: int) -> int:
        chunk, k = divmod(slot, self.per_chunk)
        return int(self.origins[chunk]) + k * self.dt_ns

    # ------------------------------------------------------------------
    # coordinate
    # ------------------------------------------------------------------

    def _dask_chunks(self) -> tuple[int, ...]:
        n = self.size
        if n == 0:
            return (0,)
        block = self.block or self.per_chunk
        first = min(block - self.start % block, n)
        sizes = [first]
        remaining = n - first
        sizes += [block] * (remaining // block)
        if remaining % block:
            sizes.append(remaining % block)
        return tuple(sizes)

    @cached_property
    def _time_data(self) -> Any:
        """The coordinate's dask array, built once per index (xarray re-creates variables on every copy)."""
        import dask.array as da
        from dask.base import tokenize

        # A hand-built graph, one task per dask chunk: about 3x cheaper than
        # map_blocks, which matters when opening tens of thousands of leaves.
        sizes = self._dask_chunks()
        name = "time-" + tokenize(self.origins.tobytes(), self.start, self.per_chunk, self.dt_ns, sizes)
        firsts = np.cumsum((0, *sizes[:-1]))
        graph = {
            (name, i): (_slot_times, self.start + int(lo), int(n), self.origins, self.per_chunk, self.dt_ns)
            for i, (lo, n) in enumerate(zip(firsts, sizes))
        }
        return da.Array(graph, name, chunks=(sizes,), dtype="datetime64[ns]", meta=np.array([], dtype="datetime64[ns]"))

    def create_variables(self, variables: Mapping[Any, Variable] | None = None) -> dict[Any, Variable]:
        name, attrs, encoding = self.dim, dict(_TIME_ATTRS), {}
        for vname, var in (variables or {}).items():
            if vname == self.dim or var.dims == (self.dim,):
                name, attrs, encoding = vname, {**attrs, **var.attrs}, dict(var.encoding)
                break
        return {name: Variable((self.dim,), self._time_data, attrs=attrs, encoding=encoding)}

    @classmethod
    def from_variables(cls, variables: Mapping[Any, Variable], *, options: Mapping[str, Any]) -> ChunkedTimeIndex:
        raise NotImplementedError("build a ChunkedTimeIndex directly, or open stores with earthscope_virtual's openers")

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------

    def _chunk_of(self, t_ns: int) -> int:
        """Index of the last chunk whose origin is at or before ``t_ns`` (-1 if none)."""
        return int(np.searchsorted(self.origins, t_ns, side="right")) - 1

    def _first_slot_at_or_after(self, t_ns: int) -> int:
        chunk = self._chunk_of(t_ns)
        if chunk < 0:
            return 0
        k = -(-(t_ns - int(self.origins[chunk])) // self.dt_ns)
        return (chunk + 1) * self.per_chunk if k >= self.per_chunk else chunk * self.per_chunk + k

    def _slot_after_last_at_or_before(self, t_ns: int) -> int:
        chunk = self._chunk_of(t_ns)
        if chunk < 0:
            return 0
        k = min((t_ns - int(self.origins[chunk])) // self.dt_ns, self.per_chunk - 1)
        return chunk * self.per_chunk + k + 1

    def _position(self, label: Any) -> int:
        t_ns = _label_ns(label)
        chunk = self._chunk_of(t_ns)
        k = (t_ns - int(self.origins[chunk])) // self.dt_ns if chunk >= 0 else -1
        pos = chunk * self.per_chunk + k - self.start
        if chunk < 0 or k >= self.per_chunk or not 0 <= pos < self.size:
            raise KeyError(f"time label {label!r} is outside the index")
        return int(pos)

    def _clamp(self, slot: int) -> int:
        return max(0, min(self.size, slot - self.start))

    def sel(self, labels: dict[Any, Any], method: str | None = None, tolerance: Any = None) -> IndexSelResult:
        if method is not None:
            raise NotImplementedError("ChunkedTimeIndex does not support `method=`; pass a label or a slice")
        if len(labels) != 1:
            raise ValueError(f"expected one label, got {labels!r}")
        coord, label = next(iter(labels.items()))
        if isinstance(label, slice):
            start = 0 if label.start is None else self._clamp(self._first_slot_at_or_after(_label_range_ns(label.start)[0]))
            stop = self.size if label.stop is None else self._clamp(
                self._slot_after_last_at_or_before(_label_range_ns(label.stop)[1])
            )
            return IndexSelResult({coord: slice(start, max(start, stop))})
        if isinstance(label, (list, np.ndarray)):
            arr = np.asarray(label)
            if arr.ndim == 0:
                return IndexSelResult({coord: self._position(arr.item())})
            positions = np.fromiter((self._position(x) for x in arr.ravel()), dtype=np.int64, count=arr.size)
            return IndexSelResult({coord: positions.reshape(arr.shape)})
        return IndexSelResult({coord: self._position(label)})

    def isel(self, indexers: Mapping[Any, Any]) -> ChunkedTimeIndex | None:
        if len(indexers) != 1:
            return None
        ind = next(iter(indexers.values()))
        if not isinstance(ind, slice):
            return None
        start, stop, step = ind.indices(self.size)
        if step != 1:
            return None
        return ChunkedTimeIndex(
            origins=self.origins,
            dt_ns=self.dt_ns,
            per_chunk=self.per_chunk,
            start=self.start + start,
            n=max(0, stop - start),
            dim=self.dim,
            block=self.block,
        )

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    def equals(self, other: Index, **kwargs: Any) -> bool:
        if not isinstance(other, ChunkedTimeIndex):
            return False
        if (self.dt_ns, self.per_chunk, self.size, self.dim) != (other.dt_ns, other.per_chunk, other.size, other.dim):
            return False
        if self.size == 0:
            return True
        return self.t0_ns == other.t0_ns and np.array_equal(self._origins_used(), other._origins_used())

    def _origins_used(self) -> np.ndarray:
        first = self.start // self.per_chunk
        last = (self.start + self.size - 1) // self.per_chunk
        return self.origins[first : last + 1]

    def to_pandas_index(self) -> pd.DatetimeIndex:
        """Materialize every timestamp (explicit opt-in: this is n x 8 bytes)."""
        return pd.DatetimeIndex(_slot_times(self.start, self.size, self.origins, self.per_chunk, self.dt_ns))

    def __repr__(self) -> str:
        if self.size == 0:
            return f"ChunkedTimeIndex(empty, dt={pd.Timedelta(self.dt_ns, unit='ns')}, dim={self.dim!r})"
        t0 = pd.Timestamp(self.t0_ns, unit="ns")
        t1 = pd.Timestamp(self._slot_time(self.start + self.size - 1), unit="ns")
        return (
            f"ChunkedTimeIndex({t0.isoformat()} .. {t1.isoformat()}, dt={pd.Timedelta(self.dt_ns, unit='ns')}, "
            f"n={self.size}, chunks={len(self._origins_used())}, dim={self.dim!r})"
        )


def _slot_times(first: int, n: int, origins: np.ndarray, per_chunk: int, dt_ns: int) -> np.ndarray:
    """Times of the ``n`` consecutive slots from ``first``: one arange per index chunk touched."""
    out = np.empty(n, dtype="int64")
    pos, slot = 0, first
    while pos < n:
        chunk, k = divmod(slot, per_chunk)
        take = min(per_chunk - k, n - pos)
        out[pos : pos + take] = np.arange(take, dtype="int64")
        out[pos : pos + take] *= dt_ns
        out[pos : pos + take] += int(origins[chunk]) + k * dt_ns
        pos += take
        slot += take
    return out.view("datetime64[ns]")


def _label_ns(label: Any) -> int:
    if isinstance(label, np.str_):
        label = str(label)
    return int(np.datetime64(label).astype("datetime64[ns]").astype("int64"))


def _label_range_ns(label: Any) -> tuple[int, int]:
    """``(left, right)`` ns for ``label`` with pandas partial-string semantics.

    ``"2024-10-02T06:30:05"`` covers that whole second; a full-precision
    timestamp is a single instant.
    """
    if isinstance(label, np.str_):
        label = str(label)
    if isinstance(label, str):
        try:
            period = pd.Period(label)
            left = int(period.start_time.asm8.astype("datetime64[ns]").astype("int64"))
            right = int(period.end_time.asm8.astype("datetime64[ns]").astype("int64"))
            return left, right
        except (ValueError, pd.errors.OutOfBoundsDatetime):
            pass
    ns = _label_ns(label)
    return ns, ns


def auto_days_per_chunk(per_chunk: int, target_samples: int = 2**24) -> int:
    """Days per dask chunk so a chunk holds about ``target_samples`` samples (at least one day)."""
    return max(1, math.floor(target_samples / per_chunk))
