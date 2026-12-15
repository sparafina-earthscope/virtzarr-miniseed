"""Custom xarray Index for a uniformly-spaced datetime axis.

Used in tandem with the synthetic time codec: the codec keeps the time
coordinate's *bytes* tiny (8 inlined bytes per chunk, expanded on demand);
this index keeps the time coordinate's *index* tiny (state ``t0_ns / dt_ns / n``
plus three method implementations, no materialized array).

Together, the time coordinate stays dask-backed end-to-end while
``.sel(time="2024-10-02T06:30:00")`` and ``.sel(time=slice(...))`` continue
to work in O(1).

Limitations (intentionally; documented rather than papered over):

* The axis is assumed regularly spaced. The codec already commits to this
  grid by snapping every record's start time onto ``t0_ns + i * dt_ns`` —
  see :class:`earthscope_virtual.codecs.MseedCodec`. Sub-sample clock drift
  is therefore *already* discarded at decode time; this index just exposes
  the assumption.
* ``method="nearest"`` is not implemented; selection by exact label is
  required. Out-of-range labels raise ``KeyError`` (matching ``PandasIndex``).
* Non-slice integer ``isel`` returns ``None`` so xarray falls back to its
  default indexing path; only slices give back a derived
  :class:`RegularTimeIndex`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping

import numpy as np
import pandas as pd
from xarray import Index, Variable
from xarray.core.indexing import IndexSelResult


@dataclass(frozen=True)
class RegularTimeIndex(Index):
    """xarray index for an evenly-spaced int64-nanoseconds time axis."""

    t0_ns: int
    dt_ns: int
    n: int
    dim: str = "time"
    # Time span of one data chunk (one UTC day for this library's arrays).
    # When set, the emitted coordinate's dask chunks break at the same epoch-
    # aligned boundaries as the data, including after slicing.
    chunk_ns: int | None = None

    def __post_init__(self) -> None:
        if int(self.dt_ns) <= 0:
            raise ValueError(f"dt_ns must be positive, got {self.dt_ns!r}")
        if int(self.n) < 0:
            raise ValueError(f"n must be non-negative, got {self.n!r}")

    def _dask_chunks(self) -> tuple[int, ...] | str:
        if self.chunk_ns is None or self.chunk_ns % self.dt_ns or self.n == 0:
            return "auto"
        per_chunk = self.chunk_ns // self.dt_ns
        # Chunks start at k * chunk_ns plus the channel's sampling offset,
        # which is t0's offset from the sample grid (0 for older arrays).
        rel = self.t0_ns - self.t0_ns % self.dt_ns
        # Samples before the first chunk boundary at or after t0.
        first = (-rel) % self.chunk_ns // self.dt_ns or per_chunk
        sizes = [min(first, self.n)]
        remaining = self.n - sizes[0]
        sizes += [per_chunk] * (remaining // per_chunk)
        if remaining % per_chunk:
            sizes.append(remaining % per_chunk)
        return tuple(sizes)

    @cached_property
    def _time_data(self) -> Any:
        """The coordinate's dask array, built once per index.

        xarray calls :meth:`create_variables` every time a dataset holding the
        index is copied (several times per leaf while a tree is assembled), so
        the graph is cached rather than rebuilt; one ``arange`` keeps it a
        single layer.
        """
        import dask.array as da

        stop = self.t0_ns + self.n * self.dt_ns
        return da.arange(self.t0_ns, stop, self.dt_ns, dtype="int64", chunks=self._dask_chunks()).view(
            "datetime64[ns]"
        )

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    @classmethod
    def from_variables(
        cls,
        variables: Mapping[Any, Variable],
        *,
        options: Mapping[str, Any],
    ) -> "RegularTimeIndex":
        if not options or "t0_ns" not in options or "dt_ns" not in options:
            raise ValueError(
                "RegularTimeIndex requires `t0_ns` and `dt_ns` in options "
                "(set via `ds.set_xindex(name, RegularTimeIndex, t0_ns=..., dt_ns=..., n=...)`)"
            )
        if len(variables) != 1:
            raise ValueError(
                f"RegularTimeIndex accepts exactly one variable, got {len(variables)}"
            )
        name, var = next(iter(variables.items()))
        if var.ndim != 1:
            raise ValueError(
                f"RegularTimeIndex expects a 1-D variable, got {var.ndim}-D for {name!r}"
            )
        return cls(
            t0_ns=options["t0_ns"],
            dt_ns=options["dt_ns"],
            n=options.get("n", int(var.size)),
            dim=str(var.dims[0]),
        )

    def create_variables(
        self, variables: Mapping[Any, Variable] | None = None
    ) -> dict[Any, Variable]:
        # Re-emit the time variable analytically from current index state so
        # it always matches (t0_ns, dt_ns, n) — including post-isel/sel.
        # xarray uses this output to update the coord variable; if we returned
        # the input unchanged, post-isel coords would be stale.
        ns = self._time_data

        # Preserve attrs/encoding from any source variable so CF roundtrips and
        # legacy code that reads e.g. attrs["units"] still works.
        name = self.dim
        attrs: dict[Any, Any] = {
            "units": "nanoseconds since 1970-01-01T00:00:00",
            "calendar": "proleptic_gregorian",
        }
        encoding: dict[Any, Any] = {}
        if variables:
            for vname, vvar in variables.items():
                if vname == self.dim or vvar.dims == (self.dim,):
                    attrs = {**attrs, **dict(vvar.attrs)}
                    encoding = dict(vvar.encoding)
                    name = vname
                    break

        return {name: Variable((self.dim,), ns, attrs=attrs, encoding=encoding)}

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------

    def _label_range_ns(self, label: Any) -> tuple[int, int]:
        """Return ``(left_ns, right_ns)`` for ``label`` using pandas' partial-string
        indexing rules.

        A string at second resolution like ``"2024-10-02T06:30:05"`` matches any
        timestamp within that second, so it expands to
        ``[06:30:05.000000000, 06:30:05.999999999]``. A full-precision Timestamp
        or numpy datetime64 is treated as a single instant
        (``left_ns == right_ns``).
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
                pass  # fall through to exact-instant interpretation
        ns = int(np.datetime64(label).astype("datetime64[ns]").astype("int64"))
        return ns, ns

    def _label_to_index(self, label: Any, *, clamp: bool = False) -> int:
        """Map a (full-precision) label to its exact integer position."""
        if isinstance(label, np.str_):
            label = str(label)
        ts_ns = int(
            np.datetime64(label).astype("datetime64[ns]").astype("int64")
        )
        idx = (ts_ns - self.t0_ns) // self.dt_ns
        if clamp:
            return int(max(0, min(self.n, idx)))
        if idx < 0 or idx >= self.n:
            raise KeyError(
                f"time label {label!r} (ns={ts_ns}) out of index range "
                f"[t0_ns={self.t0_ns}, n={self.n}, dt_ns={self.dt_ns}]"
            )
        return int(idx)

    def sel(
        self, labels: dict[Any, Any], method: str | None = None, tolerance: Any = None
    ) -> IndexSelResult:
        if method is not None:
            raise NotImplementedError(
                "RegularTimeIndex does not support `method=` selection; "
                "pass an exact label or a slice"
            )
        if len(labels) != 1:
            raise ValueError(f"expected one label, got {labels!r}")
        coord, label = next(iter(labels.items()))

        if isinstance(label, slice):
            # Pandas-style partial-string semantics: a string like "06:30:05"
            # expands to the entire second [05.000, 05.999_999_999]; the slice
            # is inclusive on both ends. We pick the LEFT edge of `start` and
            # the RIGHT edge of `stop` so a range like
            # ("06:30:00", "06:30:05") covers everything from the first instant
            # of 06:30:00 through the last instant of 06:30:05.
            if label.start is None:
                start = 0
            else:
                left_ns, _ = self._label_range_ns(label.start)
                # ceil((left_ns - t0) / dt): first sample whose time >= left_ns
                idx = -(-(left_ns - self.t0_ns) // self.dt_ns)
                start = max(0, min(self.n, int(idx)))
            if label.stop is None:
                stop = self.n
            else:
                _, right_ns = self._label_range_ns(label.stop)
                # floor((right_ns - t0) / dt) + 1: one past last sample <= right_ns
                idx = (right_ns - self.t0_ns) // self.dt_ns + 1
                stop = max(0, min(self.n, int(idx)))
            return IndexSelResult({coord: slice(start, stop)})

        if isinstance(label, (list, np.ndarray)):
            arr = np.asarray(label)
            if arr.ndim == 0:
                return IndexSelResult({coord: self._label_to_index(arr.item())})
            ints = np.fromiter(
                (self._label_to_index(x) for x in arr.ravel()),
                dtype=np.int64,
                count=arr.size,
            ).reshape(arr.shape)
            return IndexSelResult({coord: ints})

        return IndexSelResult({coord: self._label_to_index(label)})

    # ------------------------------------------------------------------
    # positional indexing
    # ------------------------------------------------------------------

    def isel(
        self, indexers: Mapping[Any, Any]
    ) -> "RegularTimeIndex | None":
        if len(indexers) != 1:
            return None
        _coord, ind = next(iter(indexers.items()))
        if isinstance(ind, slice):
            start, stop, step = ind.indices(self.n)
            if step <= 0:
                return None  # let xarray fall back; we don't model reversed axes
            new_n = max(0, (stop - start + step - 1) // step)
            return RegularTimeIndex(
                t0_ns=self.t0_ns + start * self.dt_ns,
                dt_ns=self.dt_ns * step,
                n=new_n,
                dim=self.dim,
                chunk_ns=self.chunk_ns,
            )
        # int / array isel: drop the index, let xarray rebuild via PandasIndex
        return None

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    def equals(self, other: Index, **kwargs: Any) -> bool:
        return (
            isinstance(other, RegularTimeIndex)
            and self.t0_ns == other.t0_ns
            and self.dt_ns == other.dt_ns
            and self.n == other.n
            and self.dim == other.dim
        )

    def to_pandas_index(self) -> pd.DatetimeIndex:
        # Materialize on demand. This is the explicit opt-in for callers that
        # need a pandas index — e.g., legacy code paths or repr.
        ns = np.arange(self.n, dtype="int64") * self.dt_ns + self.t0_ns
        return pd.DatetimeIndex(ns.view("datetime64[ns]"))

    def __repr__(self) -> str:
        t0 = pd.Timestamp(self.t0_ns, unit="ns")
        dt = pd.Timedelta(self.dt_ns, unit="ns")
        return (
            f"RegularTimeIndex(t0={t0.isoformat()}, "
            f"dt={dt}, n={self.n}, dim={self.dim!r})"
        )
