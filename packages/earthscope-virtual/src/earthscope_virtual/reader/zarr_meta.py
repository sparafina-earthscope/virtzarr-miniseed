"""Open leaves straight from their Zarr metadata, without :func:`xarray.open_dataset`.

:func:`open_lazy_datatree_parallel_zarr_meta` returns what
:func:`~earthscope_virtual.reader.open.open_lazy_datatree_parallel` returns,
but builds each leaf's dataset itself: one event loop reads every leaf's group
and array metadata (in memory for an Icechunk session) and its ``day_times``
(one manifest fetch per leaf on a fresh session) with zarr's async API, and
``trace`` becomes a dask array over the zarr array. That skips xarray's backend
machinery, which is most of the per-leaf CPU time when opening many thousands
of leaves.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr
import zarr
import zarr.api.asynchronous

from ..conventions import DAY_TIMES_ARRAY, LEGACY_DAY_START_ARRAY
from .open import (
    _INDEX_VARIABLES,
    DaysPerChunk,
    TraceDType,
    _check_days_per_chunk,
    _check_trace_dtype,
    _discover_leaves,
    _run_sync,
    _store_token,
    build_time_index,
)


def open_lazy_datatree_parallel_zarr_meta(
    store: Any,
    *,
    group: str = "",
    paths: Iterable[str] | None = None,
    concurrency: int = 64,
    trace_dtype: TraceDType = "float64",
    days_per_chunk: DaysPerChunk = "auto",
) -> xr.DataTree:
    """Like :func:`~earthscope_virtual.reader.open.open_lazy_datatree_parallel`, built from Zarr metadata directly.

    Same parameters and result: one leaf per channel with a lazy ``time``
    coordinate (:class:`~earthscope_virtual.ChunkedTimeIndex`) and a dask-backed
    ``trace`` decoded per ``trace_dtype``. ``concurrency`` bounds the leaves
    being read at once.
    """
    _check_trace_dtype(trace_dtype)
    _check_days_per_chunk(days_per_chunk)
    leaf_paths: list[str] | None = None
    if paths is not None:
        if group:
            raise TypeError("pass group or paths, not both")
        leaf_paths = sorted({p.strip("/") for p in paths})
        if not leaf_paths:
            raise ValueError("paths is empty")
    return _run_sync(
        _open(store, group.strip("/"), leaf_paths, concurrency, trace_dtype, days_per_chunk)
    )


async def _open(
    store: Any,
    group: str,
    leaf_paths: list[str] | None,
    concurrency: int,
    trace_dtype: TraceDType,
    days_per_chunk: DaysPerChunk,
) -> xr.DataTree:
    sem = asyncio.Semaphore(concurrency)
    token = _store_token(store)
    if leaf_paths is None:
        leaf_paths = await _discover_leaves(store, group, sem)
        if not leaf_paths:
            raise ValueError(f"no earthscope_virtual leaves found under {group or '/'!r}")

    async def open_leaf(path: str) -> tuple[str, xr.Dataset]:
        async with sem:
            leaf = await zarr.api.asynchronous.open_group(store=store, path=path, mode="r")
            arrays = {name: a async for name, a in leaf.arrays()}
            table: np.ndarray | None = None
            if DAY_TIMES_ARRAY in arrays:
                table = np.asarray(await arrays[DAY_TIMES_ARRAY].getitem(slice(None)))
            elif LEGACY_DAY_START_ARRAY in arrays:
                table = np.asarray(await arrays[LEGACY_DAY_START_ARRAY].getitem(slice(None)))[:, None]
        return path, _leaf_dataset(path, dict(leaf.attrs), arrays, table, token, trace_dtype, days_per_chunk)

    pairs = await asyncio.gather(*(open_leaf(p) for p in leaf_paths))
    return xr.DataTree.from_dict({f"/{path}": ds for path, ds in pairs})


def _leaf_dataset(
    path: str,
    attrs: dict[str, Any],
    arrays: dict[str, Any],
    table: np.ndarray | None,
    token: str,
    trace_dtype: TraceDType,
    days_per_chunk: DaysPerChunk,
) -> xr.Dataset:
    trace = arrays.get("trace")
    if trace is None:
        raise ValueError(f"leaf {path!r} has no trace array")
    index = build_time_index(
        attrs, trace.shape[0], trace.chunks[0], table, leaf_path=path, days_per_chunk=days_per_chunk
    )
    block = index.block or trace.chunks[0]
    variables = {}
    for name, array in arrays.items():
        if name in _INDEX_VARIABLES:
            continue
        variables[name] = _variable(
            name, zarr.Array(array), f"{token}-{path}", block, trace_dtype if name == "trace" else None
        )
    ds = xr.Dataset(variables, attrs=attrs)
    return ds.assign_coords(xr.Coordinates.from_xindex(index))


def _variable(name: str, array: zarr.Array, token: str, time_block: int, trace_dtype: TraceDType) -> xr.Variable:
    """A dask-backed variable over ``array``, decoded like the xarray-based openers decode ``trace``."""
    dims = tuple(array.metadata.dimension_names or (f"dim_{i}" for i in range(array.ndim)))  # type: ignore[union-attr]
    chunks = tuple(time_block if dim == "time" else c for dim, c in zip(dims, array.chunks))
    attrs = dict(array.attrs)
    encoding: dict[str, Any] = {
        "chunks": array.chunks,
        "preferred_chunks": dict(zip(dims, array.chunks)),
        "dtype": array.dtype,
    }
    fill = attrs.get("_FillValue")
    if trace_dtype is None:
        source: Any = array
    else:
        attrs.pop("_FillValue", None)
        # Float traces have no fill attribute (gaps are already NaN); "float64"
        # keeps their stored dtype, as xarray's decoding does.
        dtype = array.dtype if fill is None and trace_dtype == "float64" else np.dtype(trace_dtype)
        source = array if dtype == array.dtype else _Decoded(array, fill, dtype)
        if fill is not None and trace_dtype == "float32":
            encoding = {}  # as the other openers: the cast drops the encoding
        elif fill is not None:
            encoding["_FillValue"] = fill
    data = da.from_array(
        source, chunks=chunks, name=f"open_dataset-{token}-{name}-{time_block}-{trace_dtype}", lock=False,
        meta=np.empty((0,) * array.ndim, dtype=source.dtype),
    )
    return xr.Variable(dims, data, attrs=attrs, encoding=encoding)


class _Decoded:
    """Read-time decoding of a zarr array: cast to ``dtype``, ``fill`` to NaN.

    Wrapped by one ``da.from_array``, so decoding adds no graph layer (a
    ``map_blocks`` per leaf was the largest cost of opening many leaves).
    """

    def __init__(self, array: zarr.Array, fill: Any, dtype: np.dtype) -> None:
        self.array, self.fill, self.dtype = array, fill, dtype
        self.shape, self.ndim = array.shape, array.ndim

    def __getitem__(self, key: Any) -> np.ndarray:
        block = np.asarray(self.array[key])
        out = block.astype(self.dtype)
        if self.fill is not None:
            out[block == self.fill] = np.nan
        return out
