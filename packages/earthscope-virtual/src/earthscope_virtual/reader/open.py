"""Open stores built by this library as an :class:`xarray.DataTree`.

Both openers drop the stored ``time`` variable and install a
:class:`ChunkedTimeIndex` per leaf, built from the per-day and per-hour
origins in ``day_times`` (see :mod:`earthscope_virtual.conventions`), so the time
coordinate stays dask-backed and ``.sel(time=...)`` is answered with
arithmetic. xarray's default would build an eager pandas index over every
sample (~1.9 GB per channel for 14 days at 200 Hz). ``day_times`` itself is
not included in the datasets.

* :func:`open_lazy_datatree` uses xarray's stock tree walk (sequential).
* :func:`open_lazy_datatree_parallel` discovers leaves concurrently and opens
  them in a thread pool; prefer it for large trees on high-latency storage.

Both accept any zarr store: a :class:`virtualizarr.manifests.ManifestStore` or
an Icechunk session's ``store``.

``trace_dtype`` controls how ``trace`` is decoded, trading convenience for
memory (a 200 Hz channel-day is 17.28M samples):

* ``"float64"`` (default): gaps become NaN; 8 bytes per sample (138 MB/day).
* ``"float32"``: gaps become NaN; 4 bytes per sample. Exact for integer
  counts up to ±16,777,216 (2**24); larger counts lose precision.
* ``None``: the stored dtype (usually int32, 69 MB/day) with gaps left as the
  fill value recorded in ``trace.attrs["_FillValue"]``.

``days_per_chunk`` sets the dask chunk length in days (storage stays one chunk
per channel-day; zarr fetches the days inside one dask chunk concurrently).
``"auto"`` (default) aims for about 2**24 samples per dask chunk: one day at
100 Hz, four at 40 Hz, about six months at 1 Hz. Fewer, larger dask chunks
keep graphs small for low-rate channels.

Leaves are opened without dask and then chunked here with an explicit dask
token (the snapshot id and group path for read-only Icechunk sessions). With
``chunks={}``, xarray would tokenize the store for every group, which for an
Icechunk store means serializing the whole session each time: slow, and it can
deadlock against concurrent reads of the same session.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Coroutine, Iterable
from typing import Any, Literal

import xarray as xr
import zarr.api.asynchronous

import numpy as np

from ..conventions import (
    DAY_CATALOG_ARRAY,
    DAY_TIMES_ARRAY,
    FIRST_MARK,
    HOUR_MARK0,
    HOURS_PER_DAY,
    LEAF_DT_ATTR,
    LEAF_T0_ATTR,
    LEGACY_DAY_ARRAYS,
    LEGACY_DAY_START_ARRAY,
    LEGACY_TIME_ARRAY,
    N_MARKS,
    NS_PER_DAY,
    NS_PER_HOUR,
    day_origin_ns,
    offset_tolerance_ns,
)
from .chunked_index import ChunkedTimeIndex, auto_days_per_chunk
from .index import RegularTimeIndex

# Per-day arrays the openers read or hide; they are not part of the datasets.
_INDEX_VARIABLES = [LEGACY_TIME_ARRAY, DAY_TIMES_ARRAY, DAY_CATALOG_ARRAY, *LEGACY_DAY_ARRAYS]

TraceDType = Literal["float64", "float32"] | None
DaysPerChunk = int | Literal["auto"]

_MANAGED_KWARGS = frozenset({"engine", "consolidated", "chunks", "cache", "drop_variables", "mask_and_scale"})
_TRACE_DTYPES = ("float64", "float32", None)


def install_regular_time_index(ds: xr.Dataset, *, leaf_path: str = "") -> xr.Dataset:
    """Return ``ds`` with a lazy ``time`` coordinate backed by :class:`RegularTimeIndex`.

    The origin and spacing come from the leaf attributes; the length comes from
    the dataset itself, so arrays extended by appends are handled correctly.
    """
    try:
        t0_ns = int(ds.attrs[LEAF_T0_ATTR])
        dt_ns = int(ds.attrs[LEAF_DT_ATTR])
    except KeyError as e:
        raise ValueError(
            f"leaf {leaf_path!r} is missing the {LEAF_T0_ATTR}/{LEAF_DT_ATTR} attributes; "
            "was it built by earthscope_virtual?"
        ) from e
    chunk = ds["trace"].encoding.get("chunks") if "trace" in ds else None
    index = RegularTimeIndex(
        t0_ns=t0_ns,
        dt_ns=dt_ns,
        n=ds.sizes["time"],
        dim="time",
        chunk_ns=chunk[0] * dt_ns if chunk else None,
    )
    return ds.drop_vars("time", errors="ignore").assign_coords(xr.Coordinates.from_xindex(index))


def _leaf_time(attrs: Any, leaf_path: str) -> tuple[int, int]:
    try:
        return int(attrs[LEAF_T0_ATTR]), int(attrs[LEAF_DT_ATTR])
    except KeyError as e:
        raise ValueError(
            f"leaf {leaf_path!r} is missing the {LEAF_T0_ATTR}/{LEAF_DT_ATTR} attributes; "
            "was it built by earthscope_virtual?"
        ) from e


def time_index(ds: xr.Dataset, *, leaf_path: str = "", days_per_chunk: DaysPerChunk = "auto") -> ChunkedTimeIndex:
    """The :class:`ChunkedTimeIndex` for a leaf dataset (as opened, before dropping ``day_times``).

    One origin per hour when the leaf has hour marks, otherwise one per day
    (see :mod:`earthscope_virtual.conventions`).
    """
    chunks = ds["trace"].encoding.get("chunks") if "trace" in ds else None
    if DAY_TIMES_ARRAY in ds:
        table = ds[DAY_TIMES_ARRAY].values
    elif LEGACY_DAY_START_ARRAY in ds:
        table = ds[LEGACY_DAY_START_ARRAY].values[:, None]
    else:
        table = None
    return build_time_index(
        ds.attrs, ds.sizes["time"], int(chunks[0]) if chunks else None, table,
        leaf_path=leaf_path, days_per_chunk=days_per_chunk,
    )


def build_time_index(
    attrs: Any,
    n: int,
    per_day: int | None,
    table: np.ndarray | None,
    *,
    leaf_path: str = "",
    days_per_chunk: DaysPerChunk = "auto",
) -> ChunkedTimeIndex:
    """:func:`time_index` from a leaf's parts: its attributes, ``trace`` length and chunk length, and ``day_times``.

    ``table`` is ``day_times`` (``(day, mark)`` datetime64), a legacy
    ``data_start`` as ``(day, 1)``, or ``None``.
    """
    t0_ns, dt_ns = _leaf_time(attrs, leaf_path)
    per_day = per_day or NS_PER_DAY // dt_ns
    n_days = -(-n // per_day)
    default_offset = t0_ns % NS_PER_DAY
    day_starts = (t0_ns - default_offset) + np.arange(n_days, dtype="int64") * NS_PER_DAY
    firsts, marks = _day_times(table, n_days)
    if firsts is None:
        origins = day_starts + default_offset
    else:
        origins = np.fromiter(
            (day_origin_ns(int(s), None if f == _NAT else int(f), dt_ns, default_offset) for s, f in zip(day_starts, firsts)),
            dtype="int64",
            count=n_days,
        )
    per_chunk = per_day
    if marks is not None and NS_PER_HOUR % dt_ns == 0 and per_day * dt_ns == NS_PER_DAY:
        origins = _hour_origins(day_starts, origins - day_starts, marks, dt_ns)
        per_chunk = per_day // HOURS_PER_DAY
    days = auto_days_per_chunk(per_day) if days_per_chunk == "auto" else int(days_per_chunk)
    if days < 1:
        raise ValueError(f"days_per_chunk must be at least 1, got {days_per_chunk!r}")
    return ChunkedTimeIndex(
        origins=origins,
        dt_ns=dt_ns,
        per_chunk=per_chunk,
        n=n,
        block=min(days, max(1, n_days)) * per_day,
    )


_NAT = np.iinfo(np.int64).min


def _day_times(table: np.ndarray | None, n_days: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Each day's first sample time and its ``(day, hour)`` marks (int64 ns, NaT as int64 min).

    ``(None, None)`` without a table; marks are ``None`` for tables without
    them. Padded with NaT to ``n_days``.
    """
    if table is None:
        return None, None
    table = np.asarray(table, dtype="datetime64[ns]").astype("int64")[:n_days]
    if table.shape[0] < n_days:
        table = np.vstack([table, np.full((n_days - table.shape[0], table.shape[1]), _NAT, dtype="int64")])
    marks = table[:, HOUR_MARK0 : HOUR_MARK0 + HOURS_PER_DAY] if table.shape[1] == N_MARKS else None
    return table[:, FIRST_MARK], marks


def _hour_origins(day_starts: np.ndarray, day_offsets: np.ndarray, marks: np.ndarray, dt_ns: int) -> np.ndarray:
    """``(n_days * 24,)`` hour origins: each hour's mark offset wrapped onto its day's grid (see conventions).

    Vectorized :func:`~earthscope_virtual.conventions.hour_origin_ns`, except
    that hours without a mark keep the previous hour's shift (0 at midnight).
    """
    hours = day_starts[:, None] + np.arange(HOURS_PER_DAY, dtype="int64") * NS_PER_HOUR
    base = hours + day_offsets[:, None]
    valid = marks != _NAT
    shift = np.mod(np.where(valid, marks, base) - base, dt_ns)
    shift = np.where(shift > dt_ns // 2, shift - dt_ns, shift)
    shift = np.where(np.abs(shift) <= offset_tolerance_ns(dt_ns), 0, shift)
    # Forward-fill unmarked hours within each day; an unmarked hour 0 has shift 0.
    source = np.where(valid, np.arange(HOURS_PER_DAY), 0)
    np.maximum.accumulate(source, axis=1, out=source)
    shift = np.take_along_axis(shift, source, axis=1)
    return (base + shift).ravel()


def install_time_index(
    ds: xr.Dataset, *, leaf_path: str = "", days_per_chunk: DaysPerChunk = "auto"
) -> xr.Dataset:
    """Return leaf ``ds`` with a lazy ``time`` coordinate backed by :class:`ChunkedTimeIndex`.

    Drops ``day_times`` (and any stored ``time``) once they have served the index. The
    dataset's other variables should already be chunked with the same
    ``days_per_chunk`` (the openers do this).
    """
    index = time_index(ds, leaf_path=leaf_path, days_per_chunk=days_per_chunk)
    ds = ds.drop_vars(_INDEX_VARIABLES, errors="ignore")
    return ds.assign_coords(xr.Coordinates.from_xindex(index))


def _is_leaf(attrs: Any) -> bool:
    return LEAF_T0_ATTR in attrs


def _check_days_per_chunk(days_per_chunk: DaysPerChunk) -> None:
    if days_per_chunk != "auto" and not (isinstance(days_per_chunk, int) and days_per_chunk >= 1):
        raise ValueError(f"days_per_chunk must be 'auto' or a positive int, got {days_per_chunk!r}")


def _check_trace_dtype(trace_dtype: TraceDType) -> None:
    if trace_dtype not in _TRACE_DTYPES:
        raise ValueError(f"trace_dtype must be one of {_TRACE_DTYPES}, got {trace_dtype!r}")


def _store_token(store: Any) -> str:
    """Cheap dask token prefix for ``store`` (see the module docstring)."""
    session = getattr(store, "session", None)
    if session is not None and getattr(session, "read_only", False):
        return f"icechunk-{session.snapshot_id}"
    # Anything else (writable sessions, ManifestStores, ...) has no content id;
    # a per-open token is unique, it just isn't reused across opens.
    return uuid.uuid4().hex


def _chunk(ds: xr.Dataset, *, token: str, path: str, time_block: int | None = None) -> xr.Dataset:
    """Dask-back ``ds`` with its stored chunks (``time_block`` along time), without tokenizing the store."""
    if not ds.data_vars:
        return ds
    chunks: dict[Any, int] = {}
    for var in ds.variables.values():
        for dim, size in (var.encoding.get("preferred_chunks") or {}).items():
            chunks.setdefault(dim, size)
    if time_block is not None and "time" in ds.dims:
        chunks["time"] = time_block
    return ds.chunk(chunks, name_prefix="open_dataset-", token=f"{token}-{path}-{time_block}")


def _prepare_leaf(
    ds: xr.Dataset, *, leaf_path: str, trace_dtype: TraceDType, token: str, days_per_chunk: DaysPerChunk
) -> xr.Dataset:
    """Build the time index; chunk; install the index; apply ``trace_dtype``.

    Leaves are opened with ``mask_and_scale`` only for ``"float64"``; the other
    options decode ``trace`` here instead.
    """
    index = time_index(ds, leaf_path=leaf_path, days_per_chunk=days_per_chunk)
    ds = ds.drop_vars(_INDEX_VARIABLES, errors="ignore")
    ds = _chunk(ds, token=token, path=leaf_path, time_block=index.block)
    ds = ds.assign_coords(xr.Coordinates.from_xindex(index))
    if trace_dtype == "float32" and "trace" in ds:
        trace = ds["trace"]
        fill = trace.attrs.get("_FillValue", trace.encoding.get("_FillValue"))
        masked = trace.astype("float32")
        if fill is not None:
            masked = masked.where(trace != fill)
        masked.attrs = {k: v for k, v in trace.attrs.items() if k != "_FillValue"}
        ds = ds.assign(trace=masked)
    return ds


def open_lazy_datatree(
    store: Any,
    *,
    trace_dtype: TraceDType = "float64",
    days_per_chunk: DaysPerChunk = "auto",
    **open_kwargs: Any,
) -> xr.DataTree:
    """Open ``store`` with :func:`xarray.open_datatree` and lazy time indexes.

    Extra keyword arguments (e.g. ``group=``) are forwarded to
    :func:`xarray.open_datatree`; ``engine``, ``consolidated``, ``chunks``,
    ``drop_variables`` and ``mask_and_scale`` are managed here. See the module
    docstring for ``trace_dtype`` and ``days_per_chunk``.
    """
    _check_trace_dtype(trace_dtype)
    _check_days_per_chunk(days_per_chunk)
    managed = sorted(_MANAGED_KWARGS & open_kwargs.keys())
    if managed:
        raise TypeError(f"open_lazy_datatree manages these kwargs internally: {managed}")

    tree = xr.open_datatree(
        store,
        engine="zarr",
        consolidated=False,
        chunks=None,
        cache=False,
        drop_variables=["time"],
        mask_and_scale=trace_dtype == "float64",
        **open_kwargs,
    )
    token = _store_token(store)
    for path, node in tree.subtree_with_keys:
        if _is_leaf(node.attrs):
            tree[path] = _prepare_leaf(
                node.to_dataset(), leaf_path=path, trace_dtype=trace_dtype, token=token, days_per_chunk=days_per_chunk
            )
        elif node.has_data:
            tree[path] = _chunk(node.to_dataset(), token=token, path=path)
    return tree


def open_lazy_datatree_parallel(
    store: Any,
    *,
    group: str = "",
    paths: Iterable[str] | None = None,
    concurrency: int = 64,
    trace_dtype: TraceDType = "float64",
    days_per_chunk: DaysPerChunk = "auto",
) -> xr.DataTree:
    """Concurrent equivalent of :func:`open_lazy_datatree`.

    Walks the group hierarchy with one round of concurrent reads per level,
    then opens every leaf in a thread pool, bounded by ``concurrency``.
    With ``paths``, opens just those leaves and skips the walk.

    Parameters
    ----------
    store
        Any zarr store built by this library.
    group
        Subtree to open (e.g. ``"UW/YACH"``); empty opens the whole store.
    paths
        Leaf paths to open instead of a subtree (e.g. the ``path`` column of
        an inventory query, see :func:`~earthscope_virtual.open_inventory`).
    concurrency
        Maximum concurrent metadata reads / leaf opens.
    trace_dtype, days_per_chunk
        See the module docstring.
    """
    _check_trace_dtype(trace_dtype)
    _check_days_per_chunk(days_per_chunk)
    if paths is not None:
        if group:
            raise TypeError("pass group or paths, not both")
        leaf_paths = sorted({p.strip("/") for p in paths})
        if not leaf_paths:
            raise ValueError("paths is empty")
    else:
        leaf_paths = None
    return _run_sync(
        _open_parallel(
            store,
            group=group.strip("/"),
            leaf_paths=leaf_paths,
            concurrency=concurrency,
            trace_dtype=trace_dtype,
            days_per_chunk=days_per_chunk,
        )
    )


async def _open_parallel(
    store: Any,
    *,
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

    def open_and_prepare(path: str) -> xr.Dataset:
        ds = xr.open_dataset(
            store,
            engine="zarr",
            consolidated=False,
            chunks=None,
            cache=False,
            drop_variables=["time"],
            mask_and_scale=trace_dtype == "float64",
            group=path,
        )
        # Reads day_times (a manifest fetch per leaf on a fresh Icechunk session):
        # done on the worker thread so leaves overlap.
        return _prepare_leaf(ds, leaf_path=path, trace_dtype=trace_dtype, token=token, days_per_chunk=days_per_chunk)

    loop = asyncio.get_running_loop()
    # Our own pool: asyncio's default one has only min(32, cpus + 4) threads.
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="earthscope-virtual-open") as pool:

        async def open_leaf(path: str) -> tuple[str, xr.Dataset]:
            async with sem:
                return path, await loop.run_in_executor(pool, open_and_prepare, path)

        pairs = await asyncio.gather(*(open_leaf(p) for p in leaf_paths))
    # from_dict synthesizes the intermediate network/station nodes.
    return xr.DataTree.from_dict({f"/{path}": ds for path, ds in pairs})


async def _discover_leaves(store: Any, root_path: str, sem: asyncio.Semaphore) -> list[str]:
    leaves: list[str] = []

    async def visit(path: str, group: zarr.AsyncGroup) -> None:
        if _is_leaf(group.attrs):
            leaves.append(path)
            return
        async with sem:
            children = [
                (f"{path}/{name}" if path else name, child)
                async for name, child in group.members()
                if isinstance(child, zarr.AsyncGroup)
            ]
        await asyncio.gather(*(visit(p, c) for p, c in children))

    root = await zarr.api.asynchronous.open_group(store=store, path=root_path, mode="r")
    await visit(root_path, root)
    return sorted(leaves)


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run ``coro`` to completion, even when called from a running event loop.

    Jupyter kernels run an event loop on the main thread, which makes
    ``asyncio.run`` fail; in that case the coroutine runs on a worker thread
    with its own loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: list[Any] = []
    error: list[BaseException] = []

    def target() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as e:
            error.append(e)

    thread = threading.Thread(target=target, name="earthscope-virtual-open")
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]
