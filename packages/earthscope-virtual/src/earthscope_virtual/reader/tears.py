"""Find time tears (gaps and overlaps) in a channel's stored days, exactly.

The ``/meta`` inventory carries the EarthScope catalog's per-day counts
(``discontinuity_days``, ``discontinuities``, ``unordered_days``), which are
free but don't say where a tear is or whether it is a gap or an overlap.
:func:`find_time_tears` does: it fetches the days' stored bytes (the same
references, ETag-checked, that reading ``trace`` uses), reads their record
headers with libmseed, and reports every place where consecutive runs of
samples don't line up.

This matters most for overlaps. When records overlap, the trace codec maps
both to the same slots and the one decoded later wins, so the samples you
read there are one of the overlapping records', chosen by decode order; this
tells you where that happened.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr
import zarr.api.asynchronous
from pymseed import MS3TraceList
from zarr.core.buffer import default_buffer_prototype

from ..conventions import LEAF_DT_ATTR, LEAF_T0_ATTR, NS_PER_DAY
from .open import _run_sync

if TYPE_CHECKING:
    import pandas as pd

DayLike = date | datetime | str | np.datetime64
COLUMNS = ["path", "day", "kind", "start", "end", "samples"]


def find_time_tears(
    store: Any,
    path: str,
    start: DayLike | None = None,
    end: DayLike | None = None,
    *,
    max_concurrency: int = 8,
) -> pd.DataFrame:
    """Every gap and overlap in the stored days of the leaf at ``path``, from its records.

    ``start`` / ``end`` (inclusive UTC days; default: the whole array) choose
    the days. Each day costs one fetch of its stored byte range, up to
    ``max_concurrency`` at once, and a header-only read; samples are not
    decoded. Days without data have no tears.

    Returns a DataFrame with one row per tear, in time order:

    * ``path``, ``day``: the leaf and the UTC day whose chunk holds the tear;
    * ``kind``: ``"gap"`` (no records) or ``"overlap"`` (records covering the
      same time more than once);
    * ``start``, ``end``: for a gap, the first and last missing sample time;
      for an overlap, the first and last time covered twice;
    * ``samples``: how many sample slots that is.

    A gap or overlap is where a run of samples starts more than half a
    sample away from where the previous one ended, which is when the codec
    stops treating them as one continuous run. Gaps before a day's first
    sample or after its last are not tears (``day_times`` holds those
    times). Tears are reported for the day whose chunk holds their start.
    """
    import pandas as pd

    rows = _run_sync(_find(store, path, start, end, max_concurrency))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for name in ("start", "end"):
        frame[name] = pd.to_datetime(frame[name], unit="ns")
    return frame


async def _find(store: Any, path: str, start: DayLike | None, end: DayLike | None, limit: int) -> list[tuple]:
    group = await zarr.api.asynchronous.open_group(store=store, path=path, mode="r")
    attrs = group.attrs
    if LEAF_T0_ATTR not in attrs or LEAF_DT_ATTR not in attrs:
        raise ValueError(f"{path!r} is not an earthscope_virtual leaf (no {LEAF_T0_ATTR} / {LEAF_DT_ATTR})")
    trace = await group.getitem("trace")
    assert isinstance(trace, zarr.AsyncArray)
    dt = int(attrs[LEAF_DT_ATTR])  # type: ignore[arg-type]
    first_day_ns = int(attrs[LEAF_T0_ATTR]) // NS_PER_DAY * NS_PER_DAY  # type: ignore[arg-type]
    n_days = trace.shape[0] // trace.chunks[0]
    source_id = getattr(trace.metadata.codecs[0], "source_id", None)  # type: ignore[union-attr]

    lo = 0 if start is None else max(0, (_day_ns(start) - first_day_ns) // NS_PER_DAY)
    hi = n_days if end is None else min(n_days, (_day_ns(end) - first_day_ns) // NS_PER_DAY + 1)
    semaphore = asyncio.Semaphore(max(1, limit))

    async def one(i: int) -> list[tuple]:
        key = trace.metadata.encode_chunk_key((i,))  # type: ignore[union-attr]
        async with semaphore:
            raw = await (trace.store_path / key).get(prototype=default_buffer_prototype())
        if raw is None:
            return []
        day_ns = first_day_ns + i * NS_PER_DAY
        tears = await asyncio.to_thread(_tears, raw.as_numpy_array(), source_id, dt, day_ns)
        day = np.datetime64(day_ns, "ns").astype("datetime64[D]").item()
        return [(path, day, kind, t0, t1, n) for kind, t0, t1, n in tears]

    found = await asyncio.gather(*(one(i) for i in range(lo, hi)))
    return [row for rows in found for row in rows]


def _tears(raw: np.ndarray, source_id: str | None, dt: int, day_ns: int) -> list[tuple[str, int, int, int]]:
    if not raw.size:
        return []
    with MS3TraceList.from_buffer(raw, unpack_data=False, sourceid=source_id) as traces:
        runs = sorted(
            (int(seg.starttime), int(seg.endtime)) for trace in traces for seg in trace if seg.samplecnt > 0
        )
    return [t for t in _between(runs, dt) if day_ns <= t[1] < day_ns + NS_PER_DAY]


def _between(runs: list[tuple[int, int]], dt: int) -> Iterator[tuple[str, int, int, int]]:
    """Gaps and overlaps between time-sorted runs of samples ``(first, last sample time)``."""
    if not runs:
        return
    covered = runs[0][1]  # last sample time covered so far
    for first, last in runs[1:]:
        expected = covered + dt
        if first > expected + dt // 2:
            n = round((first - expected) / dt)
            yield "gap", expected, first - dt, n
        elif first < expected - dt // 2:
            stop = min(last, covered)
            yield "overlap", first, stop, round((stop - first) / dt) + 1
        covered = max(covered, last)


def _day_ns(value: DayLike) -> int:
    day = value.astype("datetime64[D]") if isinstance(value, np.datetime64) else np.datetime64(value, "D")
    return int(day.astype("datetime64[ns]").astype(np.int64))
