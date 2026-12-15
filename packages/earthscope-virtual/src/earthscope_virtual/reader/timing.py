"""Find where a channel's sampling timing changed, from ``day_times`` alone.

A channel's samples sit at a sub-sample offset from the second, and that
offset can change, e.g. after a digitizer restart. Between days that is
exact (each day has its own origin). Within a day the timestamps follow the
new offset from the next hour mark on; in the hour of the change, samples
are rounded to the day's grid by up to half a sample (see
:mod:`earthscope_virtual.conventions`). ``/meta`` counts such days per
channel (``timing_irregular_days``); :func:`find_timing_changes` says which
days and which hours, without reading any samples.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from ..conventions import (
    DAY_TIMES_ARRAY,
    HOURS_PER_DAY,
    LAST_MARK,
    NS_PER_DAY,
    NS_PER_HOUR,
    day_origin_ns,
    timing_irregular,
)
from .open import _NAT, _day_times, _hour_origins, _leaf_time
from .tears import DayLike, _day_ns

if TYPE_CHECKING:
    import pandas as pd

COLUMNS = ["path", "day", "irregular", "hour", "shift_ns"]


def find_timing_changes(
    store: Any, path: str, start: DayLike | None = None, end: DayLike | None = None
) -> pd.DataFrame:
    """The days of the leaf at ``path`` whose sampling timing changed, and the hours it changed in.

    Reads only the leaf's ``day_times`` (one small array), for the inclusive
    UTC days ``start`` .. ``end`` (default: all). One row per change:

    * ``path``, ``day``;
    * ``irregular``: the day's first and last samples are not a whole number
      of samples apart, i.e. its timing changed within the day (what
      ``/meta``'s ``timing_irregular_days`` counts);
    * ``hour``: the start of the hour from which timestamps follow the new
      timing, as found from the hour marks; NaT for an irregular day whose
      marks show no change (the change came after the day's last mark);
    * ``shift_ns``: how far that hour's timestamps sit from the day's grid,
      in ``(-dt/2, dt/2]``.

    Samples from the change until ``hour`` are rounded to the day's grid by
    up to half a sample. When the new timing is close to half a sample from
    the old grid, the first sample at ``hour`` itself can still round into
    the previous hour's last slot, labelled up to half a sample early; the
    rest of the hour is exact. Leaves without ``day_times`` (older layouts)
    have no rows.
    """
    import pandas as pd

    group = zarr.open_group(store, path=path, mode="r")
    t0_ns, dt_ns = _leaf_time(group.attrs, path)
    rows: list[tuple] = []
    if DAY_TIMES_ARRAY in group:
        rows = _changes(group, path, t0_ns, dt_ns, start, end)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["hour"] = pd.to_datetime(frame["hour"], unit="ns")
    frame["shift_ns"] = frame["shift_ns"].astype("Int64")
    frame["irregular"] = frame["irregular"].astype(bool)
    return frame


def _changes(
    group: zarr.Group, path: str, t0_ns: int, dt_ns: int, start: DayLike | None, end: DayLike | None
) -> list[tuple]:
    table_array = group[DAY_TIMES_ARRAY]
    assert isinstance(table_array, zarr.Array)
    default_offset = t0_ns % NS_PER_DAY
    first_day_ns = t0_ns - default_offset
    n_days = table_array.shape[0]
    lo = 0 if start is None else max(0, (_day_ns(start) - first_day_ns) // NS_PER_DAY)
    hi = n_days if end is None else min(n_days, (_day_ns(end) - first_day_ns) // NS_PER_DAY + 1)
    if hi <= lo:
        return []
    table = np.asarray(table_array[lo:hi])
    firsts, marks = _day_times(table, hi - lo)
    assert firsts is not None
    lasts = table.astype("datetime64[ns]").astype("int64")[:, LAST_MARK]
    day_starts = first_day_ns + np.arange(lo, hi, dtype="int64") * NS_PER_DAY
    offsets = np.array(
        [day_origin_ns(int(s), None if f == _NAT else int(f), dt_ns, default_offset) - int(s)
         for s, f in zip(day_starts, firsts)],
        dtype="int64",
    )
    shifts = None
    if marks is not None and NS_PER_HOUR % dt_ns == 0:
        # Exactly the shifts the time index applies (one per hour).
        hours = day_starts[:, None] + np.arange(HOURS_PER_DAY, dtype="int64") * NS_PER_HOUR
        shifts = _hour_origins(day_starts, offsets, marks, dt_ns).reshape(-1, HOURS_PER_DAY) - (hours + offsets[:, None])

    rows: list[tuple] = []
    for i, (day_ns, first, last) in enumerate(zip(day_starts, firsts, lasts)):
        if first == _NAT or last == _NAT:
            continue
        day = np.datetime64(int(day_ns), "ns").astype("datetime64[D]").item()
        irregular = timing_irregular(int(first), int(last), dt_ns)
        changed: list[tuple[int, int]] = []
        if shifts is not None:
            previous = 0
            for h, shift in enumerate(shifts[i]):
                if shift != previous:
                    changed.append((int(day_ns) + h * NS_PER_HOUR, int(shift)))
                previous = shift
        if changed:
            rows.extend((path, day, irregular, hour, shift) for hour, shift in changed)
        elif irregular:
            rows.append((path, day, True, None, None))
    return rows
