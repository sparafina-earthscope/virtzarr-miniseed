"""The on-disk conventions that readers rely on and builders must follow.

Layout: ``/<network>/<station>/<location>.<channel>`` leaf groups, each with

* ``trace``: one chunk per UTC day (``earthscope.mseed`` codec), dimension
  ``time``;
* ``day_times`` (dimensions ``day``, ``mark``; datetime64[ns]), per
  channel-day: the first sample time (``[:, 0]``), the last
  (``[:, 1]``), and one *hour mark* per UTC hour (``[:, 2 + h]``): the
  start time of the record in effect during hour ``h`` (the first record
  starting in the hour, else the latest one before it). NaT where unknown;
* ``day_catalog`` (dimensions ``day``, ``catalog_field``; int32), per
  channel-day, what the EarthScope catalog says about its records:
  ``[:, 0]`` its ``discontinuity_count`` (time tears: gaps and overlaps, as
  the catalog counts them) and ``[:, 1]`` whether its records are in time
  order (1 / 0). -1 where unknown (days ingested before this array existed,
  or without a catalog value);
* group attributes :data:`LEAF_T0_ATTR` (the first day's start plus the
  channel's default sampling offset) and :data:`LEAF_DT_ATTR` (sample
  period), and, once station metadata has been refreshed,
  :data:`LEAF_LOCATION_ATTRS`: the channel's ``latitude`` (degrees north),
  ``longitude`` (degrees east) and ``elevation`` (metres) from StationXML,
  for the epoch in force at the channel's last sample, and
  ``station_metadata_as_of`` (ISO-8601 UTC): when these values were
  recorded. A later refresh that finds the same values leaves the leaf as it
  is; ``/meta``'s ``metadata_as_of`` says when they were last checked. A
  channel StationXML doesn't know has no coordinates. For finding data only:
  query ``fdsnws-station`` for the epoch you process;
* ``trace`` attributes ``long_name`` (``NET.STA.LOC.CHA samples``) and, for
  integer traces, ``units`` (``counts``: raw digitizer counts, as stored in
  miniSEED);

plus a root ``meta`` group with one row per channel (see
:mod:`earthscope_virtual.inventory`).

There is no stored time array: timestamps follow from ``day_times`` and the
attributes (below), which keeps each commit to two arrays per channel. Leaves
written by earlier versions have ``data_start`` / ``data_end``, or a ``time`` array (int64 ns,
one 8-byte origin per chunk, ``earthscope.synthetic_time`` codec, attributes
:data:`TIME_ATTRS`).

Time axis. Day ``i`` holds ``samples_per_day`` slots starting at its
*origin*: the day's midnight plus the sub-sample offset at which the channel
samples that day (:func:`day_origin_ns`), from the day's first sample, or the
default offset in ``LEAF_T0_ATTR`` for days without data. The trace codec
places every sample in the slot nearest its time on that day's grid.

With hour marks, timestamps are refined per hour: slot ``k`` of hour ``h``
is at ``hour_origin + k * dt``, where the hour's origin follows the offset of
its mark, kept within half a sample of the day's grid
(:func:`hour_origin_ns`) so every sample stays in the same slot. A restart
or a drifting clock then shifts timestamps hour by hour instead of being
rounded to the day's grid until midnight. Hours without a mark keep the
previous hour's origin. Without hour marks (or when an hour is not a whole
number of samples) slot ``k`` of day ``i`` is at ``origin_i + k * dt``;
leaves without day bounds use the default offset for every day.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from typing import Any

LEAF_T0_ATTR = "earthscope_t0_ns"
LEAF_DT_ATTR = "earthscope_dt_ns"
# Written by the StationXML refresh, not by ingest; absent until then.
LEAF_LOCATION_ATTRS = ("latitude", "longitude", "elevation")
LEAF_METADATA_AS_OF_ATTR = "station_metadata_as_of"
# Discovery metadata at the root (ACDD-1.3: https://wiki.esipfed.org/ACDD).
ROOT_CONVENTIONS = "ACDD-1.3"

TIME_ATTRS: dict[str, Any] = {
    "units": "nanoseconds since 1970-01-01T00:00:00",
    "calendar": "proleptic_gregorian",
}

DAY_DIM = "day"
MARK_DIM = "mark"
DAY_TIMES_ARRAY = "day_times"
DAY_CATALOG_ARRAY = "day_catalog"
CATALOG_FIELD_DIM = "catalog_field"
CATALOG_FIELDS = ("discontinuities", "time_ordered")
DISCONTINUITIES, TIME_ORDERED = 0, 1  # day_catalog columns
CATALOG_UNKNOWN = -1
HOURS_PER_DAY = 24
FIRST_MARK, LAST_MARK, HOUR_MARK0 = 0, 1, 2  # day_times columns; hour h is HOUR_MARK0 + h
N_MARKS = HOUR_MARK0 + HOURS_PER_DAY
# Earlier layouts, still read: per-day starts as their own array, and the time array.
LEGACY_DAY_START_ARRAY = "data_start"
LEGACY_DAY_ARRAYS = ("data_start", "data_end")
LEGACY_TIME_ARRAY = "time"
NS_PER_HOUR = 3_600 * 1_000_000_000
NS_PER_DAY = HOURS_PER_DAY * NS_PER_HOUR


def sample_offset_ns(start_ns: int, dt_ns: int) -> int:
    """A channel's sampling offset in ``[0, dt_ns)``: where its samples fall between grid steps.

    UTC day boundaries are whole multiples of ``dt_ns`` (``dt_ns`` divides a
    day), so this is also the offset of every sample from its day's start.

    Offsets within :func:`offset_tolerance_ns` of the boundary are taken as
    0. Such a channel samples on the second, with clock jitter putting the
    sample at midnight sometimes just before it (e.g. 23:59:59.999998) and
    sometimes just after; an offset of "dt - 2 us" would file every on-time
    midnight sample under the previous day.
    """
    offset = start_ns % dt_ns
    return 0 if offset_distance_ns(offset, 0, dt_ns) <= offset_tolerance_ns(dt_ns) else offset


def offset_tolerance_ns(dt_ns: int) -> int:
    """Clock jitter to ignore in sampling offsets: 1% of a sample, at most 100 us."""
    return min(dt_ns // 100, 100_000)


def offset_distance_ns(a_ns: int, b_ns: int, dt_ns: int) -> int:
    """Distance between two sampling offsets, modulo the sample period."""
    diff = abs(a_ns - b_ns) % dt_ns
    return min(diff, dt_ns - diff)


def day_origin_ns(day_start_ns: int, first_sample_ns: int | None, dt_ns: int, default_offset_ns: int) -> int:
    """Time of slot 0 of the day starting at ``day_start_ns``.

    ``first_sample_ns`` is the day's first sample time (``day_times[i, 0]``);
    without it the day uses ``default_offset_ns``.
    """
    if first_sample_ns is None:
        return day_start_ns + default_offset_ns
    return day_start_ns + sample_offset_ns(first_sample_ns, dt_ns)


def hour_marks_ns(day_start_ns: int, record_starts_ns: Iterable[int]) -> list[int | None]:
    """The 24 hour marks of a day from record start times (all of them, or a catalog's hourly subset).

    Hour ``h``'s mark is the first record starting in the hour, else the
    latest one starting before it (a record spanning the hour), else None.
    """
    starts = sorted(record_starts_ns)
    marks: list[int | None] = []
    for h in range(HOURS_PER_DAY):
        hour = day_start_ns + h * NS_PER_HOUR
        i = bisect.bisect_left(starts, hour)
        if i < len(starts) and starts[i] < hour + NS_PER_HOUR:
            marks.append(starts[i])
        else:
            marks.append(starts[i - 1] if i > 0 else None)
    return marks


def hour_shift_ns(mark_ns: int, hour_start_ns: int, day_offset_ns: int, dt_ns: int) -> int:
    """How far an hour's origin sits from the day's grid: in ``(-dt/2, dt/2]``.

    ``mark_ns`` is the hour mark (a record start time); its sub-sample offset
    is taken relative to the day's grid (``hour_start + day_offset + k * dt``)
    and wrapped to the nearest grid point, so the hour's slots stay aligned
    with the slots the codec fills. Shifts within clock jitter
    (:func:`offset_tolerance_ns`) are 0.
    """
    shift = (mark_ns - hour_start_ns - day_offset_ns) % dt_ns
    if shift > dt_ns // 2:
        shift -= dt_ns
    return 0 if abs(shift) <= offset_tolerance_ns(dt_ns) else shift


def hour_origin_ns(hour_start_ns: int, mark_ns: int | None, dt_ns: int, day_offset_ns: int) -> int:
    """Time of slot 0 of the hour starting at ``hour_start_ns``, from its mark (if any)."""
    shift = 0 if mark_ns is None else hour_shift_ns(mark_ns, hour_start_ns, day_offset_ns, dt_ns)
    return hour_start_ns + day_offset_ns + shift


def timing_irregular(first_sample_ns: int, last_sample_ns: int, dt_ns: int) -> bool:
    """Whether a channel-day's timing changed within the day.

    On a clean day the first and last sample are a whole number of sample
    periods apart (up to clock jitter); a gap keeps that true, but a restart
    or clock correction at a new sub-sample offset breaks it.
    """
    return offset_distance_ns(last_sample_ns - first_sample_ns, 0, dt_ns) > offset_tolerance_ns(dt_ns)
