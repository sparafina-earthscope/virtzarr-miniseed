"""UTC-day time-grid helpers shared by the parser, processing, and reader layers.

Every array this library builds sits on a regular grid with one Zarr chunk per
UTC day. That only works when the sample period is a whole number of
nanoseconds *and* a day holds a whole number of samples; otherwise the time
axis would drift against the day-aligned chunks. :func:`grid_for_rate`
enforces both invariants in one place.

Within that grid, each channel samples at a fixed offset from the day
boundary (:func:`sample_offset_ns`); arrays record it so their timestamps,
and the chunk boundaries, follow the channel's real sample times.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from earthscope_virtual.conventions import (  # noqa: F401  (re-exported)
    offset_distance_ns,
    offset_tolerance_ns,
    sample_offset_ns,
)

NS_PER_SECOND = 1_000_000_000
SECONDS_PER_DAY = 86_400
NS_PER_DAY = SECONDS_PER_DAY * NS_PER_SECOND
_EPOCH = date(1970, 1, 1)

# Relative tolerance when snapping a float sample rate onto an integer grid.
_RATE_RTOL = 1e-9


class TimeGridError(ValueError):
    """Raised when a sample rate cannot be represented on the UTC-day grid."""


@dataclass(frozen=True)
class TimeGrid:
    """Sample spacing for a channel: ``samples_per_day * dt_ns == NS_PER_DAY``."""

    dt_ns: int
    samples_per_day: int


def grid_for_rate(sample_rate: float) -> TimeGrid:
    """Return the UTC-day grid for ``sample_rate`` or raise :class:`TimeGridError`."""
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise TimeGridError(f"sample rate must be positive, got {sample_rate!r}")
    exact_dt = NS_PER_SECOND / sample_rate
    dt_ns = round(exact_dt)
    if dt_ns <= 0 or abs(dt_ns - exact_dt) > _RATE_RTOL * exact_dt:
        raise TimeGridError(
            f"sample rate {sample_rate!r} Hz has a non-integer period in nanoseconds"
        )
    if NS_PER_DAY % dt_ns:
        raise TimeGridError(
            f"sample rate {sample_rate!r} Hz does not divide a UTC day evenly"
        )
    return TimeGrid(dt_ns=dt_ns, samples_per_day=NS_PER_DAY // dt_ns)


def to_date(value: date | datetime | str) -> date:
    """Coerce a date, datetime, or ISO-8601 string to a UTC calendar date."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.date()
    if isinstance(value, date):
        return value
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return to_date(datetime.fromisoformat(text))


def day_start_ns(day: date) -> int:
    """Epoch nanoseconds of 00:00:00 UTC on ``day``."""
    return (day - _EPOCH).days * NS_PER_DAY


def day_of_ns(ns: int) -> date:
    """UTC calendar date containing epoch-nanosecond instant ``ns``."""
    return _EPOCH + timedelta(days=ns // NS_PER_DAY)


def date_range(start: date, end: date) -> list[date]:
    """Inclusive list of dates from ``start`` to ``end``."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]
