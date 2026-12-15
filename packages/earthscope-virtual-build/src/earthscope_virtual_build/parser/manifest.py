"""Where each channel's records live: :class:`ManifestEntry` / :class:`Manifest`.

An entry gives, for one channel and one station-day object in the public
open-data bucket, the byte range of its records, the object's ETag and version
id, the first and last sample time, and the hourly record marks. Entries come
from the EarthScope catalog (:mod:`.catalog`). That is everything needed to
reference the data without reading the objects, except the sample rate and
encoding, which come from the records themselves (see :mod:`.segments`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import numpy as np

# STA.NET.YEAR.DOY, the archive's object naming convention.
_STATION_DAY_NAME = re.compile(r"(?:^|/)[^./]+\.[^./]+\.(\d{4})\.(\d{3})$")


def day_from_url(url: str) -> date | None:
    """Parse the UTC day from a ``STA.NET.YYYY.DDD`` object name, if it matches."""
    match = _STATION_DAY_NAME.search(url)
    if match is None:
        return None
    year, doy = int(match.group(1)), int(match.group(2))
    return date.fromordinal(date(year, 1, 1).toordinal() + doy - 1)


@dataclass(frozen=True)
class ManifestEntry:
    """One channel's byte range within one station-day object."""

    source_id: str
    network: str
    station: str
    location: str
    channel: str
    day: date
    url: str
    offset: int
    length: int
    etag: str | None
    version_id: str | None
    # First / last sample time of this channel in the object (epoch ns), if given.
    start_ns: int | None = None
    end_ns: int | None = None
    # Start times (epoch ns) of records about each hour boundary, from the
    # catalog's hourly index; empty when unknown.
    marks: tuple[int, ...] = ()
    # The catalog's count of time tears (gaps and overlaps) in these records,
    # and whether they are in time order; None when the catalog doesn't say.
    discontinuities: int | None = None
    time_ordered: bool | None = None


@dataclass(frozen=True)
class Manifest:
    """Entries for a window of days, plus ``(what, reason)`` for anything left out."""

    entries: tuple[ManifestEntry, ...]
    start: date
    end: date
    rejected: tuple[tuple[str, str], ...] = ()  # (source_id or object URL, reason)

    @property
    def n_days(self) -> int:
        return (self.end - self.start).days + 1


def _epoch_ns(value: str | None) -> int | None:
    """Epoch nanoseconds of a UTC ISO-8601 timestamp (``...Z``), or None."""
    if not value:
        return None
    return int(np.datetime64(value.removesuffix("Z"), "ns").astype("int64"))
