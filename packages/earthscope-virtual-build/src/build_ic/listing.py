"""List station-day objects under a bucket prefix and plan them into batches.

The walk descends ``<prefix>/<network>/<year>/`` with delimiter listings and
then lists one network-year at a time, so memory stays bounded even for the
whole bucket (``miniseed/``), and objects come out in an order that is
chronological within each network.

A :class:`Batch` is one station over one calendar month (or year): the unit of
one manifest request and one write. Batches are yielded in ``(network, period,
station)`` order, so every channel is written oldest-first, which is what
:func:`earthscope_virtual_build.processing.ingest` needs to append rather than skip.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from typing import TYPE_CHECKING, Literal

import obstore as obs

from earthscope_virtual_build.parser import day_from_url
from earthscope_virtual_build.processing import OpenDataArchive

if TYPE_CHECKING:
    from obstore import ObjectMeta

Span = Literal["month", "year"]

# <root>/<NET>/<YEAR>/<DOY>/<STA>.<NET>.<YEAR>.<DOY>
_KEY = re.compile(
    r"^(?:.*/)?(?P<net>[^/]+)/(?P<year>\d{4})/(?P<doy>\d{3})/(?P<sta>[^/.]+)\.(?P=net)\.(?P=year)\.(?P=doy)$"
)


@dataclass(frozen=True)
class StationDayObject:
    network: str
    station: str
    day: date
    url: str
    etag: str | None
    size: int


@dataclass(frozen=True)
class Batch:
    """One station's objects within one month or year."""

    network: str
    station: str
    period: str  # "YYYY-MM" or "YYYY"
    objects: tuple[StationDayObject, ...]

    @property
    def start(self) -> date:
        return self.objects[0].day

    @property
    def end(self) -> date:
        return self.objects[-1].day

    @property
    def key(self) -> tuple[str, str, str]:
        """Processing-order key, also used as the resume checkpoint."""
        return (self.network, self.period, self.station)

    def __str__(self) -> str:
        return f"{self.network}.{self.station} {self.period} ({len(self.objects)} days)"


def network_year_prefixes(archive: OpenDataArchive, prefix: str) -> Iterator[str]:
    """``<root>/<NET>/<YEAR>/`` directories that ``prefix`` covers or falls inside, sorted."""
    prefix = _normalize(archive, prefix)
    yield from _expand(archive, f"{archive.prefix}/", prefix, depth=2)


def _normalize(archive: OpenDataArchive, prefix: str) -> str:
    prefix = prefix.lstrip("/")
    root = f"{archive.prefix}/"
    if not (prefix + "/").startswith(root):
        raise ValueError(f"prefix {prefix!r} is not under the archive's {root!r}")
    return prefix


def _expand(archive: OpenDataArchive, directory: str, prefix: str, depth: int) -> Iterator[str]:
    if depth == 0:
        yield directory
        return
    listing = obs.list_with_delimiter(archive.object_store, prefix=directory)
    for child in sorted(str(p).rstrip("/") + "/" for p in listing["common_prefixes"]):
        # Descend into children that the prefix covers, or that contain it.
        if child.startswith(prefix) or prefix.startswith(child):
            yield from _expand(archive, child, prefix, depth - 1)


@dataclass(frozen=True)
class Selection:
    """Which station-day objects under a prefix to process.

    ``stations`` (codes) and the inclusive ``start``/``end`` days narrow the
    prefix; ``None`` means no restriction.
    """

    prefix: str
    stations: frozenset[str] | None = None
    start: date | None = None
    end: date | None = None

    def matches(self, obj: StationDayObject) -> bool:
        return (
            (self.stations is None or obj.station in self.stations)
            and (self.start is None or obj.day >= self.start)
            and (self.end is None or obj.day <= self.end)
        )

    def covers_year(self, year: int) -> bool:
        return (self.start is None or year >= self.start.year) and (self.end is None or year <= self.end.year)

    @property
    def prefix_year(self) -> int | None:
        """The year a prefix like ``miniseed/IU/2025[/...]`` is limited to, if any."""
        match = re.search(r"(?:^|/)(\d{4})(?:/|$)", self.prefix)
        return int(match.group(1)) if match else None

    def problem(self) -> str | None:
        """Why this selection can match nothing (e.g. dates outside the prefix's year), if it can't."""
        year = self.prefix_year
        if year is not None and not self.covers_year(year):
            return f"--start/--end ({self.start or ''}..{self.end or ''}) lie outside the prefix's year {year}"
        return None

    @property
    def scope(self) -> str:
        """Identity of the selection, recorded on commits to scope resume checkpoints."""
        parts = [self.prefix]
        if self.stations is not None:
            parts.append("stations=" + ",".join(sorted(self.stations)))
        if self.start is not None or self.end is not None:
            parts.append(f"days={self.start or ''}..{self.end or ''}")
        return " ".join(parts)


def iter_station_days(
    archive: OpenDataArchive, prefix: str | Selection
) -> Iterator[list[StationDayObject]]:
    """Station-day objects under ``prefix`` (or matching a :class:`Selection`), one sorted list per network-year."""
    selection = prefix if isinstance(prefix, Selection) else Selection(prefix)
    root = _normalize(archive, selection.prefix)
    for directory in network_year_prefixes(archive, root):
        if not selection.covers_year(int(directory.rstrip("/").rsplit("/", 1)[-1])):
            continue  # don't even list years outside the date range
        list_prefix = root if len(root) > len(directory) else directory
        objects = []
        for chunk in obs.list(archive.object_store, prefix=list_prefix, chunk_size=1000):
            for meta in chunk:
                obj = _parse(archive, meta)
                if obj is not None and selection.matches(obj):
                    objects.append(obj)
        if objects:
            objects.sort(key=lambda o: (o.day, o.station))
            yield objects


def _parse(archive: OpenDataArchive, meta: ObjectMeta) -> StationDayObject | None:
    key = str(meta["path"])
    match = _KEY.match(key)
    if match is None:
        return None
    url = archive.root_url + key
    day = day_from_url(url)
    if day is None:
        return None
    etag = meta.get("e_tag")
    return StationDayObject(
        network=match["net"],
        station=match["sta"],
        day=day,
        url=url,
        etag=str(etag).strip('"') if etag else None,
        size=int(meta.get("size") or 0),
    )


def plan_batches(objects: Iterable[StationDayObject], span: Span = "month") -> list[Batch]:
    """Group one network-year's objects into per-station batches, in processing order."""

    def period(o: StationDayObject) -> str:
        return f"{o.day:%Y-%m}" if span == "month" else f"{o.day:%Y}"

    def key(o: StationDayObject) -> tuple[str, str, str]:
        return (o.network, period(o), o.station)

    ordered = sorted(objects, key=lambda o: (*key(o), o.day))
    return [
        Batch(network=net, station=sta, period=per, objects=tuple(group))
        for (net, per, sta), group in groupby(ordered, key=key)
    ]


def iter_batches(archive: OpenDataArchive, prefix: str | Selection, span: Span = "month") -> Iterator[Batch]:
    """All batches under ``prefix`` (or a :class:`Selection`) in processing order, listing one network-year at a time."""
    for objects in iter_station_days(archive, prefix):
        yield from plan_batches(objects, span)
