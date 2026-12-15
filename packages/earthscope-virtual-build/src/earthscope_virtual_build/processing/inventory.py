"""Inventory rows from the build side: from channel segments and from StationXML.

The ``meta`` schema itself (rows, reading and writing) is public, in
:mod:`earthscope_virtual.inventory`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import zarr
from earthscope_virtual.inventory import InventoryRow, merge_rows, read_inventory, write_inventory

from .._time import NS_PER_DAY, day_start_ns
from ..parser.arrays import ChannelSpec
from ..parser.segments import ChannelSegment
from ..parser.stationxml import ChannelMetadata


def with_metadata(row: InventoryRow, meta: ChannelMetadata | None, as_of_ns: int) -> InventoryRow:
    """``row`` with every metadata column replaced from ``meta`` (``None``: the station has no such channel)."""

    def text(value: str | None) -> str:
        return value or ""

    def number(value: float | None) -> float:
        return math.nan if value is None else float(value)

    if meta is None:
        values: dict[str, Any] = {"site": "", "sensor": "", "units": "",
                                  "latitude": math.nan, "longitude": math.nan, "elevation": math.nan}
    else:
        values = {
            "site": text(meta.site),
            "latitude": number(meta.latitude),
            "longitude": number(meta.longitude),
            "elevation": number(meta.elevation),
            "sensor": text(meta.sensor),
            "units": text(meta.units),
        }
    return replace(row, **values, metadata_as_of_ns=as_of_ns)


def row_for(spec: ChannelSpec, segments: Iterable[ChannelSegment]) -> InventoryRow | None:
    """Data-column row for ``segments`` of one channel; ``None`` if there are none."""
    segments = list(segments)
    if not segments:
        return None
    starts = [s.entry.start_ns if s.entry.start_ns is not None else day_start_ns(s.day) for s in segments]
    ends = [
        s.entry.end_ns if s.entry.end_ns is not None else day_start_ns(s.day) + NS_PER_DAY - 1
        for s in segments
    ]
    return InventoryRow(
        path=spec.path,
        source_id=spec.source_id,
        network=spec.network,
        station=spec.station,
        location=spec.location,
        channel=spec.channel,
        sample_rate=spec.sample_rate,
        dtype=spec.dtype,
        start_ns=min(starts),
        end_ns=max(ends),
    )


def update_inventory(root: zarr.Group, rows: Iterable[InventoryRow]) -> None:
    """Merge ``rows`` into the stored inventory and rewrite it."""
    rows = list(rows)
    if rows:
        write_inventory(root, merge_rows(read_inventory(root), rows))

