"""Refresh the inventory's StationXML columns from ``fdsnws-station``.

Station metadata is revised over time, so the repository keeps only a few
discovery fields (in ``/meta``) and refreshes them from the service, the
source of truth. A refresh replaces each selected row's metadata columns as
a set, for the channel epoch in force at that channel's last sample, and
commits once; Icechunk history records what changed.

It never touches the data. It also cross-checks StationXML's nominal sample
rate against the rate stored in each array (taken from the miniSEED records)
and reports mismatches.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import icechunk as ic
import zarr

from earthscope_virtual.inventory import InventoryRow, read_inventory, write_inventory

from ..parser.stationxml import StationXMLClient, fetch_documents
from .inventory import with_metadata

logger = logging.getLogger(__name__)

_REPORT_LIMIT = 100  # entries of each list recorded in commit metadata


@dataclass
class MetadataRefreshResult:
    snapshot_id: str | None
    stations: int = 0
    channels: int = 0
    changed: int = 0  # rows whose metadata differs from before
    unavailable: list[str] = field(default_factory=list)  # NET.STA the service has no metadata for
    failed: dict[str, str] = field(default_factory=dict)  # NET.STA -> error
    missing_channels: list[str] = field(default_factory=list)  # paths absent from their station's StationXML
    rate_mismatches: list[tuple[str, float, float]] = field(default_factory=list)  # (path, data, StationXML)

    def summary(self) -> str:
        return (
            f"metadata refresh {self.snapshot_id}: {self.stations} stations, {self.channels} channels, "
            f"{self.changed} changed, {len(self.unavailable)} stations unavailable, "
            f"{len(self.failed)} failed, {len(self.missing_channels)} channels missing from StationXML, "
            f"{len(self.rate_mismatches)} sample-rate mismatches"
        )


def refresh_metadata(
    repo: ic.Repository,
    *,
    client: StationXMLClient | None = None,
    stations: Iterable[tuple[str, str]] | None = None,
    branch: str = "main",
    message: str | None = None,
) -> MetadataRefreshResult:
    """Refresh StationXML columns for ``stations`` (default: every station in the inventory) and commit.

    Stations whose request fails, or that the service has no metadata for,
    keep their current values and are reported. A channel missing from its
    station's StationXML has its metadata cleared. ``snapshot_id`` is ``None``
    when no inventory rows were selected.
    """
    session = repo.writable_session(branch)
    root = zarr.open_group(session.store, mode="a")
    rows = read_inventory(root)
    wanted = set(stations) if stations is not None else None
    selected = [r for r in rows.values() if wanted is None or (r.network, r.station) in wanted]
    result = MetadataRefreshResult(snapshot_id=None)
    if not selected:
        return result

    keys = {(r.network, r.station) for r in selected}
    own_client = client is None
    client = client or StationXMLClient()
    try:
        documents, unavailable, failed = fetch_documents(client, keys)
    finally:
        if own_client:
            client.close()

    now_ns = time.time_ns()
    for row in selected:
        doc = documents.get((row.network, row.station))
        if doc is None:
            continue
        meta = doc.channel_metadata(row.location, row.channel, row.end_ns)
        if meta is None:
            result.missing_channels.append(row.path)
        elif meta.sample_rate is not None and not math.isclose(meta.sample_rate, row.sample_rate, rel_tol=1e-6):
            result.rate_mismatches.append((row.path, row.sample_rate, meta.sample_rate))
        updated = with_metadata(row, meta, now_ns)
        if not _same_metadata(row, updated):
            result.changed += 1
        rows[row.path] = updated

    result.stations = len(keys)
    result.channels = len(selected)
    result.unavailable = sorted(f"{n}.{s}" for n, s in unavailable)
    result.failed = {f"{n}.{s}": err for (n, s), err in sorted(failed.items())}

    write_inventory(root, rows)
    result.snapshot_id = session.commit(
        message or f"refresh station metadata ({result.stations} stations)",
        metadata={
            "metadata_refresh": True,
            "stations": result.stations,
            "channels": result.channels,
            "changed": result.changed,
            "unavailable": result.unavailable[:_REPORT_LIMIT],
            "failed": dict(list(result.failed.items())[:_REPORT_LIMIT]),
            "missing_channels": result.missing_channels[:_REPORT_LIMIT],
            "rate_mismatches": [list(m) for m in result.rate_mismatches[:_REPORT_LIMIT]],
        },
    )
    logger.info(result.summary())
    return result


def _same_metadata(a: InventoryRow, b: InventoryRow) -> bool:
    for name, x in a.metadata().items():
        y = getattr(b, name)
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            return False
    return True
