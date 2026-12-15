"""Resolve catalog entries and assemble multi-day virtual stores.

Two steps, so one resolved manifest can feed either an in-memory
:class:`~virtualizarr.manifests.ManifestStore` or an Icechunk ingest
(:func:`earthscope_virtual_build.processing.ingest`)::

    manifest = catalog_manifest("IU", "ANMO", date(2025, 10, 2), date(2025, 10, 3))
    resolved = resolve_manifest(manifest)
    store = build_manifest_store(resolved)
"""

from __future__ import annotations

import logging
from concurrent.futures import Executor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from earthscope_virtual.conventions import ROOT_CONVENTIONS
from virtualizarr.manifests import ManifestStore

from ..parser.manifest import Manifest
from ..parser.parser import build_store
from ..parser.segments import (
    DEFAULT_MAX_WORKERS,
    DEFAULT_VERIFY,
    ChannelSegment,
    SkippedChannel,
    Verify,
    resolve_segments,
)
from .archive import OpenDataArchive

logger = logging.getLogger(__name__)


@dataclass
class ResolvedManifest:
    """A manifest whose entries have been peeked and are ready to write."""

    manifest: Manifest
    archive: OpenDataArchive
    resolved_at: datetime
    segments: list[ChannelSegment] = field(default_factory=list)
    skipped: list[SkippedChannel] = field(default_factory=list)

    @property
    def start(self) -> date:
        return self.manifest.start

    @property
    def end(self) -> date:
        return self.manifest.end

    @property
    def n_days(self) -> int:
        return self.manifest.n_days

    @property
    def networks(self) -> list[str]:
        return sorted({s.entry.network for s in self.segments})

    @property
    def pinned_at(self) -> datetime:
        """Fallback checksum for entries without an ETag: reads fail if the object changed after it.

        Icechunk compares at whole-second resolution, so pad by a second.
        """
        return self.resolved_at + timedelta(seconds=1)

    def object_versions(self) -> dict[str, dict[str, str | None]]:
        """``{url: {"version_id", "etag"}}`` for every object referenced."""
        return {
            s.url: {"version_id": s.entry.version_id, "etag": s.entry.etag}
            for s in sorted(self.segments, key=lambda s: s.url)
        }

    def summary(self) -> str:
        n_objects = len({s.url for s in self.segments})
        return (
            f"{','.join(self.networks) or '-'} {self.start}..{self.end}: "
            f"{len(self.segments)} channel-days in {n_objects} objects, "
            f"{len(self.skipped)} channel-days skipped"
        )


def resolve_manifest(
    manifest: Manifest,
    archive: OpenDataArchive | None = None,
    *,
    verify: Verify = DEFAULT_VERIFY,
    verify_every_day: bool = False,
    executor: Executor | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> ResolvedManifest:
    """Peek the channels of ``manifest`` (e.g. from :func:`~earthscope_virtual_build.parser.catalog_manifest`).

    Parameters
    ----------
    archive
        Where the entries' object URLs live. Defaults to
        the public open-data bucket. Entries outside it are skipped.
    verify
        Which channel-days to peek for sample rate and encoding: ``"first"``
        (each channel's earliest day), ``"ends"`` (default: its earliest and
        latest day, and every day if those disagree) or ``"every"``. See
        :mod:`earthscope_virtual_build.parser.segments`.
    verify_every_day
        Older spelling of ``verify="every"``.
    executor
        Any :class:`concurrent.futures.Executor` for the peeks; defaults to a
        thread pool of ``max_workers``.
    """
    archive = archive or OpenDataArchive()
    # Taken before any read, so it predates the object versions we reference.
    resolved = ResolvedManifest(manifest, archive, resolved_at=datetime.now(timezone.utc))
    resolved.skipped.extend(
        SkippedChannel(url="", source_id=sid, reason=reason) for sid, reason in manifest.rejected
    )

    inside = [e for e in manifest.entries if archive.contains(e.url)]
    resolved.skipped.extend(
        SkippedChannel(e.url, e.source_id, f"outside the archive {archive.root_url}")
        for e in manifest.entries
        if not archive.contains(e.url)
    )
    segments, skipped = resolve_segments(
        inside,
        archive.registry(),
        verify=verify,
        verify_every_day=verify_every_day,
        executor=executor,
        max_workers=max_workers,
    )
    resolved.segments.extend(segments)
    resolved.skipped.extend(skipped)
    logger.info(resolved.summary())
    return resolved


def root_attributes(resolved: ResolvedManifest) -> dict[str, Any]:
    """The repository's root attributes: its layout, and ACDD discovery metadata."""
    root = resolved.archive.root_url
    return {
        "Conventions": ROOT_CONVENTIONS,
        "title": "Virtual Zarr references to station-day miniSEED waveforms",
        "summary": (
            "One group per channel, /<network>/<station>/<location>.<channel>, whose trace chunks are "
            f"byte ranges in the miniSEED archive at {root}, one per UTC day, decoded on read by the "
            "earthscope.mseed codec; open with the earthscope-virtual package for timestamps. The meta "
            "group lists every channel. No miniSEED is copied."
        ),
        "source": root,
        "layout": "/<network>/<station>/<location>.<channel>",
        "inventory": "meta",
    }


def build_manifest_store(resolved: ResolvedManifest) -> ManifestStore:
    """In-memory virtual store spanning the manifest's day window for every channel found.

    Note: reads through a ``ManifestStore`` are not ETag-checked; persist with
    :func:`~earthscope_virtual_build.processing.ingest` for pinned references.
    """
    return build_store(
        resolved.segments,
        resolved.start,
        resolved.n_days,
        resolved.archive.registry(),
        attributes=root_attributes(resolved),
        on_skip=_log_skip,
    )


def _log_skip(item: SkippedChannel) -> None:
    logger.warning("skipping %s in %s: %s", item.source_id, item.url, item.reason)
