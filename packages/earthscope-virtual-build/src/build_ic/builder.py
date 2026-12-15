"""Build or extend an Icechunk repository from every station-day object under a prefix.

Operational pattern
-------------------
* **Unit of work.** One :class:`~build_ic.listing.Batch` (a station over a
  calendar month by default) = one catalog lookup per station-day (see
  :class:`~build_ic.manifests.CatalogManifests`) + first-record peeks + one
  write. Writes stay coarse because each has a fixed per-channel cost.
* **Peeks.** With ``verify="ends"`` (default), each channel's first and last
  day in the batch are peeked for sample rate and encoding; if they disagree,
  every day of that channel is, so a change partway through the batch skips
  the days that no longer fit instead of storing them on the wrong grid.
  ``"first"`` peeks only the first day; ``"every"`` peeks every channel-day.
* **Pipelining.** Up to ``concurrency`` batches are resolved at once on worker
  threads (I/O-bound: the catalog requests and peeks), while the main thread
  writes them into a single Icechunk session *in order*. Order matters:
  channels must be written oldest-first so later batches append. Catalog
  requests are additionally capped across all workers (1 in flight by
  default), so extra concurrency only overlaps the S3 requests.
* **Commits.** Every ``commit_every`` station-days or ``commit_minutes``
  minutes, whichever comes first, and once at the end. The ``meta``
  inventory is rewritten once per commit, just before it. That bounds the work
  lost to a crash and keeps each commit's metadata (object version ids) a few
  hundred KB; manifest splitting (see
  :func:`earthscope_virtual_build.processing.repository_config`) keeps each commit's
  rewrite to one year-shard per touched array.
* **Resume.** Each commit records the scope (prefix plus any station/day
  filters) and the last batch written. If the latest build of the same scope
  did not finish, a rerun skips batches up to
  that checkpoint; once a build finished, a rerun processes everything again,
  which is idempotent and picks up late or republished data.
* **Station metadata.** Kept out of the data path. After the last commit, the
  inventory's StationXML columns are refreshed for the stations this run wrote
  (:func:`~earthscope_virtual_build.processing.refresh_metadata`: one ``level=channel``
  request per station, with its own in-flight cap), in one extra commit, along
  with any station whose metadata was never fetched (e.g. a build that crashed
  before its refresh).
* **Checks.** Catalog entries must describe the exact object version that
  was copied to the public bucket (else they are skipped and reported). The
  listing's ETag is compared with the one the entries are pinned to (a
  mismatch means the object was republished in between, and is skipped), and
  listed objects without catalog entries are reported, so a later rerun can
  pick them up.

One writer per branch: concurrent builders on the same branch will conflict
at commit time.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any, TypeVar

import icechunk as ic
import zarr

from earthscope_virtual.inventory import InventoryRow, merge_rows, read_inventory
from earthscope_virtual_build.parser import Manifest, ManifestEntry, StationXMLClient, Verify
from earthscope_virtual_build.processing import (
    MetadataRefreshResult,
    OpenDataArchive,
    ResolvedManifest,
    refresh_metadata,
    resolve_manifest,
    update_inventory,
    write_resolved,
)

from .listing import Batch, Selection, Span, iter_batches
from .manifests import ManifestProvider

logger = logging.getLogger(__name__)

_SAMPLE_LIMIT = 100  # example URLs kept per report category
_RESUME_SEARCH_DEPTH = 100  # snapshots searched for this prefix's checkpoint


@dataclass
class BuildConfig:
    prefix: str
    stations: frozenset[str] | None = None  # station codes; None = all under the prefix
    start: date | None = None  # inclusive day range; None = open
    end: date | None = None
    branch: str = "main"
    span: Span = "month"
    commit_every: int = 2000  # station-days
    commit_minutes: float = 10.0
    concurrency: int = 4  # batches resolved in parallel
    peek_workers: int = 8  # first-record peeks in parallel, per batch
    verify: Verify = "ends"  # channel-days peeked: "first", "ends" or "every" (see resolve_segments)
    resume: bool = True
    record_versions: bool = True

    @property
    def selection(self) -> Selection:
        return Selection(self.prefix, self.stations, self.start, self.end)

    @property
    def scope(self) -> str:
        return self.selection.scope


@dataclass
class BuildReport:
    prefix: str
    started_at: str = field(default_factory=lambda: _now())
    finished_at: str | None = None
    resumed_after: list[str] | None = None
    batches: int = 0
    station_days: int = 0
    channel_days: int = 0
    channels_created: int = 0
    commits: list[str] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    unindexed: int = 0
    unindexed_examples: list[str] = field(default_factory=list)
    etag_mismatch: int = 0
    etag_mismatch_examples: list[str] = field(default_factory=list)
    # Channel-days whose timing changed within the day (see
    # IngestResult.timing_irregular): samples after the change are rounded.
    timing_irregular: int = 0
    timing_irregular_examples: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    metadata: MetadataRefreshResult | None = None

    def summary(self) -> str:
        text = (
            f"{self.prefix}: {self.batches} batches, {self.station_days} station-days, "
            f"{self.channel_days} channel-days, {self.channels_created} channels created, "
            f"{len(self.commits)} commits, {sum(self.skipped.values())} channel-days skipped, "
            f"{self.unindexed} unindexed, {self.etag_mismatch} ETag mismatches, "
            f"{self.timing_irregular} channel-days with timing changes, {len(self.failed)} failed batches"
        )
        return text + (f"; {self.metadata.summary()}" if self.metadata is not None else "")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "skipped": dict(self.skipped.most_common())}


@dataclass
class _ResolvedBatch:
    batch: Batch
    resolved: ResolvedManifest
    unindexed: list[str]
    mismatched: list[ManifestEntry]


class IcechunkBuilder:
    """Drive the listing → catalog → resolve → write → commit loop for one prefix."""

    def __init__(
        self,
        repo: ic.Repository,
        manifests: ManifestProvider,
        config: BuildConfig,
        *,
        archive: OpenDataArchive | None = None,
        stationxml: StationXMLClient | None = None,
    ) -> None:
        self.repo = repo
        self.manifests = manifests
        self.config = config
        self.archive = archive or OpenDataArchive()
        self.stationxml = stationxml
        self._touched: set[tuple[str, str]] = set()  # stations written this run

    # -- public -------------------------------------------------------------

    def run(self, batches: Iterable[Batch] | None = None) -> BuildReport:
        """Process every batch under the configured prefix (or the given ``batches``)."""
        cfg = self.config
        report = BuildReport(prefix=cfg.scope)
        self._touched.clear()
        checkpoint = self._checkpoint() if cfg.resume else None
        if checkpoint is not None:
            report.resumed_after = list(checkpoint)
            logger.info("resuming %s after batch %s", cfg.scope, "/".join(checkpoint))

        todo = batches if batches is not None else iter_batches(self.archive, cfg.selection, cfg.span)
        if checkpoint is not None:
            todo = (b for b in todo if b.key > checkpoint)

        pending = _Pending()
        session = self.repo.writable_session(cfg.branch)
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            for batch, future in _ordered_prefetch(pool, self._resolve, todo, window=2 * cfg.concurrency):
                try:
                    item = future.result()
                except Exception as e:
                    logger.error("batch %s failed: %s: %s", batch, type(e).__name__, e)
                    report.failed[str(batch)] = f"{type(e).__name__}: {e}"
                    continue
                self._write(session, item, report, pending)
                if pending.station_days >= cfg.commit_every or pending.age_minutes() >= cfg.commit_minutes:
                    session = self._commit(session, report, pending, complete=False)

        self._commit(session, report, pending, complete=True)
        if report.batches == 0 and not report.failed and checkpoint is None:
            logger.warning("no station-day objects matched %s; nothing written", cfg.scope)
        stations = self._stations_to_refresh() if self.stationxml is not None else set()
        if stations:
            report.metadata = refresh_metadata(
                self.repo, client=self.stationxml, stations=stations, branch=cfg.branch
            )
            if report.metadata.snapshot_id is not None:
                report.commits.append(report.metadata.snapshot_id)
        report.finished_at = _now()
        logger.info(report.summary())
        return report

    # -- steps --------------------------------------------------------------

    def _resolve(self, batch: Batch) -> _ResolvedBatch:
        """Worker-thread step: catalog lookups, cross-check with the listing, peeks."""
        manifest = self.manifests(batch)
        listed = {o.url: o for o in batch.objects}
        kept: list[ManifestEntry] = []
        mismatched: list[ManifestEntry] = []
        indexed: set[str] = set()
        for entry in manifest.entries:
            obj = listed.get(entry.url)
            if obj is None:
                continue  # outside this batch (another station/day matched the query)
            indexed.add(entry.url)
            if obj.etag and entry.etag and obj.etag != entry.etag:
                mismatched.append(entry)
            else:
                kept.append(entry)
        scoped = Manifest(entries=tuple(kept), start=batch.start, end=batch.end, rejected=manifest.rejected)
        resolved = resolve_manifest(
            scoped, self.archive, verify=self.config.verify, max_workers=self.config.peek_workers
        )
        unindexed = [url for url in listed if url not in indexed]
        return _ResolvedBatch(batch, resolved, unindexed, mismatched)

    def _write(self, session: ic.Session, item: _ResolvedBatch, report: BuildReport, pending: _Pending) -> None:
        # The inventory is rewritten once per commit (see _commit), not per batch.
        result = write_resolved(session, item.resolved, update_inventory=False)
        batch = item.batch

        report.batches += 1
        report.station_days += len(batch.objects)
        report.channel_days += len(item.resolved.segments)
        report.channels_created += len(result.created)
        for skip in [*item.resolved.skipped, *result.skipped]:
            report.skipped[_reason_category(skip.reason)] += 1
        report.unindexed += len(item.unindexed)
        _extend_capped(report.unindexed_examples, item.unindexed)
        report.etag_mismatch += len(item.mismatched)
        _extend_capped(report.etag_mismatch_examples, (e.url for e in item.mismatched))
        report.timing_irregular += len(result.timing_irregular)
        _extend_capped(report.timing_irregular_examples, (f"{path} {day}" for path, day in result.timing_irregular))

        pending.add(batch, item.resolved, result.inventory.values())
        self._touched.update((row.network, row.station) for row in result.inventory.values())
        logger.info(
            "%s: %d channel-days, %d created, %d extended, %d updated, %d skipped%s%s%s",
            batch,
            len(item.resolved.segments),
            len(result.created),
            len(result.extended),
            len(result.updated),
            len(item.resolved.skipped) + len(result.skipped),
            f", {len(item.unindexed)} unindexed" if item.unindexed else "",
            f", {len(item.mismatched)} ETag mismatches" if item.mismatched else "",
            f", {len(result.timing_irregular)} channel-days with timing changes" if result.timing_irregular else "",
        )

    def _commit(self, session: ic.Session, report: BuildReport, pending: _Pending, *, complete: bool) -> ic.Session:
        """Commit pending work (if any) and return a fresh writable session."""
        cfg = self.config
        if pending.last is not None and session.has_uncommitted_changes:
            update_inventory(zarr.open_group(session.store, mode="a"), pending.inventory.values())
            metadata: dict[str, Any] = {
                "build_scope": cfg.scope,
                "checkpoint": list(pending.last.key),
                "complete": complete,
                "batches": pending.batches,
                "station_days": pending.station_days,
            }
            if cfg.record_versions:
                metadata["object_versions"] = pending.versions
            message = f"build {cfg.scope}: {pending.first} .. {pending.last}"
            snapshot = session.commit(message, metadata=metadata)
            report.commits.append(snapshot)
            logger.info("committed %s (%d station-days): %s", snapshot, pending.station_days, message)
        elif complete and report.commits:
            # Nothing new since the last commit, but record that the build finished.
            snapshot = session.commit(
                f"build {cfg.scope}: complete",
                metadata={"build_scope": cfg.scope, "checkpoint": None, "complete": True},
                allow_empty=True,
            )
            report.commits.append(snapshot)
        pending.reset()
        return self.repo.writable_session(cfg.branch)

    def _stations_to_refresh(self) -> set[tuple[str, str]]:
        """Stations written this run, plus any whose metadata was never fetched (e.g. before a crash)."""
        try:
            root = zarr.open_group(self.repo.readonly_session(self.config.branch).store, mode="r")
        except zarr.errors.GroupNotFoundError:  # nothing has ever been written
            return set(self._touched)
        never = {(r.network, r.station) for r in read_inventory(root).values() if r.metadata_as_of_ns is None}
        return self._touched | never

    def _checkpoint(self) -> tuple[str, ...] | None:
        """Last batch key of an unfinished build of this scope (prefix + filters), if any."""
        try:
            ancestry = self.repo.ancestry(branch=self.config.branch)
            for i, snapshot in enumerate(ancestry):
                if i >= _RESUME_SEARCH_DEPTH:
                    break
                meta = snapshot.metadata or {}
                if meta.get("build_scope") != self.config.scope:
                    continue
                if meta.get("complete") or not meta.get("checkpoint"):
                    return None
                return tuple(meta["checkpoint"])
        except Exception as e:  # e.g. a brand-new repository without the branch
            logger.debug("no checkpoint: %s", e)
        return None


@dataclass
class _Pending:
    """Work written to the open session since the last commit."""

    batches: int = 0
    station_days: int = 0
    first: Batch | None = None
    last: Batch | None = None
    versions: dict[str, str | None] = field(default_factory=dict)
    inventory: dict[str, InventoryRow] = field(default_factory=dict)
    since: float = field(default_factory=time.monotonic)

    def add(self, batch: Batch, resolved: ResolvedManifest, rows: Iterable[InventoryRow]) -> None:
        merge_rows(self.inventory, rows)
        self.batches += 1
        self.station_days += len(batch.objects)
        self.first = self.first or batch
        self.last = batch
        for segment in resolved.segments:
            self.versions[segment.url] = segment.entry.version_id

    def age_minutes(self) -> float:
        return (time.monotonic() - self.since) / 60

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


T = TypeVar("T")
R = TypeVar("R")


def _ordered_prefetch(
    pool: ThreadPoolExecutor, fn: Callable[[T], R], items: Iterable[T], *, window: int
) -> Iterator[tuple[T, Future[R]]]:
    """Submit up to ``window`` items ahead, yielding ``(item, future)`` in input order."""
    in_flight: deque[tuple[T, Future[R]]] = deque()
    for item in items:
        in_flight.append((item, pool.submit(fn, item)))
        if len(in_flight) >= window:
            yield in_flight.popleft()
    while in_flight:
        yield in_flight.popleft()


def _reason_category(reason: str) -> str:
    """Collapse reasons that differ only in details (rates, URLs, dates)."""
    return reason.split(" (")[0].split(":")[0][:80]


def _extend_capped(target: list[str], values: Iterable[str]) -> None:
    for value in values:
        if len(target) >= _SAMPLE_LIMIT:
            return
        target.append(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
