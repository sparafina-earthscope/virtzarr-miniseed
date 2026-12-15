"""Persist virtual references from resolved manifests into an Icechunk repository.

The repository stores only references (URL, byte range, codec config); the
miniSEED bytes stay in the archive. A virtual chunk container registered for
the archive root lets readers resolve those references — anonymously for the
public open-data bucket.

:func:`ingest` is incremental and safe to re-run:

* a channel not yet in the repository is created spanning the manifest window;
* days after a channel's current end are appended (gaps become missing chunks);
* days inside a channel's current range overwrite that day's reference, which
  picks up late-arriving or republished data (with its new ETag);
* days before a channel's time origin are reported as skipped.

Trace references are pinned to each object's ETag, and every commit records
the version id and ETag of each object it references in its metadata.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import icechunk as ic
import numpy as np
import zarr
from earthscope_virtual.conventions import (
    CATALOG_FIELD_DIM,
    CATALOG_FIELDS,
    CATALOG_UNKNOWN,
    DAY_CATALOG_ARRAY,
    DAY_DIM,
    DAY_TIMES_ARRAY,
    DISCONTINUITIES,
    FIRST_MARK,
    LAST_MARK,
    LEAF_DT_ATTR,
    LEAF_T0_ATTR,
    LEGACY_DAY_START_ARRAY,
    MARK_DIM,
    N_MARKS,
    TIME_ORDERED,
    timing_irregular,
)
from earthscope_virtual.inventory import InventoryRow, merge_rows
from virtualizarr.manifests import ManifestStore

from .._time import NS_PER_DAY, day_of_ns
from ..parser.arrays import (
    CATALOG_DTYPE,
    DAY_CATALOG_ATTRS,
    DAY_DTYPE,
    DAY_TIMES_ATTRS,
    ChannelSeries,
    ChannelSpec,
    build_channel_group,
    day_catalog_values,
    trace_description,
    day_times_values,
    group_channels,
)
from ..parser.segments import ChannelSegment, SkippedChannel
from .archive import OpenDataArchive
from .build import ResolvedManifest, root_attributes
from .inventory import row_for
from .inventory import update_inventory as _update_inventory

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# repository setup
# ---------------------------------------------------------------------------


def virtual_chunk_container(archive: OpenDataArchive) -> ic.VirtualChunkContainer:
    store: ic.AnyObjectStoreConfig
    if archive.scheme == "s3":
        store = ic.s3_store(region=archive.region, anonymous=archive.anonymous)
    else:
        store = ic.local_filesystem_store(urlparse(archive.root_url).path)
    return ic.VirtualChunkContainer(archive.root_url, store)


def virtual_chunk_credentials(archive: OpenDataArchive) -> dict[str, Any]:
    """``authorize_virtual_chunk_access`` mapping for ``archive``."""
    if archive.scheme == "file":
        return {archive.root_url: ic.Credentials.LocalFileSystemAccess()}
    if archive.anonymous:
        return {archive.root_url: ic.Credentials.S3(ic.s3_anonymous_credentials())}
    return {archive.root_url: ic.Credentials.S3(ic.s3_from_env_credentials())}


# Days per manifest shard along `time`. Appending to a long array then rewrites
# only its newest shard on commit, rather than every reference it holds.
MANIFEST_SPLIT_DAYS = 365
# Days per chunk of the native day_times array: 16 x 26 x 8 B = 3.3 KB, under
# the inline threshold, so its chunks live inside the manifest.
DAY_CHUNK_DAYS = 16
# Days per chunk of day_catalog: 256 x 2 x 4 B = 2 KB, also inlined.
CATALOG_CHUNK_DAYS = 256
# Manifests fetched and rewritten at once during a commit (Icechunk's default
# is 1). A commit rewrites about two manifests per touched channel, so one at a
# time made commits of a few thousand channels take minutes on S3.
COMMIT_MANIFEST_CONCURRENCY = 16
# Store chunks up to this size inside Icechunk's manifests rather than as
# separate objects; covers the day bounds and the inventory columns.
INLINE_CHUNK_THRESHOLD_BYTES = 4096


def repository_config(
    archive: OpenDataArchive, config: ic.RepositoryConfig | None = None
) -> ic.RepositoryConfig:
    """Repository config with the archive's virtual chunk container, chunk inlining, manifest splitting and commit concurrency.

    Settings already present on ``config`` are kept.
    """
    config = config or ic.RepositoryConfig.default()
    config.set_virtual_chunk_container(virtual_chunk_container(archive))
    if config.inline_chunk_threshold_bytes is None:
        config.inline_chunk_threshold_bytes = INLINE_CHUNK_THRESHOLD_BYTES
    manifest = config.manifest or ic.ManifestConfig()
    if manifest.splitting is None:
        manifest.splitting = ic.ManifestSplittingConfig.from_dict(
            {
                ic.ManifestSplitCondition.AnyArray(): {
                    ic.ManifestSplitDimCondition.DimensionName("time"): MANIFEST_SPLIT_DAYS
                }
            }
        )
    if manifest.max_concurrent_manifest_fetches_during_commit is None:
        manifest.max_concurrent_manifest_fetches_during_commit = COMMIT_MANIFEST_CONCURRENCY
    config.manifest = manifest
    return config


def open_or_create_repository(
    storage: ic.Storage,
    archive: OpenDataArchive | None = None,
    *,
    config: ic.RepositoryConfig | None = None,
) -> ic.Repository:
    """Open (or create) a repository wired to read virtual chunks from ``archive``.

    Use :func:`icechunk.s3_storage`, :func:`icechunk.local_filesystem_storage`,
    etc. to build ``storage``.
    """
    archive = archive or OpenDataArchive()
    return ic.Repository.open_or_create(
        storage=storage,
        config=repository_config(archive, config),
        authorize_virtual_chunk_access=virtual_chunk_credentials(archive),
    )


def open_repository(
    storage: ic.Storage,
    archive: OpenDataArchive | None = None,
    *,
    config: ic.RepositoryConfig | None = None,
) -> ic.Repository:
    """Open an existing repository for reading (or further ingests)."""
    archive = archive or OpenDataArchive()
    return ic.Repository.open(
        storage=storage,
        config=repository_config(archive, config),
        authorize_virtual_chunk_access=virtual_chunk_credentials(archive),
    )


def local_repository(path: str | Path, archive: OpenDataArchive | None = None) -> ic.Repository:
    """Convenience: open or create a repository on the local filesystem."""
    return open_or_create_repository(ic.local_filesystem_storage(str(path)), archive)


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


@dataclass
class IngestResult:
    snapshot_id: str | None
    created: list[str] = field(default_factory=list)
    extended: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[SkippedChannel] = field(default_factory=list)
    # Inventory rows for the channels written (see processing.inventory).
    inventory: dict[str, InventoryRow] = field(default_factory=dict)
    # Channel-days written whose timing changed within the day (path, day):
    # samples after the change are rounded to the day's grid (see
    # earthscope_virtual.conventions.timing_irregular).
    timing_irregular: list[tuple[str, date]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"snapshot {self.snapshot_id}: {len(self.created)} channels created, "
            f"{len(self.extended)} extended, {len(self.updated)} updated in place, "
            f"{len(self.skipped)} channel-days skipped"
            + (f", {len(self.timing_irregular)} channel-days with timing changes" if self.timing_irregular else "")
        )


@dataclass(frozen=True)
class _ExistingLeaf:
    t0_ns: int
    n_days: int
    dt_ns: int
    dtype: str
    per_day: bool  # has day_times (per-day origins)

    @property
    def first_day(self) -> date:
        return day_of_ns(self.t0_ns)

    @property
    def time_offset_ns(self) -> int:
        return self.t0_ns % NS_PER_DAY

    @property
    def end(self) -> date:
        """First day after the array's current extent."""
        return self.first_day + timedelta(days=self.n_days)


def write_resolved(
    session: ic.Session,
    resolved: ResolvedManifest,
    *,
    update_inventory: bool = True,
) -> IngestResult:
    """Write the references in ``resolved`` into an open writable ``session``, without committing.

    Use this to batch several manifests into one commit; :func:`ingest` is the
    one-manifest, one-commit convenience. ``snapshot_id`` on the result is
    always ``None``.

    The ``meta`` inventory is updated too, unless ``update_inventory=False``;
    then the caller must pass ``result.inventory`` to
    :func:`~earthscope_virtual_build.processing.inventory.update_inventory` before
    committing (worthwhile when batching many writes into one commit).
    """
    series_list, skipped = group_channels(resolved.segments)
    result = IngestResult(snapshot_id=None, skipped=skipped)
    if not series_list:
        return result

    store = session.store
    root = zarr.open_group(store, mode="a", zarr_format=3)
    # Add what's missing (a repository built before an attribute existed gets
    # it); never overwrite what's there.
    missing = {k: v for k, v in root_attributes(resolved).items() if k not in root.attrs}
    if missing:
        root.attrs.update(missing)
    for series in series_list:
        _ingest_series(store, root, resolved, series, result)
    if update_inventory:
        _update_inventory(root, result.inventory.values())
    return result


def ingest(
    repo: ic.Repository,
    resolved: ResolvedManifest,
    *,
    branch: str = "main",
    message: str | None = None,
) -> IngestResult:
    """Write the references in ``resolved`` to ``branch`` of ``repo`` and commit.

    Each trace chunk is pinned to its object's ETag (``preferred_etag``), so
    Icechunk refuses to read it if the object is later replaced; entries
    without an ETag fall back to a last-modified pin at resolve time. The
    commit metadata records every referenced object's version id and ETag.

    Returns an :class:`IngestResult`; ``snapshot_id`` is ``None`` when there was
    nothing to write.
    """
    session = repo.writable_session(branch)
    result = write_resolved(session, resolved)
    if not session.has_uncommitted_changes:
        logger.info("nothing to commit for %s", resolved.summary())
        return result
    result.snapshot_id = session.commit(
        message or f"ingest {','.join(resolved.networks)} {resolved.start}..{resolved.end}",
        metadata={
            "start": resolved.start.isoformat(),
            "end": resolved.end.isoformat(),
            "channel_days": len(resolved.segments),
            "skipped": len(result.skipped),
            "objects": resolved.object_versions(),
        },
    )
    logger.info(result.summary())
    return result


def _ingest_series(
    store: ic.IcechunkStore,
    root: zarr.Group,
    resolved: ResolvedManifest,
    series: ChannelSeries,
    result: IngestResult,
) -> None:
    spec = series.spec
    existing = _existing_leaf(root, spec.path)

    if existing is None:
        root.require_group(spec.network).require_group(spec.station)
        _write_structure(store, series, spec.path, resolved.start, resolved.n_days, None, mode="w-")
        _write_trace_refs(store, spec.path, resolved.start, series.segments.values(), resolved)
        if spec.per_day_origins:
            _write_days(store, root, spec, resolved.start, resolved.n_days, series.segments.values(), result)
        _record_inventory(result, root, series, series.segments.values())
        result.created.append(spec.path)
        return

    if existing.dt_ns != spec.grid.dt_ns or existing.dtype != spec.dtype:
        reason = f"incompatible with stored array ({existing.dtype}, dt={existing.dt_ns} ns)"
        result.skipped.extend(SkippedChannel(s.url, spec.source_id, reason) for s in series.segments.values())
        return

    before = [s for d, s in series.segments.items() if d < existing.first_day]
    inside = [s for d, s in series.segments.items() if existing.first_day <= d < existing.end]
    after = [s for d, s in series.segments.items() if d >= existing.end]
    reason = f"before the array origin {existing.first_day}"
    result.skipped.extend(SkippedChannel(s.url, spec.source_id, reason) for s in before)

    # New chunks must match the stored array's codec: its default offset, and
    # whether it has per-day origins.
    spec = replace(spec, time_offset_ns=existing.time_offset_ns, per_day_origins=existing.per_day)
    series = replace(series, spec=spec)

    if resolved.end >= existing.end:
        # Grow the arrays through the end of the window, keeping the original
        # time origin in the leaf attributes.
        n_new = (resolved.end - existing.end).days + 1
        _write_structure(store, series, spec.path, existing.end, n_new, existing.t0_ns, append_dim="time")
        result.extended.append(spec.path)
    if inside:
        result.updated.append(spec.path)
    _write_trace_refs(store, spec.path, existing.first_day, inside + after, resolved)
    _add_missing_trace_attrs(root, spec)
    if existing.per_day:
        n_days = max(existing.n_days, (resolved.end - existing.first_day).days + 1)
        _write_days(store, root, spec, existing.first_day, n_days, inside + after, result)
    _record_inventory(result, root, series, inside + after)


def _record_inventory(
    result: IngestResult, root: zarr.Group, series: ChannelSeries, segments: Iterable[ChannelSegment]
) -> None:
    row = row_for(series.spec, segments)
    if row is None:
        return
    if series.spec.per_day_origins:
        # Counted over the whole stored arrays, so re-ingesting a day never double counts.
        tear_days, tears, unordered = _count_catalog_days(root, series.spec)
        row = replace(
            row,
            timing_irregular_days=_count_irregular_days(root, series.spec),
            discontinuity_days=tear_days,
            discontinuities=tears,
            unordered_days=unordered,
        )
    merge_rows(result.inventory, [row])


def _write_days(
    store: ic.IcechunkStore,
    root: zarr.Group,
    spec: ChannelSpec,
    first_day: date,
    n_days: int,
    segments: Iterable[ChannelSegment],
    result: IngestResult,
) -> None:
    """Record each written day in ``day_times`` (sample times, hour marks) and ``day_catalog``; flag mid-day timing changes.

    Both are plain Zarr arrays (virtualizarr can only append along ``time``),
    created or grown to ``n_days`` and written one slice per call. A leaf
    written before ``day_catalog`` existed gets one, -1 (unknown) for its
    earlier days.
    """
    segments = list(segments)
    group = root[spec.path]
    assert isinstance(group, zarr.Group)
    times = _day_table(group, DAY_TIMES_ARRAY, n_days, N_MARKS, DAY_DTYPE, np.datetime64("NaT", "ns"),
                       DAY_CHUNK_DAYS, MARK_DIM, DAY_TIMES_ATTRS)
    catalog = _day_table(group, DAY_CATALOG_ARRAY, n_days, len(CATALOG_FIELDS), CATALOG_DTYPE, CATALOG_UNKNOWN,
                         CATALOG_CHUNK_DAYS, CATALOG_FIELD_DIM, DAY_CATALOG_ATTRS)
    if not segments:
        return
    lo = (min(s.day for s in segments) - first_day).days
    hi = (max(s.day for s in segments) - first_day).days + 1
    by_day = {s.day: s for s in segments}
    written = np.zeros(hi - lo, dtype=bool)
    written[[(s.day - first_day).days - lo for s in segments]] = True
    # Days in [lo, hi) that this write has nothing for keep their stored values;
    # a rewritten day is replaced as a whole (its old hour marks no longer apply).
    for table, values in (
        (times, day_times_values(first_day + timedelta(days=lo), hi - lo, by_day)),
        (catalog, day_catalog_values(first_day + timedelta(days=lo), hi - lo, by_day)),
    ):
        table[lo:hi] = np.where(written[:, None], values, table[lo:hi])

    for segment in segments:
        start, end = segment.entry.start_ns, segment.entry.end_ns
        if start is not None and end is not None and timing_irregular(start, end, spec.grid.dt_ns):
            result.timing_irregular.append((spec.path, segment.day))


def _add_missing_trace_attrs(root: zarr.Group, spec: ChannelSpec) -> None:
    """Give a leaf built before an attribute existed its ``trace`` description; never overwrite."""
    trace = root[f"{spec.path}/trace"]
    missing = {k: v for k, v in trace_description(spec).items() if k not in trace.attrs}
    if missing:
        trace.attrs.update(missing)


def _day_table(
    group: zarr.Group, name: str, n_days: int, n_cols: int, dtype: np.dtype, fill_value: Any,
    chunk_days: int, col_dim: str, attributes: dict[str, Any],
) -> zarr.Array:
    """The leaf's per-day table ``name``, created or grown to ``n_days`` rows."""
    try:
        table = group[name]
        assert isinstance(table, zarr.Array)
        if table.shape[0] < n_days:
            table.resize((n_days, n_cols))
        return table
    except KeyError:
        return group.create_array(
            name,
            shape=(n_days, n_cols),
            chunks=(chunk_days, n_cols),
            dtype=dtype,
            fill_value=fill_value,
            dimension_names=[DAY_DIM, col_dim],
            attributes=dict(attributes),
        )


def _count_catalog_days(root: zarr.Group, spec: ChannelSpec) -> tuple[int, int, int]:
    """(days with catalog tears, tears in all, days out of time order) over the stored ``day_catalog``."""
    group = root[spec.path]
    assert isinstance(group, zarr.Group)
    if DAY_CATALOG_ARRAY not in group:
        return 0, 0, 0
    table = np.asarray(group[DAY_CATALOG_ARRAY][:])  # type: ignore[index]
    tears = table[:, DISCONTINUITIES]
    return int((tears > 0).sum()), int(tears[tears > 0].sum()), int((table[:, TIME_ORDERED] == 0).sum())


def _count_irregular_days(root: zarr.Group, spec: ChannelSpec) -> int:
    group = root[spec.path]
    assert isinstance(group, zarr.Group)
    if DAY_TIMES_ARRAY not in group:
        return 0
    table = np.asarray(group[DAY_TIMES_ARRAY][:, [FIRST_MARK, LAST_MARK]]).astype("int64")  # type: ignore[index]
    nat = np.iinfo(np.int64).min
    return sum(
        timing_irregular(int(s), int(e), spec.grid.dt_ns) for s, e in table if s != nat and e != nat
    )


def _write_structure(
    store: ic.IcechunkStore,
    series: ChannelSeries,
    path: str,
    start: date,
    n_days: int,
    t0_ns: int | None,
    **kwargs: Any,
) -> None:
    """Create or extend a leaf via virtualizarr, with no trace references yet.

    virtualizarr writes the array metadata, the attributes and the inlined
    time chunks; trace references are written separately by
    :func:`_write_trace_refs`, because virtualizarr cannot pin per-chunk ETags.
    """
    leaf = build_channel_group(series.spec, start, n_days, {}, t0_ns=t0_ns, day_arrays=False)
    # Keep `time` virtual: by default virtualizarr loads dimension coordinates,
    # which would materialize every timestamp (17M per channel-day at 200 Hz)
    # only to write it back as 8-byte synthetic-time chunks.
    vds = ManifestStore(group=leaf).to_virtual_dataset(loadable_variables=[], decode_times=False)
    vds.vz.to_icechunk(store, group=path, **kwargs)


def _write_trace_refs(
    store: ic.IcechunkStore,
    path: str,
    first_day: date,
    segments: Iterable[ChannelSegment],
    resolved: ResolvedManifest,
) -> None:
    chunks = [
        ic.VirtualChunkSpec(
            index=[(segment.day - first_day).days],
            location=segment.url,
            offset=segment.offset,
            length=segment.length,
            etag_checksum=segment.etag,
            last_updated_at_checksum=None if segment.etag else resolved.pinned_at,
        )
        for segment in segments
    ]
    if chunks:
        store.set_virtual_refs(f"{path}/trace", chunks)


def _existing_leaf(root: zarr.Group, path: str) -> _ExistingLeaf | None:
    try:
        group = root[path]
    except KeyError:
        return None
    if not isinstance(group, zarr.Group) or LEAF_T0_ATTR not in group.attrs:
        raise ValueError(f"{path!r} exists in the repository but is not an earthscope_virtual leaf")
    trace = group["trace"]
    assert isinstance(trace, zarr.Array)
    t0_ns = int(group.attrs[LEAF_T0_ATTR])  # type: ignore[arg-type]
    dt_ns = int(group.attrs[LEAF_DT_ATTR])  # type: ignore[arg-type]
    if t0_ns % NS_PER_DAY >= dt_ns:
        raise ValueError(f"{path!r} has a time origin that is not within one sample of a UTC day boundary")
    if LEGACY_DAY_START_ARRAY in group or "day_bounds" in group:
        raise ValueError(f"{path!r} uses an earlier per-day layout, which this version cannot append to; rebuild the repository")
    return _ExistingLeaf(
        t0_ns=t0_ns,
        n_days=trace.shape[0] // trace.chunks[0],
        dt_ns=dt_ns,
        dtype=str(trace.dtype),
        per_day=DAY_TIMES_ARRAY in group,
    )
