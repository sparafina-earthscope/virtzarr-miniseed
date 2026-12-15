"""Multi-day processing: resolve manifests, build virtual stores, ingest into Icechunk,
and refresh the inventory's station metadata."""

from .archive import OPEN_DATA_BUCKET, OPEN_DATA_PREFIX, OPEN_DATA_REGION, OpenDataArchive
from .build import ResolvedManifest, build_manifest_store, resolve_manifest
from .inventory import row_for, update_inventory, with_metadata
from .metadata import MetadataRefreshResult, refresh_metadata
from .icechunk import (
    IngestResult,
    ingest,
    local_repository,
    open_or_create_repository,
    open_repository,
    repository_config,
    virtual_chunk_container,
    virtual_chunk_credentials,
    write_resolved,
)

__all__ = [
    "OPEN_DATA_BUCKET",
    "OPEN_DATA_PREFIX",
    "OPEN_DATA_REGION",
    "IngestResult",
    "MetadataRefreshResult",
    "OpenDataArchive",
    "ResolvedManifest",
    "build_manifest_store",
    "ingest",
    "local_repository",
    "open_or_create_repository",
    "open_repository",
    "refresh_metadata",
    "repository_config",
    "resolve_manifest",
    "row_for",
    "update_inventory",
    "virtual_chunk_container",
    "virtual_chunk_credentials",
    "with_metadata",
    "write_resolved",
]
