"""Build virtual Zarr / Icechunk datasets over EarthScope's station-day miniSEED archive.

Internal: readers only need the public ``earthscope-virtual`` package, whose
codecs, conventions and inventory schema this package writes against.

* :mod:`earthscope_virtual_build.parser`: where each channel's records are
  (the EarthScope catalog), the VirtualiZarr parser,
  the peek / array-building steps, and the StationXML client;
* :mod:`earthscope_virtual_build.processing`: resolving manifests against the
  open-data archive, building stores, ETag-pinned Icechunk ingest, and the
  ``/meta`` inventory's StationXML refresh.

The bulk builder and its command-line tools are in :mod:`build_ic`.
"""

from .parser import CatalogClient, CatalogParser, StationXMLClient, catalog_manifest
from .processing import (
    OpenDataArchive,
    build_manifest_store,
    ingest,
    local_repository,
    open_or_create_repository,
    open_repository,
    refresh_metadata,
    resolve_manifest,
)

__all__ = [
    "CatalogClient",
    "CatalogParser",
    "OpenDataArchive",
    "StationXMLClient",
    "build_manifest_store",
    "catalog_manifest",
    "ingest",
    "local_repository",
    "open_or_create_repository",
    "open_repository",
    "refresh_metadata",
    "resolve_manifest",
]
