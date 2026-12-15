"""Bulk-build Icechunk repositories from the EarthScope open-data bucket.

``build-icechunk PREFIX --repo s3://bucket/path`` (or ``python -m build_ic``)
lists every station-day object under PREFIX, looks each one up in the
EarthScope catalog (one request in flight by default), and writes ETag-pinned
virtual references with :mod:`earthscope_virtual`. See :mod:`build_ic.builder`
for the operational pattern (batching, commit cadence, resume).
"""

from .builder import BuildConfig, BuildReport, IcechunkBuilder
from .listing import Batch, Selection, StationDayObject, iter_batches, iter_station_days, plan_batches
from .manifests import CatalogManifests, ManifestProvider

__all__ = [
    "Batch",
    "BuildConfig",
    "BuildReport",
    "CatalogManifests",
    "IcechunkBuilder",
    "ManifestProvider",
    "Selection",
    "StationDayObject",
    "iter_batches",
    "iter_station_days",
    "plan_batches",
]
