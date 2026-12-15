"""Find where a batch's channels live: the EarthScope catalog, gently.

A provider is any callable ``(Batch) -> Manifest``. :class:`CatalogManifests`
asks the catalog about each listed object (one ``HEAD`` of the public object
and one catalog request per station-day; see
:class:`~earthscope_virtual_build.parser.CatalogClient`). At most
``max_active_requests`` catalog requests are in flight across all threads of
the build; a request backing off after a 429/5xx keeps its slot, so the whole
build pauses rather than letting another request hit a struggling service.
Tests substitute their own providers.
"""

from __future__ import annotations

from collections.abc import Callable

from earthscope_virtual_build.parser import CatalogClient, Manifest

from .listing import Batch

ManifestProvider = Callable[[Batch], Manifest]

DEFAULT_MAX_ACTIVE_REQUESTS = 1


class CatalogManifests:
    """Catalog entries for every listed object of a batch."""

    def __init__(self, client: CatalogClient | None = None) -> None:
        self.client = client or CatalogClient(max_active_requests=DEFAULT_MAX_ACTIVE_REQUESTS)

    def __call__(self, batch: Batch) -> Manifest:
        return self.client.manifest((o.url for o in batch.objects), batch.start, batch.end)

    def close(self) -> None:
        self.client.close()
