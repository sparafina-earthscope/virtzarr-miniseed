"""Open an Icechunk repository built by ``earthscope-virtual-build`` for reading.

The repository's config records where its virtual chunks live (for the
EarthScope open-data archive, ``s3://earthscope-geophysical-data/``), but
Icechunk only fetches from those locations once the reader authorizes them.
:func:`open_repository` authorizes each recorded location: anonymously for
``s3://`` (the archive is public) and with local access for ``file://``.
Pass ``credentials`` to override any of them.

It also retries failed requests (:data:`READ_RETRIES`), which Icechunk applies
to virtual-chunk fetches too. Without this, a reader inherits whatever retry
settings the repository recorded when it was created (a repository created on
local disk records a single try), and one transient failure, e.g. a DNS
lookup while many workers open connections at once, fails the whole read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import icechunk as ic

# Up to 6 tries per request, backing off from 0.1 s to 5 s.
READ_RETRIES = ic.StorageRetriesSettings(max_tries=6, initial_backoff_ms=100, max_backoff_ms=5000)


def default_credentials(url_prefix: str) -> Any:
    """Credentials for a virtual-chunk location: anonymous S3, local files; ``None`` if unknown."""
    if url_prefix.startswith("s3://"):
        return ic.Credentials.S3(ic.s3_anonymous_credentials())
    if url_prefix.startswith("file://"):
        return ic.Credentials.LocalFileSystemAccess()
    return None


def open_repository(
    storage: ic.Storage,
    *,
    credentials: Mapping[str, Any] | None = None,
    config: ic.RepositoryConfig | None = None,
) -> ic.Repository:
    """Open the repository at ``storage`` with its virtual-chunk locations authorized.

    ``storage`` is any Icechunk storage, e.g.
    ``icechunk.s3_storage(bucket=..., prefix=..., region=..., from_env=True)``
    or ``icechunk.local_filesystem_storage(path)``. ``credentials`` maps a
    location's URL prefix to Icechunk credentials, replacing the default for
    that location (see :func:`default_credentials`); locations with neither
    are left unauthorized. ``config`` is merged over the stored config; if it
    sets no storage settings, :data:`READ_RETRIES` is applied.
    """
    stored = ic.Repository.fetch_config(storage)
    containers = (stored.virtual_chunk_containers or {}) if stored is not None else {}
    authorize = {prefix: default_credentials(prefix) for prefix in containers}
    authorize.update(credentials or {})
    authorize = {prefix: creds for prefix, creds in authorize.items() if creds is not None}
    config = config or ic.RepositoryConfig.default()
    if config.storage is None:
        config.storage = ic.StorageSettings(retries=READ_RETRIES)
    return ic.Repository.open(storage, config=config, authorize_virtual_chunk_access=authorize)
