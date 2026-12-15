"""Location and access for the EarthScope station-day miniSEED archive.

Manifest entries point at objects here (``preferred_object_path``); this
module supplies the obstore store / registry that reads them and, in
:mod:`.icechunk`, the matching Icechunk virtual chunk container.

The AWS Open Data bucket ``s3://earthscope-geophysical-data`` (us-east-2) is
publicly readable, so the default archive uses unsigned requests and needs no
AWS credentials. Objects follow::

    miniseed/<NET>/<YEAR>/<DOY>/<STA>.<NET>.<YEAR>.<DOY>

with each object holding every channel of one station for one UTC day.
See https://docs.earthscope.org/sponsored-open-data.

:meth:`OpenDataArchive.local` points the same layout at a local directory,
which is useful for tests and mirrored subsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from urllib.parse import urlparse

from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore, ObjectStore, S3Store

OPEN_DATA_BUCKET = "earthscope-geophysical-data"
OPEN_DATA_REGION = "us-east-2"
OPEN_DATA_PREFIX = "miniseed"


@dataclass(frozen=True)
class OpenDataArchive:
    """A station-day miniSEED archive laid out like the EarthScope open-data bucket.

    Parameters
    ----------
    root_url
        ``s3://bucket/`` or ``file:///abs/path/`` that holds ``prefix``.
    region
        AWS region of the bucket (ignored for ``file://``).
    prefix
        Top-level key prefix holding the network directories.
    anonymous
        Use unsigned S3 requests. True for the public open-data bucket.
    """

    root_url: str = f"s3://{OPEN_DATA_BUCKET}/"
    region: str = OPEN_DATA_REGION
    prefix: str = OPEN_DATA_PREFIX
    anonymous: bool = True

    def __post_init__(self) -> None:
        if self.scheme not in ("s3", "file"):
            raise ValueError(f"unsupported archive URL {self.root_url!r}; use s3:// or file://")
        if not self.root_url.endswith("/"):
            object.__setattr__(self, "root_url", self.root_url + "/")

    @classmethod
    def local(cls, path: str | Path, *, prefix: str = OPEN_DATA_PREFIX) -> OpenDataArchive:
        return cls(root_url=Path(path).absolute().as_uri() + "/", prefix=prefix)

    @property
    def scheme(self) -> str:
        return urlparse(self.root_url).scheme

    def key(self, network: str, station: str, day: date) -> str:
        """Object key of one station-day file, relative to ``root_url``."""
        return f"{self._day_prefix(network, day)}{station}.{network}.{day:%Y}.{day:%j}"

    def url(self, network: str, station: str, day: date) -> str:
        return self.root_url + self.key(network, station, day)

    @cached_property
    def object_store(self) -> ObjectStore:
        """An obstore store rooted at ``root_url``."""
        parsed = urlparse(self.root_url)
        if self.scheme == "s3":
            return S3Store(parsed.netloc, region=self.region, skip_signature=self.anonymous)
        return LocalStore(prefix=parsed.path)

    def registry(self) -> ObjectStoreRegistry:
        """Registry resolving every URL under ``root_url`` to :attr:`object_store`."""
        return ObjectStoreRegistry({self.root_url: self.object_store})

    def contains(self, url: str) -> bool:
        return url.startswith(self.root_url)

    def _day_prefix(self, network: str, day: date) -> str:
        return f"{self.prefix}/{network}/{day:%Y}/{day:%j}/"
