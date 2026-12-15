"""VirtualiZarr parser for EarthScope station-day objects, via the catalog.

Implements the VirtualiZarr ``Parser`` protocol, ``parser(url, registry) ->
ManifestStore``. The ``url`` is a station-day object in the public open-data
bucket; the catalog says where each channel's records are in it, and the
``registry`` must resolve the bucket.

No miniSEED objects are downloaded: besides the catalog request (and a
``HEAD`` of the object), the parser range-reads the first record of each
channel to learn its sample rate and encoding.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

from virtualizarr.manifests import ManifestStore

from .arrays import build_channel_group, build_hierarchy, group_channels
from .catalog import CatalogClient
from .manifest import day_from_url
from .segments import ChannelSegment, SkippedChannel, resolve_segments

if TYPE_CHECKING:
    from obspec_utils.registry import ObjectStoreRegistry


def build_store(
    segments: Sequence[ChannelSegment],
    start: date,
    n_days: int,
    registry: ObjectStoreRegistry,
    *,
    attributes: Mapping[str, Any] | None = None,
    on_skip: Callable[[SkippedChannel], None] | None = None,
) -> ManifestStore:
    """Virtual store with one leaf per channel spanning ``n_days`` from ``start``.

    All channels share the window's time origin, so channels with equal sample
    rates have identical time axes. Days without data are missing chunks and
    read back as the fill value (NaN after CF decoding).
    """
    series, skipped = group_channels(segments)
    if on_skip is not None:
        for item in skipped:
            on_skip(item)
    leaves = [
        (s.spec, build_channel_group(s.spec, start, n_days, s.segments)) for s in series
    ]
    return ManifestStore(group=build_hierarchy(leaves, attributes), registry=registry)


class CatalogParser:
    """Parse one public station-day object into a virtual Zarr store.

    Parameters
    ----------
    verify_every_day
        Peek the first record of every channel-day instead of once per channel.
    client
        The :class:`~.catalog.CatalogClient` to use (default: a new one per call).
    """

    def __init__(self, *, verify_every_day: bool = False, client: CatalogClient | None = None) -> None:
        self.verify_every_day = verify_every_day
        self.client = client
        self.skipped: list[SkippedChannel] = []

    def __call__(self, url: str, registry: ObjectStoreRegistry) -> ManifestStore:
        day = day_from_url(url)
        if day is None:
            raise ValueError(f"not a station-day object: {url}")
        client = self.client or CatalogClient()
        try:
            manifest = client.manifest([url], day, day)
        finally:
            if self.client is None:
                client.close()
        segments, skipped = resolve_segments(
            manifest.entries, registry, verify_every_day=self.verify_every_day
        )
        self.skipped = skipped
        return build_store(
            segments,
            manifest.start,
            manifest.n_days,
            registry,
            on_skip=self.skipped.append,
        )
