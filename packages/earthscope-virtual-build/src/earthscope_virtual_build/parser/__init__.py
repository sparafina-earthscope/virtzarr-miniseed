"""VirtualiZarr parsing of EarthScope station-day objects.

* :mod:`.catalog` reads the catalog's per-object content (byte ranges, hourly index);
* :mod:`.manifest` holds the resulting entries;
* :mod:`.segments` peeks each channel's first record for sample rate and encoding;
* :mod:`.arrays` turns segments into manifest arrays and groups;
* :mod:`.parser` exposes :class:`CatalogParser`, the VirtualiZarr parser;
* :mod:`.stationxml` fetches FDSN StationXML for the repository inventory.
"""

from .arrays import (
    LEAF_DT_ATTR,
    LEAF_T0_ATTR,
    ChannelSeries,
    ChannelSpec,
    build_channel_group,
    build_hierarchy,
    group_channels,
)
from .catalog import (
    DEFAULT_CATALOG_URL,
    CatalogClient,
    ObjectSource,
    catalog_manifest,
    parse_catalog_items,
    s3_source_lookup,
)
from .manifest import Manifest, ManifestEntry, day_from_url
from .parser import CatalogParser, build_store
from .segments import (
    ChannelProperties,
    ChannelSegment,
    SkipChannel,
    SkippedChannel,
    Verify,
    first_record_properties,
    peek_properties,
    resolve_segments,
)
from .stationxml import ChannelMetadata, StationDocument, StationXMLClient, fetch_documents

__all__ = [
    "DEFAULT_CATALOG_URL",
    "LEAF_DT_ATTR",
    "LEAF_T0_ATTR",
    "CatalogClient",
    "CatalogParser",
    "ChannelMetadata",
    "ChannelProperties",
    "ChannelSegment",
    "ChannelSeries",
    "ChannelSpec",
    "Manifest",
    "ManifestEntry",
    "ObjectSource",
    "SkipChannel",
    "SkippedChannel",
    "StationDocument",
    "StationXMLClient",
    "Verify",
    "build_channel_group",
    "build_hierarchy",
    "build_store",
    "catalog_manifest",
    "day_from_url",
    "fetch_documents",
    "first_record_properties",
    "group_channels",
    "parse_catalog_items",
    "peek_properties",
    "resolve_segments",
    "s3_source_lookup",
]
