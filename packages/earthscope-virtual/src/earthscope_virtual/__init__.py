"""Read virtual Zarr / Icechunk datasets over EarthScope's station-day miniSEED archive.

* :mod:`earthscope_virtual.codecs`: the Zarr codecs that decode miniSEED byte
  ranges and synthesize the time axis (registered with zarr on install);
* :mod:`earthscope_virtual.reader`: open stores as xarray DataTrees with a
  lazy time index;
* :mod:`earthscope_virtual.inventory`: the ``/meta`` table of channels;
* :mod:`earthscope_virtual.stations`: station metadata, fetched live from
  ``fdsnws-station``;
* :mod:`earthscope_virtual.repository`: open an Icechunk repository with its
  virtual-chunk locations authorized;
* :mod:`earthscope_virtual.conventions`: the on-disk layout.

Building datasets is a separate, internal package (``earthscope-virtual-build``).
"""

from .codecs import MseedCodec, MseedLayoutError, SyntheticTimeCodec
from .inventory import export_inventory, open_inventory
from .reader import (
    ChunkedTimeIndex,
    RegularTimeIndex,
    find_time_tears,
    find_timing_changes,
    install_regular_time_index,
    install_time_index,
    open_lazy_datatree,
    open_lazy_datatree_parallel,
    open_lazy_datatree_parallel_zarr_meta,
)
from .repository import open_repository
from .stations import fetch_station_metadata

__all__ = [
    "ChunkedTimeIndex",
    "MseedCodec",
    "MseedLayoutError",
    "RegularTimeIndex",
    "SyntheticTimeCodec",
    "export_inventory",
    "fetch_station_metadata",
    "find_time_tears",
    "find_timing_changes",
    "install_regular_time_index",
    "install_time_index",
    "open_inventory",
    "open_lazy_datatree",
    "open_lazy_datatree_parallel",
    "open_lazy_datatree_parallel_zarr_meta",
    "open_repository",
]
