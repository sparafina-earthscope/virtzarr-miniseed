"""Open virtual miniSEED stores as xarray DataTrees with a lazy time axis."""

from .chunked_index import ChunkedTimeIndex
from .index import RegularTimeIndex
from .open import (
    install_regular_time_index,
    install_time_index,
    open_lazy_datatree,
    open_lazy_datatree_parallel,
)
from .tears import find_time_tears
from .timing import find_timing_changes
from .zarr_meta import open_lazy_datatree_parallel_zarr_meta

__all__ = [
    "ChunkedTimeIndex",
    "RegularTimeIndex",
    "find_time_tears",
    "find_timing_changes",
    "install_regular_time_index",
    "install_time_index",
    "open_lazy_datatree",
    "open_lazy_datatree_parallel",
    "open_lazy_datatree_parallel_zarr_meta",
]
