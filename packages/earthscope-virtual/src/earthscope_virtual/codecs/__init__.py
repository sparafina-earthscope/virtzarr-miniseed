"""Zarr v3 codecs for virtual miniSEED arrays.

Both codecs are registered through the ``zarr.codecs`` entry-point group, so
any zarr reader with this package installed can decode stores built by it.
"""

from .mseed import CODEC_NAME as MSEED_CODEC_NAME
from .mseed import MseedCodec, MseedLayoutError
from .synthetic_time import CODEC_NAME as SYNTHETIC_TIME_CODEC_NAME
from .synthetic_time import SyntheticTimeCodec

__all__ = [
    "MSEED_CODEC_NAME",
    "SYNTHETIC_TIME_CODEC_NAME",
    "MseedCodec",
    "MseedLayoutError",
    "SyntheticTimeCodec",
]
