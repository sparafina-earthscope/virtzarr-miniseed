"""A root-level inventory of every channel in a repository: the ``meta`` group.

One row per channel, stored as 1-D arrays (one per column, dimension
``record``) in a root group named ``meta``. This follows the layout of
`zarr-datafusion-search <https://github.com/developmentseed/zarr-datafusion-search>`_,
so the inventory can be queried with SQL through its DataFusion table
provider, as well as read as plain Zarr / xarray / pandas (see
:func:`open_inventory`).

Two kinds of columns, with separate owners:

* **Data columns** (path, ids, ``sample_rate``, ``dtype``, ``start``/``end``,
  ``timing_irregular_days``: how many of the channel's days changed timing
  within the day, see :func:`~earthscope_virtual.conventions.timing_irregular`;
  ``discontinuity_days`` / ``discontinuities``: how many days the EarthScope
  catalog reports time tears (gaps or overlaps) for, and how many tears in
  all; ``unordered_days``: days whose records are not in time order) are
  maintained by ingest, in the same commit as the references they describe.
  The catalog counts cover only days ingested since they were added (see
  ``day_catalog`` in :mod:`earthscope_virtual.conventions`); to find each tear
  exactly, use :func:`~earthscope_virtual.reader.find_time_tears`.
* **Metadata columns** (``site``, ``latitude``, ``longitude``, ``elevation``,
  ``sensor``, ``units``, ``metadata_as_of``, and the derived ``bbox``)
  describe the channel epoch in force at the channel's last sample. The
  builder may store them, but the reader ignores stored values:
  :func:`open_inventory` and :func:`export_inventory` fetch them live from
  ``fdsnws-station`` (:mod:`earthscope_virtual.stations`). They are for
  finding data, not for processing it.

``bbox`` is a WKB polygon (a zero-area box at the channel), empty when the
coordinates are unknown. The inventory is small: tens of thousands of rows
for the whole archive. Only Icechunk repositories carry one.
"""

from __future__ import annotations

import math
import struct
import time
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr
from zarr.dtype import VariableLengthBytes

from .stations import DEFAULT_STATION_URL, fetch_station_metadata

if TYPE_CHECKING:
    import pandas as pd

INVENTORY_GROUP = "meta"
_DATETIME = np.dtype("datetime64[ms]")
_STRING_COLUMNS = (
    "path", "source_id", "network", "station", "location", "channel", "dtype", "site", "sensor", "units",
)
_FLOAT_COLUMNS = ("sample_rate", "latitude", "longitude", "elevation")
_INT_COLUMNS = ("timing_irregular_days", "discontinuity_days", "discontinuities", "unordered_days")
_TIME_COLUMNS = {"start": "start_ns", "end": "end_ns", "metadata_as_of": "metadata_as_of_ns"}
METADATA_COLUMNS = ("site", "latitude", "longitude", "elevation", "sensor", "units")


@dataclass(frozen=True)
class InventoryRow:
    path: str
    source_id: str
    network: str
    station: str
    location: str
    channel: str
    sample_rate: float
    dtype: str
    start_ns: int  # first sample time
    end_ns: int  # last sample time
    timing_irregular_days: int = 0  # days whose timing changed within the day
    discontinuity_days: int = 0  # days the catalog reports time tears (gaps / overlaps) for
    discontinuities: int = 0  # the catalog's tears, summed over those days
    unordered_days: int = 0  # days whose records the catalog reports out of time order
    # StationXML (written by refresh_metadata only); unknown = "" / NaN.
    site: str = ""
    latitude: float = math.nan
    longitude: float = math.nan
    elevation: float = math.nan
    sensor: str = ""
    units: str = ""
    metadata_as_of_ns: int | None = None  # when the metadata was fetched; None = never

    def merge(self, other: InventoryRow) -> InventoryRow:
        """Combine with a newer row for the same channel.

        Data columns come from ``other`` and the time span widens. The
        metadata columns move together, from whichever row fetched them most
        recently, so values from different epochs are never mixed.
        """
        merged = replace(other, start_ns=min(self.start_ns, other.start_ns), end_ns=max(self.end_ns, other.end_ns))
        if (other.metadata_as_of_ns or -1) >= (self.metadata_as_of_ns or -1):
            return merged
        return replace(merged, **self.metadata(), metadata_as_of_ns=self.metadata_as_of_ns)

    def metadata(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in METADATA_COLUMNS}



def merge_rows(into: dict[str, InventoryRow], rows: Iterable[InventoryRow]) -> dict[str, InventoryRow]:
    """Merge ``rows`` into ``into`` (by path), in place; returns ``into``."""
    for row in rows:
        into[row.path] = into[row.path].merge(row) if row.path in into else row
    return into


def read_inventory(root: zarr.Group) -> dict[str, InventoryRow]:
    """The inventory stored under ``root``, keyed by channel path (empty if none)."""
    if INVENTORY_GROUP not in root:
        return {}
    group = root[INVENTORY_GROUP]
    assert isinstance(group, zarr.Group)
    if "path" not in group or group["path"].shape[0] == 0:  # type: ignore[union-attr]
        return {}
    n = group["path"].shape[0]  # type: ignore[union-attr]
    data: dict[str, Any] = {}
    for f in fields(InventoryRow):
        column = next((c for c, attr in _TIME_COLUMNS.items() if attr == f.name), f.name)
        if column not in group:  # written before this column existed
            data[f.name] = [f.default] * n
            continue
        values = np.asarray(group[column][:])  # type: ignore[index]
        if column in _TIME_COLUMNS:
            data[f.name] = [None if np.isnat(v) else int(v.astype("datetime64[ns]").astype("int64")) for v in values]
        else:
            data[f.name] = [v.item() if isinstance(v, np.generic) else v for v in values]
    rows = {}
    for i in range(n):
        row = InventoryRow(**{name: values[i] for name, values in data.items()})
        rows[row.path] = row
    return rows


def write_inventory(root: zarr.Group, rows: Mapping[str, InventoryRow]) -> None:
    """Replace the ``meta`` group under ``root`` with ``rows`` (sorted by path)."""
    ordered = [rows[p] for p in sorted(rows)]
    n = len(ordered)
    group = root.create_group(
        INVENTORY_GROUP,
        overwrite=True,
        attributes={
            "description": "one row per channel; see earthscope_virtual.inventory",
            "convention": "https://github.com/developmentseed/zarr-datafusion-search",
        },
    )

    def column(name: str, values: np.ndarray, dtype: Any, fill_value: Any) -> None:
        array = group.create_array(
            name, shape=(n,), chunks=(max(n, 1),), dtype=dtype, fill_value=fill_value, dimension_names=["record"]
        )
        if n:
            array[:] = values

    for name in _STRING_COLUMNS:
        column(name, np.array([getattr(r, name) for r in ordered], dtype=object), str, "")
    for name in _INT_COLUMNS:
        column(name, np.array([getattr(r, name) for r in ordered], dtype="int64"), "int64", 0)
    for name in _FLOAT_COLUMNS:
        column(name, np.array([getattr(r, name) for r in ordered], dtype="float64"), "float64", math.nan)
    for name, attr in _TIME_COLUMNS.items():
        values = np.array(
            [np.datetime64("NaT") if getattr(r, attr) is None else np.datetime64(getattr(r, attr), "ns") for r in ordered],
            dtype="datetime64[ns]",
        )
        column(name, values.astype(_DATETIME), _DATETIME, np.datetime64("NaT", "ms"))
    with warnings.catch_warnings():
        # Variable-length bytes has no ratified Zarr v3 spec yet (as in zarr-datafusion-search).
        warnings.filterwarnings("ignore", message=".*does not have a Zarr V3 specification.*")
        bboxes = np.array([_point_box_wkb(r.longitude, r.latitude) for r in ordered], dtype=object)
        column("bbox", bboxes, VariableLengthBytes(), b"")


def open_inventory(
    store: Any, *, station_metadata: bool = True, station_url: str = DEFAULT_STATION_URL
) -> pd.DataFrame:
    """The inventory of ``store`` (e.g. ``repo.readonly_session("main").store``) as a DataFrame.

    The data columns come from the store. With ``station_metadata`` (the
    default), the station-metadata columns are fetched live from
    ``fdsnws-station`` at ``station_url`` (see
    :func:`~earthscope_virtual.stations.fetch_station_metadata`); without it
    they are left out. Metadata stored in the repository is never used.
    """
    frame = _data_frame(read_inventory(zarr.open_group(store, mode="r")))
    if station_metadata and not frame.empty:
        frame = frame.join(fetch_station_metadata(frame, url=station_url), on="path")
    return frame


def export_inventory(
    store: Any, target: Any, *, station_metadata: bool = True, station_url: str = DEFAULT_STATION_URL
) -> None:
    """Copy the inventory of ``store`` into a plain Zarr store (e.g. a local path), replacing its ``meta`` group.

    The copy's metadata columns are fetched live, as :func:`open_inventory`
    does (empty without ``station_metadata``), with ``metadata_as_of`` set to now.

    zarr-datafusion-search 0.1 cannot read Icechunk 2 sessions directly
    (``ZarrTable.from_icechunk``), but queries the copy through
    ``ZarrTable.from_obstore(obstore.store.LocalStore(target), "/meta")``.
    """
    stored = read_inventory(zarr.open_group(store, mode="r"))
    blank: dict[str, Any] = {f.name: f.default for f in fields(InventoryRow) if f.name in METADATA_COLUMNS}
    rows = {path: replace(row, **blank, metadata_as_of_ns=None) for path, row in stored.items()}
    if station_metadata and rows:
        live = fetch_station_metadata(_data_frame(stored), url=station_url)
        as_of = time.time_ns()
        for path, meta in live.iterrows():
            values = {name: meta[name] for name in METADATA_COLUMNS}
            rows[str(path)] = replace(rows[str(path)], **values, metadata_as_of_ns=as_of)
    write_inventory(zarr.open_group(target, mode="a", zarr_format=3), rows)


def _data_frame(rows: Mapping[str, InventoryRow]) -> pd.DataFrame:
    """The data columns of ``rows`` as a DataFrame, with ``start`` / ``end`` as datetimes."""
    import pandas as pd

    frame = pd.DataFrame([vars(r) for r in rows.values()])
    if frame.empty:
        return frame
    frame = frame.drop(columns=[*METADATA_COLUMNS, "metadata_as_of_ns"])
    for name, attr in _TIME_COLUMNS.items():
        if attr in frame:
            frame[name] = pd.to_datetime(frame.pop(attr), unit="ns")
    return frame


def _point_box_wkb(lon: float, lat: float) -> bytes:
    """Little-endian WKB Polygon of zero area at (lon, lat); an empty polygon if unknown."""
    if math.isnan(lon) or math.isnan(lat):
        return struct.pack("<BII", 1, 3, 0)
    ring = [(lon, lat)] * 5
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(struct.pack("<dd", x, y) for x, y in ring)
