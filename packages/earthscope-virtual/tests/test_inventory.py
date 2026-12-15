"""The /meta inventory schema: write, read, merge, export."""

from __future__ import annotations

import math
import struct

import numpy as np
import pandas as pd
import zarr

from earthscope_virtual.inventory import (
    InventoryRow,
    _point_box_wkb,
    export_inventory,
    merge_rows,
    open_inventory,
    read_inventory,
    write_inventory,
)


def _row(path="XX/AAA/00.LHZ", start="2024-10-01", end="2024-10-01T23:59:59", **kw):
    net, sta, key = path.split("/")
    loc, cha = key.split(".")
    ns = lambda t: int(np.datetime64(t, "ns").astype("int64"))  # noqa: E731
    return InventoryRow(path=path, source_id=f"FDSN:{net}_{sta}_{loc}_{'_'.join(cha)}", network=net, station=sta,
                        location=loc, channel=cha, sample_rate=1.0, dtype="int32",
                        start_ns=ns(start), end_ns=ns(end), **kw)


def test_write_read_roundtrip(tmp_path):
    rows = {r.path: r for r in [_row(), _row("XX/BBB/00.BHZ", site="B", latitude=1.5, longitude=2.5,
                                             metadata_as_of_ns=5)]}
    root = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    write_inventory(root, rows)
    back = read_inventory(root)
    assert back.keys() == rows.keys()
    assert back["XX/BBB/00.BHZ"].site == "B" and back["XX/AAA/00.LHZ"].metadata_as_of_ns is None
    assert math.isnan(back["XX/AAA/00.LHZ"].latitude)
    assert back["XX/AAA/00.LHZ"].start_ns == rows["XX/AAA/00.LHZ"].start_ns


def test_merge_widens_span_and_keeps_newer_metadata():
    old = _row(site="old", metadata_as_of_ns=10)
    new = _row(start="2024-10-02", end="2024-10-02T23:59:59")  # data only, never refreshed
    merged = merge_rows({old.path: old}, [new])[old.path]
    assert merged.start_ns == old.start_ns and merged.end_ns == new.end_ns
    assert merged.site == "old" and merged.metadata_as_of_ns == 10


def test_open_and_export_without_station_metadata(tmp_path):
    src = str(tmp_path / "src.zarr")
    write_inventory(zarr.open_group(src, mode="w"), {"XX/AAA/00.LHZ": _row(site="stored", latitude=9.0)})
    export_inventory(src, str(tmp_path / "copy.zarr"), station_metadata=False)
    frame = open_inventory(src, station_metadata=False)
    pd.testing.assert_frame_equal(open_inventory(str(tmp_path / "copy.zarr"), station_metadata=False), frame)
    assert frame.loc[0, "start"] == pd.Timestamp("2024-10-01")
    assert "site" not in frame and "latitude" not in frame  # stored metadata is never used
    copy = read_inventory(zarr.open_group(str(tmp_path / "copy.zarr"), mode="r"))["XX/AAA/00.LHZ"]
    assert copy.site == "" and math.isnan(copy.latitude) and copy.metadata_as_of_ns is None


def test_open_and_export_fetch_station_metadata(tmp_path, httpx_mock):
    from test_stations import CHANNEL_TEXT, CHANNEL_URL, STATION_TEXT, STATION_URL

    httpx_mock.add_response(url=CHANNEL_URL, text=CHANNEL_TEXT, is_reusable=True)
    httpx_mock.add_response(url=STATION_URL, text=STATION_TEXT, is_reusable=True)
    src = str(tmp_path / "src.zarr")
    write_inventory(zarr.open_group(src, mode="w"),
                    {"XX/AAA/00.LHZ": _row(start="2024-07-01", end="2024-07-02", site="stale", latitude=9.0)})
    row = open_inventory(src).iloc[0]
    assert (row.site, row.latitude, row.sensor) == ("New site", 1.5, "New sensor")

    export_inventory(src, str(tmp_path / "copy.zarr"))
    copy = read_inventory(zarr.open_group(str(tmp_path / "copy.zarr"), mode="r"))["XX/AAA/00.LHZ"]
    assert (copy.site, copy.latitude, copy.elevation, copy.units) == ("New site", 1.5, 110.0, "m/s")
    assert copy.metadata_as_of_ns is not None


def test_point_box_wkb():
    wkb = _point_box_wkb(-122.5, 46.25)
    assert struct.unpack_from("<BIII", wkb) == (1, 3, 1, 5)
    assert struct.unpack_from("<dd", wkb, 13) == (-122.5, 46.25)
    assert struct.unpack("<BII", _point_box_wkb(float("nan"), 1.0)) == (1, 3, 0)
