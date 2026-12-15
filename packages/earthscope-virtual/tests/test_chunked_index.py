"""ChunkedTimeIndex on its own: selection, slicing, equality, materialization."""

from __future__ import annotations

import numpy as np
import pytest

from earthscope_virtual import ChunkedTimeIndex
from earthscope_virtual.conventions import day_origin_ns, sample_offset_ns, timing_irregular

DAY = 86_400 * 10**9
DT = 100_000_000  # 10 Hz
PER = DAY // DT
T0 = int(np.datetime64("2024-10-01", "ns").astype("int64"))


def _index(**kw):
    origins = np.array([T0 + 30_000_000, T0 + DAY + 70_000_000, T0 + 2 * DAY + 30_000_000])
    return ChunkedTimeIndex(origins=origins, dt_ns=DT, per_chunk=PER, **kw)


def _ns(text):
    return int(np.datetime64(text, "ns").astype("int64"))


def test_slots_and_materialization():
    index = _index()
    assert index.size == 3 * PER and index.t0_ns == T0 + 30_000_000
    times = index.to_pandas_index().asi8
    assert times[PER - 1] == _ns("2024-10-01T23:59:59.930") and times[PER] == _ns("2024-10-02T00:00:00.070")
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(index.create_variables()["time"].values.astype("int64"), times)


def test_sel():
    index = _index()
    assert index.sel({"time": "2024-10-02T00:00:00.070"}).dim_indexers["time"] == PER
    assert index.sel({"time": "2024-10-01T23:59:59.999"}).dim_indexers["time"] == PER - 1  # at or before
    s = index.sel({"time": slice("2024-10-01T23:59:59.95", "2024-10-02T00:00:00.17")}).dim_indexers["time"]
    assert (s.start, s.stop) == (PER, PER + 2)
    s = index.sel({"time": slice("2024-10-02", "2024-10-02")}).dim_indexers["time"]  # a whole day
    assert (s.start, s.stop) == (PER, 2 * PER)
    s = index.sel({"time": slice("2020", "2021")}).dim_indexers["time"]
    assert s.start == s.stop == 0
    with pytest.raises(KeyError):
        index.sel({"time": "2024-09-30T23:00"})
    with pytest.raises(NotImplementedError):
        index.sel({"time": "2024-10-02"}, method="nearest")


def test_isel_and_equality():
    index = _index(block=2 * PER)
    part = index.isel({"time": slice(PER - 5, 2 * PER + 5)})
    assert isinstance(part, ChunkedTimeIndex) and part.size == PER + 10
    assert part.t0_ns == _ns("2024-10-01T23:59:59.530")
    assert part._dask_chunks() == (PER + 5, 5)  # block boundary at slot 2 * PER
    assert part.equals(_index(block=PER).isel({"time": slice(PER - 5, 2 * PER + 5)}))
    assert not part.equals(index)
    assert index.isel({"time": slice(None, None, 2)}) is None
    assert index.isel({"time": 3}) is None


def test_rejects_bad_origins():
    with pytest.raises(ValueError, match="increase"):
        ChunkedTimeIndex(origins=np.array([T0 + DAY, T0]), dt_ns=DT, per_chunk=PER)


def test_conventions_helpers():
    assert sample_offset_ns(T0 + 19_538_000, 25_000_000) == 19_538_000
    assert sample_offset_ns(T0 + 999_998_000, 10**9) == 0  # clock jitter around the second
    assert day_origin_ns(T0, None, DT, 30_000_000) == T0 + 30_000_000
    assert day_origin_ns(T0, T0 - 2 * DT + 70_000_000, DT, 30_000_000) == T0 + 70_000_000  # spill-over start
    assert not timing_irregular(T0 + 30_000_000, T0 + DAY - 70_000_000, DT)  # whole samples apart
    assert not timing_irregular(T0 + 69_539_000, T0 + DAY - 930_462_000, 10**9)  # 1 us jitter
    assert timing_irregular(T0 + 30_000_000, T0 + DAY - 50_000_000, DT)  # offset changed mid-day
