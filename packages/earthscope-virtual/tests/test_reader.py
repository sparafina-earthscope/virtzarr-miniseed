"""Reader tests on leaf groups written with plain zarr (no build package)."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest

from earthscope_virtual import (
    ChunkedTimeIndex,
    open_lazy_datatree,
    open_lazy_datatree_parallel,
    open_lazy_datatree_parallel_zarr_meta,
)

from ev_testing import INT32_FILL, NS_PER_DAY, synth_mseed, write_leaf

DAY0_NS = int(np.datetime64("2024-10-01", "ns").astype("int64"))
LHZ = "FDSN:XX_AAA_00_L_H_Z"
BHZ = "FDSN:XX_AAA_00_B_H_Z"
OLD = "FDSN:XX_BBB_00_L_H_Z"


def _t(text: str) -> np.datetime64:
    return np.datetime64(text, "ns")


@pytest.fixture
def store(tmp_path):
    # XX/AAA/00.LHZ: 1 Hz on the second, days 0 and 2 (day 1 missing).
    lhz = {
        0: synth_mseed(np.arange(3600, dtype=np.int32), sourceid=LHZ, samprate=1.0,
                       starttime_str="2024-10-01T06:00:00Z"),
        2: synth_mseed(np.arange(100, 200, dtype=np.int32), sourceid=LHZ, samprate=1.0,
                       starttime_str="2024-10-03T00:00:00Z"),
    }
    write_leaf(tmp_path, "XX/AAA/00.LHZ", source_id=LHZ, sample_rate=1.0,
               first_day_ns=DAY0_NS, n_days=3, days=lhz)
    # XX/AAA/00.BHZ: 10 Hz sampling 30 ms past each 100 ms step on day 0, then
    # 70 ms past from day 1 (e.g. after a restart); day 2 missing. Each day has
    # its first and last 100 samples.
    def day(first: str, last: str, base: int) -> bytes:
        return synth_mseed(np.arange(base, base + 100, dtype=np.int32), sourceid=BHZ, samprate=10.0,
                           starttime_str=first) + \
            synth_mseed(np.arange(base + 100, base + 200, dtype=np.int32), sourceid=BHZ, samprate=10.0,
                        starttime_str=last)
    bhz = {
        0: day("2024-10-01T00:00:00.030Z", "2024-10-01T23:59:50.030Z", 0),
        1: day("2024-10-02T00:00:00.070Z", "2024-10-02T23:59:50.070Z", 1000),
    }
    write_leaf(tmp_path, "XX/AAA/00.BHZ", source_id=BHZ, sample_rate=10.0,
               first_day_ns=DAY0_NS, n_days=3, days=bhz, time_offset_ns=30_000_000)
    # XX/BBB/00.LHZ: the older format (no data_start, one fixed offset).
    old = {0: synth_mseed(np.arange(60, dtype=np.int32), sourceid=OLD, samprate=1.0,
                          starttime_str="2024-10-01T12:00:00Z")}
    write_leaf(tmp_path, "XX/BBB/00.LHZ", source_id=OLD, sample_rate=1.0,
               first_day_ns=DAY0_NS, n_days=1, days=old, per_day=False)
    return str(tmp_path)


@pytest.mark.parametrize("opener", [open_lazy_datatree, open_lazy_datatree_parallel, open_lazy_datatree_parallel_zarr_meta])
def test_open_is_lazy_with_chunked_time_index(store, opener):
    leaf = opener(store)["XX/AAA/00.LHZ"]
    assert isinstance(leaf.ds.xindexes["time"], ChunkedTimeIndex)
    assert isinstance(leaf["time"].data, da.Array) and isinstance(leaf["trace"].data, da.Array)
    assert leaf["time"].chunks == leaf["trace"].chunks
    assert "day_times" not in leaf.ds and "day" not in leaf.ds.dims


def test_values_and_gaps(store):
    trace = open_lazy_datatree(store)["XX/AAA/00.LHZ"]["trace"]
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-01T06:00:00", "2024-10-01T06:59:59")).values,
                                  np.arange(3600))
    assert np.isnan(trace.sel(time="2024-10-01T05:59:59").values)
    assert np.isnan(trace.sel(time="2024-10-02").values).all()  # missing chunk
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-03T00:00:00", "2024-10-03T00:01:39")).values,
                                  np.arange(100, 200))


def test_per_day_origins_follow_offset_changes(store):
    leaf = open_lazy_datatree(store)["XX/AAA/00.BHZ"]
    time, trace, per_day = leaf["time"].values, leaf["trace"], 864_000
    assert time[0] == _t("2024-10-01T00:00:00.030")
    assert time[per_day - 1] == _t("2024-10-01T23:59:59.930")
    assert time[per_day] == _t("2024-10-02T00:00:00.070")  # the new offset, exactly
    assert time[2 * per_day - 1] == _t("2024-10-02T23:59:59.970")
    assert time[2 * per_day] == _t("2024-10-03T00:00:00.030")  # no data: the default offset
    # Every sample of both days, including each day's last, at its real time.
    np.testing.assert_array_equal(trace.sel(time=slice(None, "2024-10-01T00:00:09.930")).values, np.arange(100))
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-01T23:59:50.030", "2024-10-01T23:59:59.930")).values,
                                  np.arange(100, 200))
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-02T00:00:00.070", "2024-10-02T00:00:09.970")).values,
                                  np.arange(1000, 1100))
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-02T23:59:50.070", "2024-10-02T23:59:59.970")).values,
                                  np.arange(1100, 1200))


def test_selection_across_the_day_boundary(store):
    trace = open_lazy_datatree(store)["XX/AAA/00.BHZ"]["trace"]
    window = trace.sel(time=slice("2024-10-01T23:59:59.95", "2024-10-02T00:00:00.1"))
    np.testing.assert_array_equal(window["time"].values, [_t("2024-10-02T00:00:00.070")])
    # A scalar label selects the sample at or before it.
    assert trace.sel(time="2024-10-02T00:00:00.000").values == 199
    assert trace["time"].sel(time="2024-10-02T00:00:00.000").values == _t("2024-10-01T23:59:59.930")


def test_older_leaves_use_one_offset(store, tmp_path):
    import zarr

    group = zarr.open_group(store, mode="r")["XX/BBB/00.LHZ"]
    assert "time" in group and "day_times" not in group  # really the older layout
    leaf = open_lazy_datatree(store)["XX/BBB/00.LHZ"]
    assert isinstance(leaf.ds.xindexes["time"], ChunkedTimeIndex)
    assert leaf["time"].values[0] == _t("2024-10-01T00:00:00")
    np.testing.assert_array_equal(leaf["trace"].sel(time=slice("2024-10-01T12:00:00", "2024-10-01T12:00:59")).values,
                                  np.arange(60))


def test_parallel_matches_sequential(store):
    seq, par = open_lazy_datatree(store), open_lazy_datatree_parallel(store)
    for path in ("XX/AAA/00.LHZ", "XX/AAA/00.BHZ", "XX/BBB/00.LHZ"):
        assert par[path].ds.xindexes["time"].equals(seq[path].ds.xindexes["time"])
        np.testing.assert_array_equal(par[path]["trace"].values, seq[path]["trace"].values)


def test_paths_opens_only_those_leaves(store):
    tree = open_lazy_datatree_parallel(store, paths=["XX/BBB/00.LHZ", "/XX/AAA/00.BHZ"])
    leaves = sorted(p for p, n in tree.subtree_with_keys if "trace" in n.ds)
    assert leaves == ["XX/AAA/00.BHZ", "XX/BBB/00.LHZ"]


@pytest.mark.parametrize(("trace_dtype", "expected"), [("float64", "float64"), ("float32", "float32"), (None, "int32")])
def test_trace_dtype(store, trace_dtype, expected):
    trace = open_lazy_datatree_parallel(store, trace_dtype=trace_dtype)["XX/AAA/00.LHZ"]["trace"]
    assert trace.dtype == expected
    gap = trace.isel(time=0).values
    assert gap == INT32_FILL if trace_dtype is None else np.isnan(gap)


def test_days_per_chunk(store):
    per_day = 86_400
    auto = open_lazy_datatree(store)["XX/AAA/00.LHZ"]
    assert auto["trace"].chunks == ((3 * per_day,),)  # 1 Hz: up to ~194 days per dask chunk
    daily = open_lazy_datatree(store, days_per_chunk=1)["XX/AAA/00.LHZ"]
    assert daily["trace"].chunks == ((per_day,) * 3,)
    two = open_lazy_datatree_parallel(store, days_per_chunk=2)["XX/AAA/00.LHZ"]
    assert two["trace"].chunks == ((2 * per_day, per_day),)
    # Slicing keeps the time coordinate's chunks on the data's boundaries.
    part = two.isel(time=slice(per_day // 2, 5 * per_day // 2))
    assert part["time"].chunks == part["trace"].chunks == ((3 * per_day // 2, per_day // 2),)
    np.testing.assert_array_equal(part["time"].values, two["time"].values[per_day // 2 : 5 * per_day // 2])
    with pytest.raises(ValueError, match="days_per_chunk"):
        open_lazy_datatree(store, days_per_chunk=0)


def test_current_layout_has_no_time_array(store):
    import zarr

    group = zarr.open_group(store, mode="r")["XX/AAA/00.BHZ"]
    assert sorted(group.array_keys()) == ["day_times", "trace"]
    times = group["day_times"][:]
    assert times.shape == (3, 26)
    assert times[1, 0] == _t("2024-10-02T00:00:00.070") and np.isnat(times[2]).all()
    assert times[1, 2] == _t("2024-10-02T00:00:00.070")  # hour 0's mark: the day's first record
    assert times[1, 3] == _t("2024-10-02T00:00:00.070")  # hour 1: still that record (no newer one)
    assert times[1, 25] == _t("2024-10-02T23:59:50.070")  # hour 23: the last record


@pytest.mark.parametrize("restart_offset", ["070", "095"])  # +40 ms; +65 ms (past half a sample)
def test_hour_marks_follow_a_restart_within_the_day(tmp_path, restart_offset):
    """10 Hz sampling 30 ms past each step until a restart at 06:00, then at the new offset."""
    before = synth_mseed(np.arange(0, 100, dtype=np.int32), sourceid=BHZ, samprate=10.0,
                         starttime_str="2024-10-01T05:59:50.030Z")
    first = synth_mseed(np.arange(1000, 1010, dtype=np.int32), sourceid=BHZ, samprate=10.0,
                        starttime_str="2024-10-01T00:00:00.030Z")
    after = synth_mseed(np.arange(500, 600, dtype=np.int32), sourceid=BHZ, samprate=10.0,
                        starttime_str=f"2024-10-01T06:00:00.{restart_offset}Z")
    write_leaf(tmp_path, "XX/AAA/00.BHZ", source_id=BHZ, sample_rate=10.0, first_day_ns=DAY0_NS, n_days=1,
               days={0: first + before + after}, time_offset_ns=30_000_000)
    leaf = open_lazy_datatree(str(tmp_path))["XX/AAA/00.BHZ"]
    index = leaf.ds.xindexes["time"]
    assert index.per_chunk == 36_000  # one origin per hour
    time, trace = leaf["time"].values, leaf["trace"]
    assert np.all(np.diff(time.astype("int64")) > 0)
    # Before the restart: the day's grid.
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-01T05:59:50.030", "2024-10-01T05:59:59.930")).values,
                                  np.arange(100))
    # After it, every sample at its real time.
    window = trace.sel(time=slice(f"2024-10-01T06:00:00.{restart_offset}", None)).isel(time=slice(0, 100))
    np.testing.assert_array_equal(window.values, np.arange(500, 600))
    expected = _t(f"2024-10-01T06:00:00.{restart_offset}") + np.arange(100) * np.timedelta64(100, "ms")
    np.testing.assert_array_equal(window["time"].values, expected)


def test_interim_data_start_layout_still_reads(tmp_path):
    """Leaves from the short-lived data_start/data_end layout open with per-day origins."""
    import zarr

    raw = synth_mseed(np.arange(10, dtype=np.int32), sourceid=BHZ, samprate=10.0, starttime_str="2024-10-01T00:00:00.070Z")
    write_leaf(tmp_path, "XX/AAA/00.BHZ", source_id=BHZ, sample_rate=10.0, first_day_ns=DAY0_NS, n_days=1,
               days={0: raw}, time_offset_ns=70_000_000)
    group = zarr.open_group(str(tmp_path), mode="a")["XX/AAA/00.BHZ"]
    starts = group["day_times"][:, 0]
    del group["day_times"]
    group.create_array("data_start", shape=(1,), chunks=(1,), dtype="datetime64[ns]",
                       fill_value=np.datetime64("NaT", "ns"), dimension_names=["day"])[:] = starts
    leaf = open_lazy_datatree(str(tmp_path))["XX/AAA/00.BHZ"]
    assert leaf["time"].values[0] == _t("2024-10-01T00:00:00.070")
    assert "data_start" not in leaf.ds
    np.testing.assert_array_equal(leaf["trace"].values[:10], np.arange(10))


def test_day_span(store):
    leaf = open_lazy_datatree(store)["XX/AAA/00.LHZ"]
    assert leaf.sizes["time"] == 3 * 86_400
    assert leaf["time"].values[86_400] - leaf["time"].values[0] == np.timedelta64(NS_PER_DAY, "ns")


@pytest.mark.parametrize("trace_dtype", ["float64", "float32", None])
@pytest.mark.parametrize("days_per_chunk", ["auto", 1, 2])
def test_zarr_meta_opener_matches_parallel(store, trace_dtype, days_per_chunk):
    """Built from Zarr metadata directly, but the same tree as the xarray-based opener."""
    ref = open_lazy_datatree_parallel(store, trace_dtype=trace_dtype, days_per_chunk=days_per_chunk)
    new = open_lazy_datatree_parallel_zarr_meta(store, trace_dtype=trace_dtype, days_per_chunk=days_per_chunk)
    leaves = sorted(p for p, n in ref.subtree_with_keys if "trace" in n.ds)
    assert leaves == sorted(p for p, n in new.subtree_with_keys if "trace" in n.ds)
    for path in leaves:
        a, b = ref[path].ds, new[path].ds
        assert sorted(a.variables) == sorted(b.variables)
        assert b.xindexes["time"].equals(a.xindexes["time"])
        assert a.attrs == b.attrs
        assert a["trace"].dtype == b["trace"].dtype
        assert a["trace"].attrs == b["trace"].attrs
        assert a["trace"].chunks == b["trace"].chunks == b["time"].chunks
        assert a["trace"].encoding.get("_FillValue") == b["trace"].encoding.get("_FillValue")
        np.testing.assert_array_equal(a["trace"].values, b["trace"].values)  # NaN == NaN here
        np.testing.assert_array_equal(a["time"].values, b["time"].values)


def test_zarr_meta_opener_paths_and_selection(store):
    tree = open_lazy_datatree_parallel_zarr_meta(store, paths=["/XX/AAA/00.BHZ"])
    trace = tree["XX/AAA/00.BHZ"]["trace"]
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-02T00:00:00.070", "2024-10-02T00:00:09.970")).values,
                                  np.arange(1000, 1100))
    with pytest.raises(TypeError):
        open_lazy_datatree_parallel_zarr_meta(store, group="XX", paths=["XX/AAA/00.BHZ"])
    with pytest.raises(ValueError):
        open_lazy_datatree_parallel_zarr_meta(store, paths=[])
