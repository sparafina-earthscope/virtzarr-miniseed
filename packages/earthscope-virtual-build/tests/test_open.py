"""Tests for earthscope_virtual.reader openers."""

from __future__ import annotations

import asyncio
from datetime import date

import dask.array as da
import numpy as np
import pytest
from virtualizarr.manifests import ManifestStore

from earthscope_virtual_build.parser import ChannelSpec, build_channel_group, build_hierarchy
from earthscope_virtual_build.parser import resolve_segments
from earthscope_virtual_build.processing import build_manifest_store, resolve_manifest
from earthscope_virtual.reader import ChunkedTimeIndex, open_lazy_datatree, open_lazy_datatree_parallel

from evb_testing import default_traces

DAY = date(2024, 10, 2)


@pytest.fixture
def store(local_archive) -> ManifestStore:
    for sta in ("AAA", "BBB"):
        local_archive.write("UW", sta, DAY, default_traces(sta, DAY))
    local_archive.write("XX", "CCC", DAY, default_traces("CCC", DAY))
    return build_manifest_store(
        resolve_manifest(local_archive.manifest(DAY, DAY), local_archive.archive)
    )


def _leaves(tree) -> list[str]:
    return sorted(p for p, n in tree.subtree_with_keys if "trace" in n.ds.data_vars)


def test_open_lazy_datatree_keeps_time_dask(store):
    leaf = open_lazy_datatree(store)["UW/AAA/.BHZ"]
    assert isinstance(leaf["time"].data, da.Array)
    assert isinstance(leaf["trace"].data, da.Array)
    assert isinstance(leaf.ds.xindexes["time"], ChunkedTimeIndex)


def test_time_chunks_align_with_trace_chunks(store):
    leaf = open_lazy_datatree(store)["UW/AAA/.BHZ"]
    assert leaf["time"].data.chunks == leaf["trace"].data.chunks
    sub = leaf["trace"].isel(time=slice(1000, None))
    assert sub["time"].data.chunks == sub.data.chunks


def test_open_lazy_datatree_isel_keeps_time_dask(store):
    sub = open_lazy_datatree(store)["UW/AAA/.BHZ"]["trace"].isel(time=slice(432_000, 432_010))
    assert isinstance(sub["time"].data, da.Array)
    times = sub["time"].values
    assert times[0] == np.datetime64("2024-10-02T06:00:00", "ns")
    assert times[-1] == np.datetime64("2024-10-02T06:00:00.45", "ns")


def test_open_lazy_datatree_forwards_group(store):
    tree = open_lazy_datatree(store, group="UW/BBB")
    assert sorted(tree.children) == [".BHZ", "00.LHZ"]


def test_open_lazy_datatree_rejects_managed_kwargs(store):
    with pytest.raises(TypeError, match="manages these kwargs"):
        open_lazy_datatree(store, chunks={"time": "10D"})


def test_open_lazy_datatree_errors_when_attrs_missing(local_archive):
    local_archive.write("UW", "AAA", DAY, default_traces("AAA", DAY))
    manifest = local_archive.manifest(DAY, DAY)
    seg = resolve_segments(manifest.entries, local_archive.archive.registry())[0][0]
    spec = ChannelSpec.from_segment(seg)
    leaf = build_channel_group(spec, DAY, 1, {DAY: seg})
    del leaf.metadata.attributes["earthscope_dt_ns"]
    bad = ManifestStore(group=build_hierarchy([(spec, leaf)]), registry=local_archive.archive.registry())
    with pytest.raises(ValueError, match="earthscope_"):
        open_lazy_datatree(bad)


def test_parallel_matches_sequential(store):
    seq = open_lazy_datatree(store)
    par = open_lazy_datatree_parallel(store, concurrency=4)
    assert _leaves(par) == _leaves(seq)
    for path in _leaves(seq):
        assert par[path].ds.xindexes["time"].equals(seq[path].ds.xindexes["time"])
        np.testing.assert_array_equal(par[path]["trace"].values, seq[path]["trace"].values)


@pytest.mark.parametrize(("group", "n_leaves"), [("UW/AAA", 2), ("/UW/AAA/", 2), ("UW", 4)])
def test_parallel_group_subtree(store, group, n_leaves):
    assert len(_leaves(open_lazy_datatree_parallel(store, group=group))) == n_leaves


def test_parallel_paths_opens_only_those_leaves(store):
    tree = open_lazy_datatree_parallel(store, paths=["UW/AAA/.BHZ", "/XX/CCC/.BHZ"])
    assert _leaves(tree) == ["UW/AAA/.BHZ", "XX/CCC/.BHZ"]
    assert isinstance(tree["XX/CCC/.BHZ"].ds.xindexes["time"], ChunkedTimeIndex)


def test_parallel_paths_validated(store):
    with pytest.raises(TypeError, match="not both"):
        open_lazy_datatree_parallel(store, group="UW", paths=["UW/AAA/.BHZ"])
    with pytest.raises(ValueError, match="empty"):
        open_lazy_datatree_parallel(store, paths=[])


def test_parallel_missing_group_raises(store):
    with pytest.raises(ValueError):
        open_lazy_datatree_parallel(store, group="NOPE")


def test_parallel_inside_running_event_loop(store):
    async def main():
        return open_lazy_datatree_parallel(store, group="XX")

    tree = asyncio.run(main())
    assert _leaves(tree) == ["XX/CCC/.BHZ", "XX/CCC/00.LHZ"]


def test_parallel_inside_running_loop_propagates_exceptions(store):
    async def main():
        return open_lazy_datatree_parallel(store, group="NOPE")

    with pytest.raises(ValueError):
        asyncio.run(main())


# ---------------------------------------------------------------------------
# trace_dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("trace_dtype", "expected"), [("float64", "float64"), ("float32", "float32"), (None, "int32")])
@pytest.mark.parametrize("opener", [open_lazy_datatree, open_lazy_datatree_parallel])
def test_trace_dtype(store, opener, trace_dtype, expected):
    trace = opener(store, trace_dtype=trace_dtype)["UW/AAA/.BHZ"]["trace"]
    assert trace.dtype == expected
    first = trace.isel(time=0).values  # before 06:00: a gap
    if trace_dtype is None:
        assert first == trace.attrs["_FillValue"] == np.iinfo(np.int32).min
    else:
        assert np.isnan(first)
        assert "_FillValue" not in trace.attrs
    data = trace.isel(time=slice(432_000, 432_010)).values  # 06:00 at 20 Hz
    np.testing.assert_array_equal(data, default_traces("AAA", DAY)[0].samples[:10])


def test_trace_dtype_validated(store):
    with pytest.raises(ValueError, match="trace_dtype"):
        open_lazy_datatree(store, trace_dtype="int16")
    with pytest.raises(TypeError, match="manages these kwargs"):
        open_lazy_datatree(store, mask_and_scale=False)
