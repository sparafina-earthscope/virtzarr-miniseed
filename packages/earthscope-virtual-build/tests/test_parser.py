"""Tests for earthscope_virtual_build.parser: CatalogParser and the array builders."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import xarray as xr
from virtualizarr.manifests.manifest import MISSING_CHUNK_PATH

from earthscope_virtual_build.parser import CatalogParser, ChannelSpec, resolve_segments
from earthscope_virtual_build.parser.arrays import build_channel_group, build_time_array, build_trace_array

from evb_testing import Trace, default_traces

DAY = date(2024, 10, 2)


def _parse(local_archive, url, registry=None):
    parser = CatalogParser(client=local_archive.catalog_client())
    return parser, parser(url, registry or local_archive.archive.registry())


def test_parser_round_trips_every_channel(local_archive):
    traces = default_traces("AAA", DAY)
    url = local_archive.write("UW", "AAA", DAY, traces)
    _, store = _parse(local_archive, url)

    tree = xr.open_datatree(store, engine="zarr", consolidated=False)
    for t in traces:
        leaf = tree[f"UW/AAA/{t.location}.{t.channel}"]
        h, m, s = map(int, t.start.split(":"))
        start = int((h * 3600 + m * 60 + s) * t.sample_rate)
        values = leaf["trace"].values
        np.testing.assert_array_equal(values[start : start + t.samples.size], t.samples)
        assert np.isnan(values[:start]).all()
        # No stored time array: plain xarray sees the per-day times instead.
        assert "time" not in leaf.ds.variables
        assert leaf["day_times"].values[0, 0] == np.datetime64("2024-10-02", "ns") + np.timedelta64(h * 3600 + m * 60 + s, "s")
        assert leaf["trace"].attrs["fdsn_source_id"] == t.source_id("UW", "AAA")


def test_parser_handles_interleaved_channels(local_archive):
    rng = np.random.default_rng(1)
    traces = [
        Trace("", "HHZ", "00:00:00", 100.0, rng.integers(-9, 9, 5000, dtype=np.int32)),
        Trace("", "HHN", "00:00:00", 100.0, rng.integers(-9, 9, 5000, dtype=np.int32)),
    ]
    url = local_archive.write("UW", "AAA", DAY, traces, interleave=True)
    _, store = _parse(local_archive, url)
    tree = xr.open_datatree(store, engine="zarr", consolidated=False)
    for t in traces:
        np.testing.assert_array_equal(tree[f"UW/AAA/.{t.channel}"]["trace"].values[:5000], t.samples)


def test_parser_reports_unresolvable_objects(local_archive):
    from obspec_utils.registry import ObjectStoreRegistry

    url = local_archive.write("UW", "AAA", DAY, default_traces("AAA", DAY))
    parser, _ = _parse(local_archive, url, ObjectStoreRegistry({}))
    assert len(parser.skipped) == 2
    assert all("Could not find an ObjectStore" in s.reason for s in parser.skipped)


def _segment(local_archive):
    local_archive.write("UW", "AAA", DAY, default_traces("AAA", DAY))
    manifest = local_archive.manifest(DAY, DAY)
    segments, _ = resolve_segments(manifest.entries, local_archive.archive.registry())
    return next(s for s in segments if s.entry.channel == "BHZ")


def test_trace_array_one_chunk_per_day_with_missing_days(local_archive):
    seg = _segment(local_archive)
    spec = ChannelSpec.from_segment(seg)
    arr = build_trace_array(spec, date(2024, 10, 1), 3, {DAY: seg})
    assert arr.shape == (3 * 20 * 86400,)
    assert arr.metadata.chunk_grid.chunk_shape == (20 * 86400,)
    paths = arr.manifest._paths
    assert paths[0] == MISSING_CHUNK_PATH and paths[2] == MISSING_CHUNK_PATH
    assert paths[1] == seg.url
    assert arr.manifest._offsets[1] == seg.offset and arr.manifest._lengths[1] == seg.length
    codec = arr.metadata.codecs[0].to_dict()
    assert codec["configuration"]["source_id"] == seg.source_id


def test_trace_array_rejects_segment_outside_window(local_archive):
    seg = _segment(local_archive)
    with pytest.raises(ValueError, match="outside"):
        build_trace_array(ChannelSpec.from_segment(seg), date(2024, 10, 3), 1, {DAY: seg})


def test_time_array_inlines_one_header_per_day(local_archive):
    spec = ChannelSpec.from_segment(_segment(local_archive))
    arr = build_time_array(spec, DAY, 2)
    assert len(arr.manifest._inlined) == 2
    first = np.frombuffer(arr.manifest._inlined[(1,)], dtype="<i8")[0]
    assert first == np.datetime64("2024-10-03", "ns").astype("int64")


def test_channel_group_records_time_origin(local_archive):
    seg = _segment(local_archive)
    spec = ChannelSpec.from_segment(seg)
    group = build_channel_group(spec, DAY, 1, {DAY: seg})
    assert group.metadata.attributes["earthscope_t0_ns"] == np.datetime64("2024-10-02", "ns").astype("int64")
    assert group.metadata.attributes["earthscope_dt_ns"] == 50_000_000
    explicit = build_channel_group(spec, DAY, 1, {DAY: seg}, t0_ns=123 * 86400 * 10**9)
    assert explicit.metadata.attributes["earthscope_t0_ns"] == 123 * 86400 * 10**9
