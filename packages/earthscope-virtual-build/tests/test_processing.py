"""Tests for earthscope_virtual_build.processing against a local archive and generated manifests."""

from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import zarr
import pytest

from earthscope_virtual_build.processing import (
    OpenDataArchive,
    build_manifest_store,
    ingest,
    local_repository,
    resolve_manifest,
)
from earthscope_virtual.reader import ChunkedTimeIndex, open_lazy_datatree

from evb_testing import Trace, anmo_catalog, default_traces

D1 = date(2024, 10, 1)
D2 = D1 + timedelta(days=1)
D3 = D1 + timedelta(days=2)


def _populate(local_archive, days, stations=("AAA", "BBB")):
    truth = {}
    for day in days:
        for sta in stations:
            traces = default_traces(sta, day)
            local_archive.write("UW", sta, day, traces)
            truth[(sta, day)] = {f"{t.location}.{t.channel}": t for t in traces}
    return truth


def _resolve(local_archive, start, end):
    return resolve_manifest(local_archive.manifest(start, end), local_archive.archive)


def _day_slice(t: Trace, first_day: date, day: date) -> slice:
    spd = int(t.sample_rate * 86400)
    h, m, s = map(int, t.start.split(":"))
    start = (day - first_day).days * spd + int((h * 3600 + m * 60 + s) * t.sample_rate)
    return slice(start, start + t.samples.size)


# ---------------------------------------------------------------------------
# archive / resolve
# ---------------------------------------------------------------------------


def test_archive_key_layout():
    archive = OpenDataArchive()
    assert archive.root_url == "s3://earthscope-geophysical-data/"
    assert archive.key("TA", "A04A", date(2004, 12, 30)) == "miniseed/TA/2004/365/A04A.TA.2004.365"
    assert archive.contains("s3://earthscope-geophysical-data/miniseed/IU/2025/275/ANMO.IU.2025.275")
    assert not archive.contains("s3://repository-prod-us-east-2-035e3gc5kiwt/miniseed/x")


def test_archive_rejects_unknown_scheme():
    with pytest.raises(ValueError, match="unsupported archive URL"):
        OpenDataArchive(root_url="gs://bucket/")


def test_resolve_skips_entries_outside_the_archive(local_archive):
    # The ANMO catalog entries point at the public bucket, not this local archive.
    local_archive.root.mkdir(parents=True)
    resolved = resolve_manifest(anmo_catalog(), local_archive.archive)
    assert resolved.segments == []
    assert len(resolved.skipped) == 39
    assert "outside the archive" in resolved.skipped[0].reason


def test_resolve_records_object_versions(local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    resolved = _resolve(local_archive, D1, D1)
    url = local_archive.archive.url("UW", "AAA", D1)
    versions = resolved.object_versions()
    assert list(versions) == [url]
    assert versions[url]["version_id"].startswith("version-")
    assert "2 channel-days in 1 objects" in resolved.summary()


# ---------------------------------------------------------------------------
# in-memory manifest store
# ---------------------------------------------------------------------------


def test_build_manifest_store_round_trips_samples(local_archive):
    truth = _populate(local_archive, [D1, D3])  # D2 deliberately absent
    tree = open_lazy_datatree(build_manifest_store(_resolve(local_archive, D1, D3)))

    for sta in ("AAA", "BBB"):
        for key in (".BHZ", "00.LHZ"):
            trace = tree[f"UW/{sta}/{key}"]["trace"]
            t = truth[(sta, D1)][key]
            spd = int(t.sample_rate * 86400)
            assert trace.shape == (3 * spd,)
            values = trace.values
            for day in (D1, D3):
                t = truth[(sta, day)][key]
                np.testing.assert_array_equal(values[_day_slice(t, D1, day)], t.samples)
            assert np.isnan(values[spd : 2 * spd]).all()


def test_build_manifest_store_time_axis_is_lazy_and_aligned(local_archive):
    _populate(local_archive, [D1, D2], stations=("AAA",))
    leaf = open_lazy_datatree(build_manifest_store(_resolve(local_archive, D1, D2)))["UW/AAA/.BHZ"]
    assert isinstance(leaf.ds.xindexes["time"], ChunkedTimeIndex)
    window = leaf["trace"].sel(time=slice("2024-10-02T06:00:00", "2024-10-02T06:00:00.1"))
    assert window.sizes["time"] == 3  # 20 Hz, both ends inclusive
    assert window["time"].values[0] == np.datetime64("2024-10-02T06:00:00", "ns")


# ---------------------------------------------------------------------------
# icechunk ingest
# ---------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, local_archive):
    return local_repository(tmp_path / "repo.icechunk", local_archive.archive)


def _open(repo):
    return open_lazy_datatree(repo.readonly_session("main").store)


def test_ingest_creates_channels(repo, local_archive):
    truth = _populate(local_archive, [D1, D2])
    result = ingest(repo, _resolve(local_archive, D1, D2))

    assert result.snapshot_id is not None
    assert sorted(result.created) == ["UW/AAA/.BHZ", "UW/AAA/00.LHZ", "UW/BBB/.BHZ", "UW/BBB/00.LHZ"]
    tree = _open(repo)
    assert tree.attrs["source"] == local_archive.archive.root_url
    values = tree["UW/BBB/00.LHZ"]["trace"].values
    t = truth[("BBB", D2)]["00.LHZ"]
    np.testing.assert_array_equal(values[_day_slice(t, D1, D2)], t.samples)


def test_ingest_commit_records_object_versions(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    resolved = _resolve(local_archive, D1, D1)
    result = ingest(repo, resolved)
    snapshot = next(repo.ancestry(branch="main"))
    assert snapshot.id == result.snapshot_id
    assert snapshot.metadata["objects"] == resolved.object_versions()


def test_ingest_pins_refs(repo, local_archive):
    """Replacing an object after ingest makes its chunks unreadable until re-ingested.

    Local manifests carry no ETag, so this exercises the last-modified fallback;
    ETag pinning against S3 is in test_live.py.
    """
    _populate(local_archive, [D1], stations=("AAA",))
    first = _resolve(local_archive, D1, D1)
    first.resolved_at -= timedelta(minutes=1)  # as if resolved a while ago
    path = local_archive.root / local_archive.archive.key("UW", "AAA", D1)
    old = path.stat().st_mtime - 3600
    os.utime(path, (old, old))
    ingest(repo, first)
    _open(repo)["UW/AAA/.BHZ"]["trace"].values  # readable

    replacement = default_traces("AAA", D2)  # different samples, same channels
    local_archive.write("UW", "AAA", D1, replacement)
    with pytest.raises(Exception, match="checksum"):
        _open(repo)["UW/AAA/.BHZ"]["trace"].values

    result = ingest(repo, _resolve(local_archive, D1, D1))
    assert sorted(result.updated) == ["UW/AAA/.BHZ", "UW/AAA/00.LHZ"]
    values = _open(repo)["UW/AAA/.BHZ"]["trace"].values
    t = replacement[0]
    np.testing.assert_array_equal(values[_day_slice(t, D1, D1)], t.samples)


def test_ingest_appends_later_days(repo, local_archive):
    truth = _populate(local_archive, [D1, D3], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    # D2 is absent from the archive, so the append must pad it with a missing chunk.
    result = ingest(repo, _resolve(local_archive, D2, D3))

    assert sorted(result.extended) == ["UW/AAA/.BHZ", "UW/AAA/00.LHZ"]
    assert result.created == []
    leaf = _open(repo)["UW/AAA/.BHZ"]
    assert leaf.ds.xindexes["time"].t0_ns == np.datetime64("2024-10-01", "ns").astype("int64")
    assert leaf.sizes["time"] == 3 * 20 * 86400
    values = leaf["trace"].values
    t = truth[("AAA", D3)][".BHZ"]
    np.testing.assert_array_equal(values[_day_slice(t, D1, D3)], t.samples)
    assert np.isnan(values[20 * 86400 : 2 * 20 * 86400]).all()
    times = leaf["time"].isel(time=[0, 20 * 86400 * 2]).values
    assert times[1] - times[0] == np.timedelta64(2, "D")


def test_ingest_updates_late_arriving_days_in_place(repo, local_archive):
    _populate(local_archive, [D1, D3], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D3))
    assert np.isnan(_open(repo)["UW/AAA/.BHZ"]["trace"].values[20 * 86400 : 2 * 20 * 86400]).all()

    late = default_traces("AAA", D2)
    local_archive.write("UW", "AAA", D2, late)
    result = ingest(repo, _resolve(local_archive, D2, D2))

    assert sorted(result.updated) == ["UW/AAA/.BHZ", "UW/AAA/00.LHZ"]
    assert result.extended == []
    values = _open(repo)["UW/AAA/.BHZ"]["trace"].values
    np.testing.assert_array_equal(values[_day_slice(late[0], D1, D2)], late[0].samples)


def test_ingest_rerun_is_idempotent(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    resolved = _resolve(local_archive, D1, D1)
    ingest(repo, resolved)
    before = _open(repo)["UW/AAA/.BHZ"]["trace"].values
    ingest(repo, resolved)
    after = _open(repo)["UW/AAA/.BHZ"]["trace"]
    assert after.sizes["time"] == 20 * 86400
    np.testing.assert_array_equal(after.values, before)


def test_ingest_skips_days_before_origin(repo, local_archive):
    _populate(local_archive, [D1, D2], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D2, D2))
    result = ingest(repo, _resolve(local_archive, D1, D1))
    assert result.extended == [] and result.updated == []
    assert {s.reason for s in result.skipped} == {"before the array origin 2024-10-02"}


def test_ingest_creates_channel_appearing_later(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    _populate(local_archive, [D2], stations=("AAA", "CCC"))
    result = ingest(repo, _resolve(local_archive, D2, D2))
    assert sorted(result.created) == ["UW/CCC/.BHZ", "UW/CCC/00.LHZ"]
    tree = _open(repo)
    assert tree["UW/CCC/.BHZ"].ds.xindexes["time"].t0_ns == np.datetime64("2024-10-02", "ns").astype("int64")
    assert tree["UW/AAA/.BHZ"].sizes["time"] == 2 * 20 * 86400


def test_ingest_skips_rate_change(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    rng = np.random.default_rng(0)
    local_archive.write(
        "UW", "AAA", D2, [Trace("", "BHZ", "00:00:00", 40.0, rng.integers(0, 9, 100, dtype=np.int32))]
    )
    result = ingest(repo, _resolve(local_archive, D2, D2))
    assert [s.source_id for s in result.skipped] == ["FDSN:UW_AAA__B_H_Z"]
    assert "incompatible" in result.skipped[0].reason


def test_ingest_with_no_data_does_not_commit(repo, local_archive):
    local_archive.root.mkdir(parents=True)
    head = repo.lookup_branch("main")
    result = ingest(repo, _resolve(local_archive, D1, D1))
    assert result.snapshot_id is None
    assert repo.lookup_branch("main") == head


# ---------------------------------------------------------------------------
# leaf layout and inventory in icechunk repositories
# ---------------------------------------------------------------------------


def test_leaves_hold_only_trace_and_time(repo, local_archive):
    _populate(local_archive, [D1, D3], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    ingest(repo, _resolve(local_archive, D3, D3))  # append, D2 missing
    leaf = _open(repo)["UW/AAA/.BHZ"]
    assert set(leaf.dims) == {"time"}
    assert set(leaf.variables) == {"trace", "time"}


def test_inventory_written_and_merged(repo, local_archive):
    from earthscope_virtual.inventory import open_inventory

    _populate(local_archive, [D1, D2], stations=("AAA", "BBB"))
    ingest(repo, _resolve(local_archive, D1, D1))
    inv = open_inventory(repo.readonly_session("main").store, station_metadata=False).set_index("path")
    assert sorted(inv.index) == ["UW/AAA/.BHZ", "UW/AAA/00.LHZ", "UW/BBB/.BHZ", "UW/BBB/00.LHZ"]
    assert inv.loc["UW/AAA/.BHZ", "sample_rate"] == 20.0
    # 20 Hz BHZ runs 06:00:00 .. 06:09:59.95 each day (first/last sample, from the manifest).
    assert inv.loc["UW/AAA/.BHZ", "end"] == pd.Timestamp("2024-10-01T06:09:59.95")

    ingest(repo, _resolve(local_archive, D2, D2))  # extends every channel
    inv = open_inventory(repo.readonly_session("main").store, station_metadata=False).set_index("path")
    assert len(inv) == 4
    assert inv.loc["UW/AAA/.BHZ", "start"] == pd.Timestamp("2024-10-01T06:00:00")
    assert inv.loc["UW/AAA/.BHZ", "end"] == pd.Timestamp("2024-10-02T06:09:59.95")
    assert inv.loc["UW/AAA/.BHZ", "timing_irregular_days"] == 0


def _offset_day(local_archive, day, base, start="00:00:00.970"):
    """A full 1 Hz day sampling 0.97 s past each second (more than half a sample)."""
    samples = np.arange(base, base + 86_400, dtype=np.int32)
    local_archive.write("UW", "OFF", day, [Trace("", "LHZ", start, 1.0, samples)])


def test_sampling_offset_end_to_end(repo, local_archive):
    """Timestamps follow the channel's sampling offset; no sample is lost at midnight."""
    _offset_day(local_archive, D1, 0)
    _offset_day(local_archive, D2, 86_400)
    ingest(repo, _resolve(local_archive, D1, D2))
    _offset_day(local_archive, D3, 2 * 86_400)
    appended = ingest(repo, _resolve(local_archive, D3, D3))
    assert appended.extended == ["UW/OFF/.LHZ"] and appended.timing_irregular == []

    leaf = _open(repo)["UW/OFF/.LHZ"]
    trace = leaf["trace"]
    np.testing.assert_array_equal(trace.values, np.arange(3 * 86_400))  # continuous across midnights
    time = leaf["time"].values
    assert time[0] == np.datetime64("2024-10-01T00:00:00.970")
    assert time[86_399] == np.datetime64("2024-10-01T23:59:59.970")
    assert time[-1] == np.datetime64("2024-10-03T23:59:59.970")
    assert leaf["time"].chunks == trace.chunks
    assert trace.sel(time="2024-10-02T00:00:00.970").values == 86_400


def test_offset_change_between_days_is_exact(repo, local_archive):
    """Each day keeps its own origin: nothing is rounded or lost when the offset changes."""
    _offset_day(local_archive, D1, 0)
    ingest(repo, _resolve(local_archive, D1, D1))
    _offset_day(local_archive, D2, 86_400, start="00:00:00.400")
    result = ingest(repo, _resolve(local_archive, D2, D2))
    assert result.timing_irregular == []

    leaf = _open(repo)["UW/OFF/.LHZ"]
    time = leaf["time"].values
    assert time[86_399] == np.datetime64("2024-10-01T23:59:59.970")
    assert time[86_400] == np.datetime64("2024-10-02T00:00:00.400")
    np.testing.assert_array_equal(leaf["trace"].values, np.arange(2 * 86_400))

    # Plain zarr sees each day's first and last sample and hour marks in day_times, and the
    # catalog's per-day values in day_catalog (no time array).
    group = zarr.open_group(repo.readonly_session("main").store, mode="r")["UW/OFF/.LHZ"]
    assert sorted(group.array_keys()) == ["day_catalog", "day_times", "trace"]
    assert group["day_times"].shape == (2, 26)
    np.testing.assert_array_equal(
        group["day_times"][1, :2], np.array(["2024-10-02T00:00:00.400", "2024-10-02T23:59:59.400"], dtype="datetime64[ns]")
    )

    # Republished at yet another offset: updated in place, origin and all.
    _offset_day(local_archive, D2, 86_400, start="00:00:00.250")
    assert ingest(repo, _resolve(local_archive, D2, D2)).updated == ["UW/OFF/.LHZ"]
    leaf = _open(repo)["UW/OFF/.LHZ"]
    assert leaf["time"].values[86_400] == np.datetime64("2024-10-02T00:00:00.250")
    np.testing.assert_array_equal(leaf["trace"].values[86_400:], np.arange(86_400, 2 * 86_400))


def test_append_to_a_leaf_without_day_times(repo, local_archive, monkeypatch):
    """Leaves written before per-day origins keep their layout (time array, one offset) when appended to."""
    from dataclasses import replace

    from earthscope_virtual_build.parser import arrays

    real = arrays.ChannelSpec.from_segment
    monkeypatch.setattr(arrays.ChannelSpec, "from_segment",
                        classmethod(lambda cls, seg: replace(real(seg), per_day_origins=False)))
    _offset_day(local_archive, D1, 0)
    ingest(repo, _resolve(local_archive, D1, D1))  # an older-layout leaf
    monkeypatch.undo()

    _offset_day(local_archive, D2, 86_400)
    assert ingest(repo, _resolve(local_archive, D2, D2)).extended == ["UW/OFF/.LHZ"]
    group = zarr.open_group(repo.readonly_session("main").store, mode="r")["UW/OFF/.LHZ"]
    assert sorted(group.array_keys()) == ["time", "trace"]
    assert group["time"].shape == group["trace"].shape == (2 * 86_400,)
    leaf = _open(repo)["UW/OFF/.LHZ"]
    np.testing.assert_array_equal(leaf["trace"].values, np.arange(2 * 86_400))
    assert leaf["time"].values[86_400] == np.datetime64("2024-10-02T00:00:00.970")


def test_timing_change_within_a_day_is_flagged(repo, local_archive):
    """A restart at a new offset mid-day: flagged in the result and counted in /meta, once."""
    from earthscope_virtual.inventory import open_inventory

    morning = Trace("", "LHZ", "00:00:00.970", 1.0, np.arange(43_200, dtype=np.int32))
    afternoon = Trace("", "LHZ", "12:00:00.400", 1.0, np.arange(43_200, 86_400, dtype=np.int32))
    local_archive.write("UW", "OFF", D1, [morning, afternoon])
    _offset_day(local_archive, D2, 86_400)
    result = ingest(repo, _resolve(local_archive, D1, D2))
    assert result.timing_irregular == [("UW/OFF/.LHZ", D1)]
    ingest(repo, _resolve(local_archive, D1, D1))  # re-ingest: counted once
    inv = open_inventory(repo.readonly_session("main").store, station_metadata=False).set_index("path")
    assert inv.loc["UW/OFF/.LHZ", "timing_irregular_days"] == 1

    trace = _open(repo)["UW/OFF/.LHZ"]["trace"].values
    np.testing.assert_array_equal(trace[:43_199], np.arange(43_199))  # before the restart: exact
    np.testing.assert_array_equal(trace[86_400:], np.arange(86_400, 2 * 86_400))  # next day: exact
    # The hour marks put the afternoon at its real times (the restart's first
    # sample shares the morning's last slot, 0.43 s from its label).
    leaf = _open(repo)["UW/OFF/.LHZ"]
    assert leaf["time"].values[43_200] == np.datetime64("2024-10-01T12:00:01.400")
    assert leaf["trace"].sel(time="2024-10-01T18:00:00.400").values == 43_200 + 6 * 3_600

    from earthscope_virtual import find_timing_changes

    changes = find_timing_changes(repo.readonly_session("main").store, "UW/OFF/.LHZ")
    assert changes[["day", "irregular", "shift_ns"]].values.tolist() == [[D1, True, 430_000_000]]  # .400 vs .970
    assert str(changes["hour"].iloc[0]) == "2024-10-01 12:00:00"


def _gappy_day(local_archive, day, base=0):
    """UW.TRN.LHZ: two hours of 1 Hz data with a ten-minute gap (one tear)."""
    runs = [Trace("", "LHZ", "00:00:00", 1.0, np.arange(base, base + 3_600, dtype=np.int32)),
            Trace("", "LHZ", "01:10:00", 1.0, np.arange(base, base + 3_000, dtype=np.int32))]
    local_archive.write("UW", "TRN", day, runs)


def _catalog_counts(repo, path="UW/TRN/.LHZ"):
    from earthscope_virtual.inventory import open_inventory

    inv = open_inventory(repo.readonly_session("main").store, station_metadata=False).set_index("path")
    return inv.loc[path, ["discontinuity_days", "discontinuities", "unordered_days"]].tolist()


def test_catalog_tears_are_counted_once_per_day(repo, local_archive):
    _gappy_day(local_archive, D1)
    _gappy_day(local_archive, D2)
    ingest(repo, _resolve(local_archive, D1, D2))
    assert _catalog_counts(repo) == [2, 2, 0]
    ingest(repo, _resolve(local_archive, D2, D2))  # re-ingest: replaced, not added
    assert _catalog_counts(repo) == [2, 2, 0]
    local_archive.write("UW", "TRN", D2, [Trace("", "LHZ", "00:00:00", 1.0, np.arange(7_200, dtype=np.int32))])
    ingest(repo, _resolve(local_archive, D2, D2))  # republished without the gap
    assert _catalog_counts(repo) == [1, 1, 0]


def test_leaf_without_day_catalog_gets_one_on_append(repo, local_archive):
    """Leaves built before day_catalog keep working; their earlier days count as unknown."""
    _gappy_day(local_archive, D1)
    ingest(repo, _resolve(local_archive, D1, D1))
    session = repo.writable_session("main")
    del zarr.open_group(session.store, mode="a")["UW/TRN/.LHZ/day_catalog"]  # as an older build left it
    session.commit("drop day_catalog")
    assert "day_catalog" not in zarr.open_group(repo.readonly_session("main").store, mode="r")["UW/TRN/.LHZ"]
    np.testing.assert_array_equal(_open(repo)["UW/TRN/.LHZ"]["trace"].values[:3_600], np.arange(3_600))

    _gappy_day(local_archive, D2)
    ingest(repo, _resolve(local_archive, D2, D2))
    table = zarr.open_group(repo.readonly_session("main").store, mode="r")["UW/TRN/.LHZ/day_catalog"][:]
    assert table.tolist() == [[-1, -1], [1, 1]]
    assert _catalog_counts(repo) == [1, 1, 0]  # only the day it knows about


def test_openers_never_serialize_the_icechunk_store(repo, local_archive, monkeypatch):
    """Tokenizing the store pickles the whole session per group: slow, and it deadlocked concurrent opens."""
    import icechunk as ic

    from earthscope_virtual.reader import open_lazy_datatree_parallel, open_lazy_datatree_parallel_zarr_meta

    _populate(local_archive, [D1], stations=("AAA", "BBB"))
    first = ingest(repo, _resolve(local_archive, D1, D1)).snapshot_id
    local_archive.write("UW", "AAA", D2, default_traces("AAA", D2))
    ingest(repo, _resolve(local_archive, D2, D2))

    def refuse(self):
        raise AssertionError("IcechunkStore was serialized")

    monkeypatch.setattr(ic.IcechunkStore, "__getstate__", refuse)
    store = repo.readonly_session("main").store
    for tree in (open_lazy_datatree(store), open_lazy_datatree_parallel(store), open_lazy_datatree_parallel_zarr_meta(store)):
        trace = tree["UW/AAA/.BHZ"]["trace"]
        assert trace.chunks is not None and trace.isel(time=slice(432_000, 432_003)).notnull().all()  # 06:00 at 20 Hz

    # Dask names are content-addressed by snapshot, so two versions never collide in one graph.
    old = open_lazy_datatree(repo.readonly_session(snapshot_id=first).store)["UW/AAA/.BHZ"]["trace"]
    new = open_lazy_datatree(store)["UW/AAA/.BHZ"]["trace"]
    assert old.data.name != new.data.name
    assert new.data.name == open_lazy_datatree_parallel(store)["UW/AAA/.BHZ"]["trace"].data.name


def test_export_inventory_to_plain_zarr(repo, local_archive, tmp_path):
    from earthscope_virtual.inventory import export_inventory, open_inventory

    _populate(local_archive, [D1], stations=("AAA", "BBB"))
    ingest(repo, _resolve(local_archive, D1, D1))
    target = tmp_path / "meta.zarr"
    export_inventory(repo.readonly_session("main").store, target, station_metadata=False)
    exported = open_inventory(str(target), station_metadata=False)
    original = open_inventory(repo.readonly_session("main").store, station_metadata=False)
    pd.testing.assert_frame_equal(exported, original)


def test_inventory_is_plain_zarr(repo, local_archive):
    """The meta group follows the zarr-datafusion-search layout: 1-D columns on `record`."""
    import xarray as xr

    _populate(local_archive, [D1], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    meta = xr.open_zarr(repo.readonly_session("main").store, group="meta", consolidated=False)
    assert set(meta.dims) == {"record"}
    assert {"path", "source_id", "start", "end", "sample_rate", "bbox", "latitude"} <= set(meta.variables)
    assert meta["start"].dtype == "datetime64[ms]" or meta["start"].dtype.kind == "M"


def test_point_box_wkb():
    import struct

    from earthscope_virtual.inventory import _point_box_wkb

    wkb = _point_box_wkb(-122.5, 46.25)
    order, kind, rings, points = struct.unpack_from("<BIII", wkb)
    assert (order, kind, rings, points) == (1, 3, 1, 5)
    assert struct.unpack_from("<dd", wkb, 13) == (-122.5, 46.25)
    assert struct.unpack("<BII", _point_box_wkb(float("nan"), 1.0)) == (1, 3, 0)


def test_inventory_row_merge_moves_metadata_as_a_set():
    from earthscope_virtual.inventory import InventoryRow

    base = dict(path="p", source_id="s", network="N", station="S", location="", channel="HHZ",
                sample_rate=100.0, dtype="int32")
    refreshed = InventoryRow(**base, start_ns=10, end_ns=20, site="Here", latitude=1.0, longitude=2.0,
                             elevation=3.0, sensor="STS-2", units="m/s", metadata_as_of_ns=5)
    ingested = InventoryRow(**base, start_ns=15, end_ns=30)  # ingest rows carry no metadata
    merged = refreshed.merge(ingested)
    assert (merged.start_ns, merged.end_ns) == (10, 30)
    assert merged.metadata() == refreshed.metadata() and merged.metadata_as_of_ns == 5

    newer = InventoryRow(**base, start_ns=10, end_ns=30, site="There", metadata_as_of_ns=9)  # no sensor/units
    merged = refreshed.merge(newer)
    assert merged.site == "There" and merged.sensor == "" and merged.units == ""  # never mixed


@pytest.mark.parametrize("trace_dtype", ["float64", "float32", None])
def test_float_channels_ingest_and_open(repo, local_archive, trace_dtype):
    """miniSEED with float64 samples: no `_FillValue` attribute (xarray can't decode a float one); gaps are NaN."""
    from earthscope_virtual.reader import open_lazy_datatree_parallel

    samples = np.linspace(-1.5, 1.5, 3_600)
    local_archive.write("UW", "FLT", D1, [Trace("", "LDO", "01:00:00", 1.0, samples)])
    assert ingest(repo, _resolve(local_archive, D1, D1)).created == ["UW/FLT/.LDO"]
    store = repo.readonly_session("main").store
    trace = open_lazy_datatree_parallel(store, trace_dtype=trace_dtype)["UW/FLT/.LDO"]["trace"]
    assert "_FillValue" not in trace.attrs
    assert trace.attrs["long_name"] == "UW.FLT..LDO samples" and "units" not in trace.attrs  # not necessarily counts
    values = trace.values
    assert np.isnan(values[:3_600]).all()  # the gap before 01:00
    np.testing.assert_allclose(values[3_600:7_200], samples, rtol=1e-6)


def test_trace_attributes_describe_the_samples(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    attrs = _open(repo)["UW/AAA/00.LHZ"]["trace"].attrs
    assert attrs["long_name"] == "UW.AAA.00.LHZ samples"
    assert attrs["units"] == "counts"


def test_root_attributes_follow_acdd(repo, local_archive):
    _populate(local_archive, [D1], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    attrs = zarr.open_group(repo.readonly_session("main").store, mode="r").attrs
    assert attrs["Conventions"] == "ACDD-1.3"
    assert attrs["title"] and local_archive.archive.root_url in attrs["summary"]
    assert attrs["source"] == local_archive.archive.root_url and attrs["inventory"] == "meta"


def test_root_attributes_missing_from_an_older_repository_are_added(repo, local_archive):
    _populate(local_archive, [D1, D2], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="a")
    root.attrs.put({"source": "kept as it was", "layout": "/<network>/<station>/<location>.<channel>"})
    session.commit("as an older build left it")

    ingest(repo, _resolve(local_archive, D2, D2))
    attrs = zarr.open_group(repo.readonly_session("main").store, mode="r").attrs
    assert attrs["Conventions"] == "ACDD-1.3" and attrs["inventory"] == "meta"
    assert attrs["source"] == "kept as it was"  # existing values are never overwritten


def test_older_leaves_get_the_trace_description_on_their_next_ingest(repo, local_archive):
    _populate(local_archive, [D1, D2], stations=("AAA",))
    ingest(repo, _resolve(local_archive, D1, D1))
    session = repo.writable_session("main")
    trace = zarr.open_group(session.store, mode="a")["UW/AAA/00.LHZ/trace"]
    attrs = dict(trace.attrs)
    del attrs["long_name"], attrs["units"]
    attrs["sample_rate"] = 1.0
    trace.attrs.put(attrs)  # as an older build left it
    session.commit("older leaf")

    ingest(repo, _resolve(local_archive, D2, D2))
    attrs = _open(repo)["UW/AAA/00.LHZ"]["trace"].attrs
    assert (attrs["long_name"], attrs["units"]) == ("UW.AAA.00.LHZ samples", "counts")
