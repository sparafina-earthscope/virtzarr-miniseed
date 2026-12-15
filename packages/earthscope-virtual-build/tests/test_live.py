"""End-to-end checks against the public open-data bucket. Run with ``pytest -m network``.

Uses the saved IU.ANMO catalog content, so only the S3 bucket is contacted
(anonymously), never the catalog API.
"""

from __future__ import annotations

import numpy as np
import obstore as obs
import pytest
from pymseed import MS3Record

from earthscope_virtual import open_lazy_datatree
from earthscope_virtual_build import OpenDataArchive, ingest, local_repository, resolve_manifest

from evb_testing import anmo_catalog

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def resolved():
    return resolve_manifest(anmo_catalog(), OpenDataArchive())


def test_resolve_peeks_every_channel(resolved):
    assert len(resolved.segments) + len(resolved.skipped) == 39
    lhz = next(s for s in resolved.segments if s.source_id == "FDSN:IU_ANMO_00_L_H_Z")
    assert lhz.properties.sample_rate == 1.0
    # Only skips should be channels that genuinely can't sit on the day grid.
    for skip in resolved.skipped:
        assert "peek failed" not in skip.reason, skip


def test_icechunk_round_trip_matches_direct_decode(resolved, tmp_path):
    archive = resolved.archive
    result = ingest(local_repository(tmp_path / "repo", archive), resolved)
    assert "IU/ANMO/00.BHZ" in result.created

    repo = local_repository(tmp_path / "repo", archive)
    leaf = open_lazy_datatree(repo.readonly_session("main").store)["IU/ANMO/00.BHZ"]
    trace, index = leaf["trace"], leaf.ds.xindexes["time"]

    seg = next(s for s in resolved.segments if s.source_id == "FDSN:IU_ANMO_00_B_H_Z" )
    store, path = archive.registry().resolve(seg.url)
    data = obs.get_range(store, str(path), start=seg.offset, length=seg.length)
    records = [
        (r.starttime, r.np_datasamples.copy())
        for r in MS3Record.from_buffer(memoryview(data), unpack_data=True)
    ]
    start_ns, first = records[1]  # a record wholly inside the day
    # The grid carries the channel's sampling offset, so the record starts exactly on a slot.
    assert (start_ns - index.t0_ns) % index.dt_ns == 0
    i = (start_ns - index.t0_ns) // index.dt_ns
    np.testing.assert_array_equal(trace.isel(time=slice(i, i + first.size)).values, first)


def test_wrong_etag_is_refused(resolved, tmp_path):
    """Refs are pinned to the object's ETag: a mismatched ETag must make reads fail."""
    import dataclasses

    seg = next(s for s in resolved.segments if s.source_id == "FDSN:IU_ANMO_00_L_H_Z")
    bad = dataclasses.replace(seg, entry=dataclasses.replace(seg.entry, etag="0" * 32))
    tampered = dataclasses.replace(resolved, segments=[bad])
    repo = local_repository(tmp_path / "repo", resolved.archive)
    ingest(repo, tampered)
    trace = open_lazy_datatree(repo.readonly_session("main").store)["IU/ANMO/00.LHZ"]["trace"]
    with pytest.raises(Exception, match="checksum"):
        trace.values


# ---------------------------------------------------------------------------
# whole channel-days against the archive
# ---------------------------------------------------------------------------

WHOLE_DAY_CHANNELS = [
    "FDSN:IU_ANMO_00_V_H_Z",  # 0.1 Hz
    "FDSN:IU_ANMO_00_L_H_Z",  # 1 Hz
    "FDSN:IU_ANMO_20_L_N_Z",  # 1 Hz accelerometer
    "FDSN:IU_ANMO_00_B_H_Z",  # 40 Hz, at a sub-sample offset
    "FDSN:IU_ANMO_10_H_H_Z",  # 100 Hz
]


@pytest.fixture(scope="module")
def anmo_tree(resolved, tmp_path_factory):
    repo = local_repository(tmp_path_factory.mktemp("anmo") / "repo", resolved.archive)
    ingest(repo, resolved)
    return open_lazy_datatree(repo.readonly_session("main").store)


@pytest.mark.parametrize("source_id", WHOLE_DAY_CHANNELS)
def test_whole_channel_day_matches_the_archive(resolved, anmo_tree, source_id):
    """Every sample of the day, values and timestamps, against the archive's records decoded one by one."""
    from earthscope_virtual.conventions import offset_tolerance_ns, timing_irregular
    from evb_testing import assert_day_matches_source

    seg = next(s for s in resolved.segments if s.source_id == source_id)
    _, net, sta, loc, band, inst, orient = source_id.replace("FDSN:", "_").split("_")
    leaf = anmo_tree[f"{net}/{sta}/{loc}.{band}{inst}{orient}"]
    store, path = resolved.archive.registry().resolve(seg.url)
    raw = bytes(obs.get_range(store, str(path), start=seg.offset, length=seg.length))

    dt = int(leaf.ds.xindexes["time"].dt_ns)
    irregular = timing_irregular(seg.entry.start_ns, seg.entry.end_ns, dt)
    tolerance = dt // 2 if irregular else offset_tolerance_ns(dt)  # clock jitter on a regular day
    got = assert_day_matches_source(leaf, seg.day, raw, source_id, label_tolerance_ns=tolerance)
    assert got.samples > 0.9 * 86_400 * 1e9 / dt, got  # essentially a whole day of data


def test_find_time_tears_agrees_with_the_catalog(resolved, tmp_path):
    """The catalog reports no discontinuities for any IU.ANMO channel that day; neither do the records."""
    from earthscope_virtual import find_time_tears

    repo = local_repository(tmp_path / "repo", resolved.archive)
    ingest(repo, resolved)
    store = repo.readonly_session("main").store
    for source_id in WHOLE_DAY_CHANNELS:
        seg = next(s for s in resolved.segments if s.source_id == source_id)
        assert seg.entry.discontinuities == 0 and seg.entry.time_ordered
        _, net, sta, loc, band, inst, orient = source_id.replace("FDSN:", "_").split("_")
        assert find_time_tears(store, f"{net}/{sta}/{loc}.{band}{inst}{orient}").empty, source_id


def test_find_timing_changes_agrees_with_the_catalog_times(resolved, anmo_tree, tmp_path):
    """A day is irregular in find_timing_changes exactly when its catalog first/last times say so."""
    from earthscope_virtual import find_timing_changes
    from earthscope_virtual.conventions import timing_irregular

    repo = local_repository(tmp_path / "repo", resolved.archive)
    ingest(repo, resolved)
    store = repo.readonly_session("main").store
    for source_id in WHOLE_DAY_CHANNELS:
        seg = next(s for s in resolved.segments if s.source_id == source_id)
        _, net, sta, loc, band, inst, orient = source_id.replace("FDSN:", "_").split("_")
        path = f"{net}/{sta}/{loc}.{band}{inst}{orient}"
        dt = int(anmo_tree[path].ds.xindexes["time"].dt_ns)
        changes = find_timing_changes(store, path)
        assert bool(changes["irregular"].any()) == timing_irregular(seg.entry.start_ns, seg.entry.end_ns, dt), path
