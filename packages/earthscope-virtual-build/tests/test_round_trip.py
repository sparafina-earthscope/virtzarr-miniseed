"""Whole channel-days, built and read back, against an independent decode of the source objects.

A synthetic station spans a month boundary (so the builder writes two
batches, the second appending to the first) with four channels: 100 Hz on
the second, 40 Hz at a sub-sample offset, 1 Hz over whole days (crossing
midnight), and a float32 channel. The 40 Hz channel has a clean day, a gap,
an overlap, a restart at a new sub-sample timing, a missing day and a clean
day again.

Every day of every channel is compared with
:func:`evb_testing.assert_day_matches_source`: each source sample (decoded
record by record, not through the codec) must be in the slot nearest its own
time, with its value, and every other slot must be a gap.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from build_ic import BuildConfig, IcechunkBuilder
from earthscope_virtual import open_lazy_datatree
from earthscope_virtual_build.processing import local_repository

from evb_testing import NS_PER_DAY, Trace, assert_day_matches_source

DAYS = [date(2024, 3, 30), date(2024, 3, 31), date(2024, 4, 1), date(2024, 4, 2), date(2024, 4, 3), date(2024, 4, 4)]
CLEAN, GAP, OVERLAP, RESTART, MISSING, CLEAN_AGAIN = DAYS

NET, STA = "UW", "RTT"
HHZ, BHZ, LHZ, LDO = "UW/RTT/.HHZ", "UW/RTT/00.BHZ", "UW/RTT/10.LHZ", "UW/RTT/30.LDO"
SOURCE_IDS = {
    HHZ: "FDSN:UW_RTT__H_H_Z",
    BHZ: "FDSN:UW_RTT_00_B_H_Z",
    LHZ: "FDSN:UW_RTT_10_L_H_Z",
    LDO: "FDSN:UW_RTT_30_L_D_O",
}
DT_NS = {HHZ: 10_000_000, BHZ: 25_000_000, LHZ: 1_000_000_000, LDO: 1_000_000_000}

OFFSET = ".019538"  # BHZ samples 19.538 ms past each 25 ms step...
NEW_OFFSET = ".007000"  # ...until the restart on RESTART


def _bhz_runs(day: date, rng: np.random.Generator) -> list[Trace]:
    def run(start: str, minutes: int) -> Trace:
        return Trace("00", "BHZ", start, 40.0, rng.integers(-2**20, 2**20, minutes * 60 * 40, dtype=np.int32))

    if day in (CLEAN, CLEAN_AGAIN):
        return [run(f"05:50:00{OFFSET}", 30)]
    if day == GAP:  # 01:30-01:35 missing
        return [run(f"01:00:00{OFFSET}", 30), run(f"01:35:00{OFFSET}", 25)]
    if day == OVERLAP:  # 03:05-03:10 recorded twice, with different values
        return [run(f"03:00:00{OFFSET}", 10), run(f"03:05:00{OFFSET}", 10)]
    if day == RESTART:  # restarts at 05:40 on a new sub-sample timing, through two hour marks
        return [run(f"05:00:00{OFFSET}", 30), run(f"05:40:00{NEW_OFFSET}", 90)]
    return []  # MISSING


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from evb_testing import LocalArchive

    root = tmp_path_factory.mktemp("round-trip")
    archive = LocalArchive(root / "archive")
    raw: dict[date, bytes] = {}
    for i, day in enumerate(DAYS):
        rng = np.random.default_rng(i)
        traces = [
            Trace("", "HHZ", "02:50:00", 100.0, rng.integers(-2**23, 2**23, 20 * 60 * 100, dtype=np.int32)),
            *_bhz_runs(day, rng),
            Trace("10", "LHZ", "00:00:00", 1.0, rng.integers(-500, 500, 86_400, dtype=np.int32)),
            Trace("30", "LDO", "08:00:00", 1.0, rng.normal(800.0, 5.0, 10 * 3_600).astype(np.float32)),
        ]
        url = archive.write(NET, STA, day, traces)
        raw[day] = (archive.root / archive.key(url)).read_bytes()

    repo = local_repository(root / "repo", archive.archive)
    report = IcechunkBuilder(
        repo,
        lambda batch: archive.manifest(batch.start, batch.end),
        BuildConfig(prefix="miniseed/"),
        archive=archive.archive,
    ).run()
    tree = open_lazy_datatree(repo.readonly_session("main").store)
    return report, tree, raw, repo


def test_build_report(built):
    report, *_ = built
    assert report.failed == {}
    assert report.batches == 2  # March and April, the second appended to the first
    assert report.station_days == len(DAYS)
    assert report.channels_created == 4
    assert report.timing_irregular == 1  # BHZ on RESTART, and nothing else
    assert sum(report.skipped.values()) == 0


def test_arrays_span_every_day(built):
    _, tree, *_ = built
    for path, dt in DT_NS.items():
        assert tree[path].sizes["time"] == len(DAYS) * NS_PER_DAY // dt, path


@pytest.mark.parametrize("path", [HHZ, LHZ, LDO])
@pytest.mark.parametrize("day", DAYS)
def test_clean_channels_match_their_source_exactly(built, path, day):
    _, tree, raw, _ = built
    got = assert_day_matches_source(tree[path], day, raw[day], SOURCE_IDS[path])
    assert got.samples > 0 and got.overlapped_slots == 0 and got.max_label_error_ns == 0


@pytest.mark.parametrize("day", [CLEAN, CLEAN_AGAIN])
def test_bhz_clean_day_is_exact_at_its_sub_sample_offset(built, day):
    _, tree, raw, _ = built
    got = assert_day_matches_source(tree[BHZ], day, raw[day], SOURCE_IDS[BHZ])
    assert got.samples == 30 * 60 * 40 and got.max_label_error_ns == 0


def test_bhz_gap_reads_as_nan_between_exact_runs(built):
    _, tree, raw, _ = built
    got = assert_day_matches_source(tree[BHZ], GAP, raw[GAP], SOURCE_IDS[BHZ])
    assert got.samples == 55 * 60 * 40 and got.max_label_error_ns == 0
    gap = tree[BHZ]["trace"].sel(time=slice("2024-03-31T01:30:00.1", "2024-03-31T01:34:59.9")).values
    assert gap.size == 5 * 60 * 40 - 8 and np.isnan(gap).all()


def test_bhz_overlap_keeps_one_of_the_overlapping_samples(built):
    _, tree, raw, _ = built
    got = assert_day_matches_source(tree[BHZ], OVERLAP, raw[OVERLAP], SOURCE_IDS[BHZ])
    assert got.overlapped_slots == 5 * 60 * 40  # 03:05-03:10
    assert got.slots == 15 * 60 * 40 and got.max_label_error_ns == 0


def test_bhz_restart_is_rounded_by_at_most_half_a_sample_then_exact(built):
    """After a restart at a new timing, samples are within half a sample until the next hour mark, then exact.

    "Then" starts one sample into the hour: the new timing sits 12.462 ms
    from the day's grid, almost half a 25 ms sample, so the hour mark's own
    sample (06:00:00.007) rounds into the last slot of hour 5, whose label is
    12.462 ms earlier. Every later sample of the hour is exact.
    """
    _, tree, raw, _ = built
    next_hour = int(np.datetime64("2024-04-02T06:00:00", "ns").astype(np.int64))
    got = assert_day_matches_source(tree[BHZ], RESTART, raw[RESTART], SOURCE_IDS[BHZ],
                                    label_tolerance_ns=DT_NS[BHZ] // 2, exact_from_ns=next_hour + DT_NS[BHZ])
    assert got.samples == 120 * 60 * 40 and got.overlapped_slots == 0
    assert 0 < got.max_label_error_ns <= DT_NS[BHZ] // 2  # the 05:40-06:00 samples really are rounded


def test_bhz_missing_day_is_all_gap(built):
    _, tree, raw, _ = built
    got = assert_day_matches_source(tree[BHZ], MISSING, raw[MISSING], SOURCE_IDS[BHZ])
    assert got.samples == 0 and got.slots == 0


def test_the_comparison_detects_wrong_data(built):
    """The check isn't vacuous: another day's records, or the wrong channel, don't match."""
    _, tree, raw, _ = built
    with pytest.raises(AssertionError):
        assert_day_matches_source(tree[BHZ], CLEAN, raw[CLEAN_AGAIN], SOURCE_IDS[BHZ])  # same times, other values
    with pytest.raises(AssertionError):
        assert_day_matches_source(tree[BHZ], GAP, raw[CLEAN], SOURCE_IDS[BHZ])  # data where the source has a gap
    with pytest.raises(AssertionError):
        assert_day_matches_source(tree[BHZ], RESTART, raw[RESTART], SOURCE_IDS[BHZ])  # rounded labels need a tolerance


# ---------------------------------------------------------------------------
# time tears: the catalog's counts in /meta, and find_time_tears exactly
# ---------------------------------------------------------------------------


def test_meta_counts_the_catalogs_tears(built):
    """The 40 Hz channel's gap, overlap and restart (after a gap) are tears; the overlap is out of order."""
    from earthscope_virtual.inventory import open_inventory

    inv = open_inventory(_store(built), station_metadata=False).set_index("path")
    assert inv.loc[BHZ, ["discontinuity_days", "discontinuities", "unordered_days"]].tolist() == [3, 3, 1]
    for clean in (HHZ, LHZ, LDO):
        assert inv.loc[clean, ["discontinuity_days", "discontinuities", "unordered_days"]].tolist() == [0, 0, 0]


def test_day_catalog_holds_each_days_values(built):
    import zarr

    group = zarr.open_group(_store(built), mode="r")[BHZ]
    table = group["day_catalog"][:]
    # discontinuities, time_ordered per day: the missing day is unknown (-1).
    assert table.tolist() == [[0, 1], [1, 1], [1, 0], [1, 1], [-1, -1], [0, 1]]


def test_find_time_tears_reports_each_gap_and_overlap_exactly(built):
    from earthscope_virtual import find_time_tears

    _, tree, raw, _ = built
    tears = find_time_tears(_store(built), BHZ)
    assert tears[["day", "kind"]].values.tolist() == [[GAP, "gap"], [OVERLAP, "overlap"], [RESTART, "gap"]]
    gap, overlap, restart = tears.itertuples(index=False)
    assert (str(gap.start), str(gap.end), gap.samples) == (
        "2024-03-31 01:30:00.019538", "2024-03-31 01:34:59.994538", 5 * 60 * 40)
    assert (str(overlap.start), str(overlap.end), overlap.samples) == (
        "2024-04-01 03:05:00.019538", "2024-04-01 03:09:59.994538", 5 * 60 * 40)
    # The restart resumes 12.462 ms short of a whole number of samples after the gap.
    assert str(restart.start) == "2024-04-02 05:30:00.019538" and restart.samples == 10 * 60 * 40 - 1
    # The exact overlap matches what the stored day shows (two candidate samples per slot).
    got = assert_day_matches_source(tree[BHZ], OVERLAP, raw[OVERLAP], SOURCE_IDS[BHZ])
    assert got.overlapped_slots == overlap.samples
    for clean in (HHZ, LHZ, LDO):
        assert find_time_tears(_store(built), clean).empty, clean


def test_find_time_tears_for_some_days(built):
    from earthscope_virtual import find_time_tears

    tears = find_time_tears(_store(built), BHZ, start="2024-04-01", end=date(2024, 4, 1))
    assert tears["kind"].tolist() == ["overlap"]
    assert find_time_tears(_store(built), BHZ, start=MISSING).empty  # a missing day, then a clean one
    with pytest.raises(ValueError, match="not an earthscope_virtual leaf"):
        find_time_tears(_store(built), "UW/RTT")


def _store(built):
    return built[3].readonly_session("main").store


# ---------------------------------------------------------------------------
# timing changes, from day_times alone
# ---------------------------------------------------------------------------


def test_find_timing_changes_reports_the_restart_hour(built):
    from earthscope_virtual import find_timing_changes

    changes = find_timing_changes(_store(built), BHZ)
    # Only the restart day: from 06:00 the timestamps follow the new timing, 12.462 ms
    # (7.000 - 19.538, wrapped onto the 25 ms grid) from the day's grid.
    assert changes[["day", "irregular", "shift_ns"]].values.tolist() == [[RESTART, True, 12_462_000]]
    assert str(changes["hour"].iloc[0]) == "2024-04-02 06:00:00"
    for clean in (HHZ, LHZ, LDO):
        assert find_timing_changes(_store(built), clean).empty, clean
    assert find_timing_changes(_store(built), BHZ, start=CLEAN, end=OVERLAP).empty


def test_find_timing_changes_matches_the_timestamps(built):
    """The reported shift is the one the opened time coordinate uses for that hour."""
    from earthscope_virtual import find_timing_changes

    _, tree, _, _ = built
    change = find_timing_changes(_store(built), BHZ).iloc[0]
    hour_ns = change["hour"].value
    day_offset_ns = 19_538_000
    label = tree[BHZ]["trace"].sel(time=change["hour"] + np.timedelta64(30, "m")).time.values
    slot_ns = (int(label.astype("datetime64[ns]").astype(np.int64)) - hour_ns - day_offset_ns) % DT_NS[BHZ]
    assert slot_ns == change["shift_ns"] % DT_NS[BHZ]
