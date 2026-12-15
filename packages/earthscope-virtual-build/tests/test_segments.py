"""Tests for earthscope_virtual_build.parser.segments and the UTC-day grid helpers."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from earthscope_virtual_build._time import TimeGridError, grid_for_rate
from earthscope_virtual_build.parser import (
    SkipChannel,
    first_record_properties,
    group_channels,
    peek_properties,
    resolve_segments,
)

from evb_testing import Trace, default_traces, synth_mseed

D1, D2 = date(2024, 10, 1), date(2024, 10, 2)


@pytest.mark.parametrize(
    ("rate", "dt_ns", "spd"),
    [(200.0, 5_000_000, 17_280_000), (1.0, 10**9, 86_400), (1 / 60, 60 * 10**9, 1440), (1 / 300, 300 * 10**9, 288)],
)
def test_grid_for_common_rates(rate, dt_ns, spd):
    grid = grid_for_rate(rate)
    assert (grid.dt_ns, grid.samples_per_day) == (dt_ns, spd)


@pytest.mark.parametrize("rate", [3.0, 7.0, 0.0, -1.0, float("nan")])
def test_grid_rejects_rates_off_the_day_grid(rate):
    with pytest.raises(TimeGridError):
        grid_for_rate(rate)


def _buf(rate=100.0, dtype=np.int32, sid="FDSN:XX_TEST__H_H_Z"):
    return synth_mseed(np.arange(500).astype(dtype), sourceid=sid, samprate=rate)


def test_first_record_properties():
    props = first_record_properties(_buf(), "FDSN:XX_TEST__H_H_Z")
    assert props.sample_rate == 100.0
    assert props.grid.samples_per_day == 8_640_000
    assert props.dtype == "int32"
    assert first_record_properties(_buf(dtype=np.float64), "FDSN:XX_TEST__H_H_Z").dtype == "float64"


def test_first_record_sampling_offset():
    def offset(start, rate):
        buf = synth_mseed(np.arange(50, dtype=np.int32), starttime_str=f"2024-10-02T{start}Z", samprate=rate)
        return first_record_properties(buf, "FDSN:XX_TEST__H_H_Z").time_offset_ns

    assert offset("06:30:00.019538", 40.0) == 19_538_000
    assert offset("06:30:07.069538", 1.0) == 69_538_000
    assert offset("06:30:00.000000", 100.0) == 0
    assert offset("06:30:00.044538", 40.0) == 19_538_000  # one step later, same offset
    # On-the-second channels with clock jitter (IU.ANMO.50.LRH): either side of the boundary is 0.
    assert offset("06:30:00.999998", 1.0) == 0
    assert offset("06:30:00.000002", 1.0) == 0
    # The jitter tolerance doesn't scale with the period: a 0.1 Hz channel keeps 69.5 ms.
    assert offset("06:30:00.069538", 0.1) == 69_538_000


def test_first_record_must_match_source_id():
    with pytest.raises(SkipChannel, match="not FDSN:XX_TEST__H_H_N"):
        first_record_properties(_buf(), "FDSN:XX_TEST__H_H_N")


def test_first_record_off_grid_rate_is_skipped():
    with pytest.raises(SkipChannel):
        first_record_properties(_buf(rate=3.0), "FDSN:XX_TEST__H_H_Z")


def _resolved(local_archive, start, end):
    manifest = local_archive.manifest(start, end)
    return manifest, local_archive.archive.registry()


def test_peek_reads_only_the_first_record(local_archive):
    local_archive.write("UW", "AAA", D1, default_traces("AAA", D1))
    manifest, registry = _resolved(local_archive, D1, D1)
    entry = manifest.entries[0]
    # A peek smaller than the first record forces the grow-and-retry path.
    props = peek_properties(registry, entry, peek_bytes=64)
    assert props.sample_rate in (20.0, 1.0)


def test_resolve_peeks_each_channel_once_by_default(local_archive, monkeypatch):
    for day in (D1, D2):
        local_archive.write("UW", "AAA", day, default_traces("AAA", day))
    manifest, registry = _resolved(local_archive, D1, D2)

    import earthscope_virtual_build.parser.segments as seg

    calls = []
    real = seg.peek_properties
    monkeypatch.setattr(seg, "peek_properties", lambda r, e, n: calls.append(e) or real(r, e, n))
    segments, skipped = resolve_segments(manifest.entries, registry)
    assert len(segments) == 4 and skipped == []
    assert len(calls) == 2  # one per channel
    assert {c.day for c in calls} == {D1}


def test_verify_every_day_catches_rate_change(local_archive):
    rng = np.random.default_rng(0)
    local_archive.write("UW", "AAA", D1, [Trace("", "BHZ", "00:00:00", 20.0, rng.integers(0, 9, 500, dtype=np.int32))])
    local_archive.write("UW", "AAA", D2, [Trace("", "BHZ", "00:00:00", 40.0, rng.integers(0, 9, 500, dtype=np.int32))])
    manifest, registry = _resolved(local_archive, D1, D2)

    segments, _ = resolve_segments(manifest.entries, registry)
    series, skipped = group_channels(segments)
    assert skipped == []  # once-per-channel peek assumes day 2 matches day 1

    segments, _ = resolve_segments(manifest.entries, registry, verify_every_day=True)
    series, skipped = group_channels(segments)
    assert list(series[0].segments) == [D1]
    assert "sample rate/dtype changed" in skipped[0].reason


def test_unreadable_object_is_skipped_not_raised(local_archive):
    local_archive.write("UW", "AAA", D1, default_traces("AAA", D1))
    manifest, registry = _resolved(local_archive, D1, D1)
    (local_archive.root / local_archive.archive.key("UW", "AAA", D1)).unlink()
    segments, skipped = resolve_segments(manifest.entries, registry)
    assert segments == []
    assert all(s.reason.startswith("peek failed") for s in skipped)
