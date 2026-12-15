"""Hour marks and hour origins (earthscope_virtual.conventions)."""

from __future__ import annotations

from earthscope_virtual.conventions import NS_PER_HOUR, hour_marks_ns, hour_origin_ns, hour_shift_ns

DAY = 1_727_740_800 * 10**9  # 2024-10-01
MS = 1_000_000


def test_hour_marks_prefer_a_record_starting_in_the_hour():
    # Records start at 00:00:00.03, 00:59:55 (spanning 01:00) and 01:30 (after a gap, say).
    starts = [DAY + 30 * MS, DAY + NS_PER_HOUR - 5_000 * MS, DAY + NS_PER_HOUR + 1_800_000 * MS]
    marks = hour_marks_ns(DAY, starts)
    assert marks[0] == starts[0]  # the first record of hour 0 ...
    assert marks[1] == starts[2]  # ... a record starting in hour 1 beats the one spanning its start
    assert marks[2:] == [starts[2]] * 22  # later hours: the latest record before them


def test_hour_marks_without_records_are_none():
    assert hour_marks_ns(DAY, []) == [None] * 24
    marks = hour_marks_ns(DAY, [DAY + 5 * NS_PER_HOUR + 1])
    assert marks[:5] == [None] * 5 and marks[5:] == [DAY + 5 * NS_PER_HOUR + 1] * 19


def test_hour_shift_wraps_to_the_nearest_grid_point():
    dt = 100 * MS
    hour = DAY + NS_PER_HOUR
    assert hour_shift_ns(hour + 30 * MS, hour, 30 * MS, dt) == 0
    assert hour_shift_ns(hour + 70 * MS, hour, 30 * MS, dt) == 40 * MS
    assert hour_shift_ns(hour + 95 * MS, hour, 30 * MS, dt) == -35 * MS  # nearer the next grid point
    assert hour_shift_ns(hour - 5 * 10**9 + 30 * MS + 20_000, hour, 30 * MS, dt) == 0  # jitter (20 us)
    assert hour_origin_ns(hour, None, dt, 30 * MS) == hour + 30 * MS
    assert hour_origin_ns(hour, hour + 95 * MS, dt, 30 * MS) == hour - 5 * MS
