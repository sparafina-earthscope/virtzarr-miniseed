"""Tests for earthscope_virtual.reader.RegularTimeIndex."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from xarray.core.indexing import IndexSelResult

from earthscope_virtual.reader import RegularTimeIndex

# Fixture-day-aligned constants
T0_NS = int(np.datetime64("2024-10-02T00:00:00", "ns").astype("int64"))
DT_NS_100HZ = 10_000_000  # 1/100 s
N_DAY_100HZ = 100 * 86400  # 8 640 000 samples


# ---------------------------------------------------------------------------
# RegularTimeIndex unit tests
# ---------------------------------------------------------------------------


def test_index_construction_validates():
    with pytest.raises(ValueError, match="dt_ns must be positive"):
        RegularTimeIndex(t0_ns=0, dt_ns=0, n=10)
    with pytest.raises(ValueError, match="n must be non-negative"):
        RegularTimeIndex(t0_ns=0, dt_ns=1, n=-1)


def test_index_is_immutable():
    import dataclasses

    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    with pytest.raises(dataclasses.FrozenInstanceError):
        idx.t0_ns = 0  # type: ignore[misc]


def test_sel_scalar_label_returns_int_position():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    # Six minutes past midnight at 100 Hz = 36 000 samples
    res = idx.sel({"time": "2024-10-02T00:06:00"})
    assert isinstance(res, IndexSelResult)
    assert res.dim_indexers == {"time": 36_000}


def test_sel_slice_partial_string_expands_to_period():
    """Partial strings at second resolution match the whole second (pandas semantics)."""
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    # Right endpoint "00:00:02" expands to [02.000, 02.999...]; at 100 Hz that's
    # samples 200..299 (inclusive). Combined with start at sample 100 → [100, 300).
    res = idx.sel(
        {"time": slice("2024-10-02T00:00:01", "2024-10-02T00:00:02")}
    )
    assert res.dim_indexers == {"time": slice(100, 300)}


def test_sel_slice_full_precision_is_exact_instant():
    """Sub-second-precision strings represent a single instant — no expansion."""
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    res = idx.sel(
        {"time": slice("2024-10-02T00:00:01.000", "2024-10-02T00:00:02.000")}
    )
    # 1 s span at 100 Hz, both endpoints inclusive → 101 samples
    assert res.dim_indexers == {"time": slice(100, 201)}


def test_sel_slice_minute_resolution_string():
    """Minute-resolution strings expand to the full minute on the right edge."""
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    # "00:00" expands to [00:00:00.000, 00:00:59.999...] — 60 s × 100 Hz = 6000
    # samples spanning indices 0..5999. Slice is [0, 6000).
    res = idx.sel({"time": slice(None, "2024-10-02T00:00")})
    assert res.dim_indexers == {"time": slice(0, 6000)}


def test_sel_open_slice_clamps_to_axis_bounds():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    res = idx.sel({"time": slice(None, None)})
    assert res.dim_indexers == {"time": slice(0, N_DAY_100HZ)}


def test_sel_out_of_range_label_raises_keyerror():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    with pytest.raises(KeyError):
        idx.sel({"time": "2025-01-01T00:00:00"})


def test_sel_method_kw_unsupported():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    with pytest.raises(NotImplementedError):
        idx.sel({"time": "2024-10-02T00:00:00"}, method="nearest")


def test_sel_array_of_labels_returns_array_of_positions():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    labels = np.array(["2024-10-02T00:00:00", "2024-10-02T00:00:01"])
    res = idx.sel({"time": labels})
    np.testing.assert_array_equal(res.dim_indexers["time"], np.array([0, 100]))


def test_isel_slice_returns_derived_index():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    new = idx.isel({"time": slice(100, 300)})
    assert isinstance(new, RegularTimeIndex)
    assert new.n == 200
    assert new.t0_ns == T0_NS + 100 * DT_NS_100HZ
    assert new.dt_ns == DT_NS_100HZ


def test_isel_strided_slice_propagates_step_into_dt():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    new = idx.isel({"time": slice(0, 1000, 2)})
    assert new.dt_ns == 2 * DT_NS_100HZ
    assert new.n == 500


def test_isel_int_returns_none_for_xarray_fallback():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=N_DAY_100HZ)
    assert idx.isel({"time": 5}) is None


def test_to_pandas_index_only_materializes_on_demand():
    idx = RegularTimeIndex(t0_ns=T0_NS, dt_ns=DT_NS_100HZ, n=10)
    pi = idx.to_pandas_index()
    assert isinstance(pi, pd.DatetimeIndex)
    assert pi[0] == pd.Timestamp("2024-10-02T00:00:00")
    assert pi[1] - pi[0] == pd.Timedelta(milliseconds=10)


def test_equals_compares_state():
    a = RegularTimeIndex(t0_ns=0, dt_ns=10, n=100)
    b = RegularTimeIndex(t0_ns=0, dt_ns=10, n=100)
    c = RegularTimeIndex(t0_ns=0, dt_ns=10, n=101)
    assert a.equals(b)
    assert not a.equals(c)
