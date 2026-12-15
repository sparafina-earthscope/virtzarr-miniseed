"""Tests for earthscope_virtual.codecs."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from pymseed import MS3Record
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer.cpu import buffer_prototype
from zarr.core.dtype import parse_data_type
from zarr.registry import get_codec_class

from earthscope_virtual.codecs import MseedCodec, MseedLayoutError, SyntheticTimeCodec

from ev_testing import interleave_records

INT32_FILL = np.iinfo(np.int32).min


def make_chunk_spec(shape: tuple[int, ...], dtype: str, fill_value):
    """Build a 1D chunk-spec with sensible defaults for the codec tests."""
    return ArraySpec(
        shape=shape,
        dtype=parse_data_type(dtype, zarr_format=3),
        fill_value=fill_value,
        config=ArrayConfig(order="C", write_empty_chunks=False),
        prototype=buffer_prototype,
    )


def decode(codec: MseedCodec, raw: bytes, chunk_spec: ArraySpec) -> np.ndarray:
    """Drive the async _decode_single from sync test code."""
    chunk_buffer = buffer_prototype.buffer.from_bytes(raw)
    nd = asyncio.run(codec._decode_single(chunk_buffer, chunk_spec))
    return np.asarray(nd.as_ndarray_like())


def utc_day_chunk_spec(samprate: float, *, dtype: str = "int32", fill_value=INT32_FILL) -> ArraySpec:
    samples_per_day = int(samprate * 86400)
    return make_chunk_spec((samples_per_day,), dtype, fill_value)


# ---------------------------------------------------------------------------
# round-trip vs pymseed
# ---------------------------------------------------------------------------


def test_codec_roundtrip_against_pymseed(sample_mseed_bytes):
    """Decoding via the codec matches direct pymseed for the overlapping region."""
    spec = utc_day_chunk_spec(samprate=100.0)
    codec = MseedCodec(fill_value=INT32_FILL)
    decoded = decode(codec, sample_mseed_bytes, spec)

    # Walk records directly and concatenate samples for ground truth.
    truth_chunks: list[np.ndarray] = []
    for rec in MS3Record.from_buffer(sample_mseed_bytes, unpack_data=True):
        truth_chunks.append(np.array(rec.np_datasamples, copy=True))
    truth = np.concatenate(truth_chunks).astype(np.int32, copy=False)

    # Sample fixture starts at 2024-10-02T06:30:00Z (epoch s = 1727850600).
    # UTC day for that is 2024-10-02T00:00:00Z (epoch s = 1727827200).
    # Offset = 23400 s × 100 Hz = 2_340_000 samples.
    expected_offset = 2_340_000
    n = truth.size
    assert decoded.shape == spec.shape
    np.testing.assert_array_equal(
        decoded[expected_offset : expected_offset + n], truth
    )

    # Outside the data window, the chunk must remain at fill_value.
    assert (decoded[:expected_offset] == INT32_FILL).all()
    assert (decoded[expected_offset + n :] == INT32_FILL).all()


# ---------------------------------------------------------------------------
# gap handling
# ---------------------------------------------------------------------------


def test_codec_handles_gaps(synth_mseed):
    """A buffer with two records separated by a gap leaves the gap as fill_value."""
    samprate = 100.0
    samples_a = np.arange(500, dtype=np.int32) + 1  # avoid 0 colliding with default fill
    samples_b = np.arange(500, dtype=np.int32) + 9000

    # Place A at t=0 of the chunk; B 60 s later (6000-sample gap after A ends).
    buf_a = synth_mseed(
        samples_a,
        sourceid="FDSN:XX_TEST__H_H_Z",
        starttime_str="2024-10-02T00:00:00Z",
        samprate=samprate,
    )
    buf_b = synth_mseed(
        samples_b,
        sourceid="FDSN:XX_TEST__H_H_Z",
        starttime_str="2024-10-02T00:01:05Z",  # 65 s after start
        samprate=samprate,
    )
    raw = buf_a + buf_b

    spec = utc_day_chunk_spec(samprate)
    codec = MseedCodec(fill_value=INT32_FILL)
    decoded = decode(codec, raw, spec)

    a_off = 0
    b_off = round(65 * samprate)  # 6500
    np.testing.assert_array_equal(decoded[a_off : a_off + 500], samples_a)
    np.testing.assert_array_equal(decoded[b_off : b_off + 500], samples_b)
    # Gap region between A and B must be untouched fill.
    assert (decoded[a_off + 500 : b_off] == INT32_FILL).all()
    # Tail beyond B is also fill.
    assert (decoded[b_off + 500 :] == INT32_FILL).all()


# ---------------------------------------------------------------------------
# partial chunk (data starts mid-day)
# ---------------------------------------------------------------------------


def test_codec_partial_chunk(synth_mseed):
    """Records covering only the latter half of a UTC day pad the front with fill."""
    samprate = 100.0
    n = 1000
    samples = np.arange(n, dtype=np.int32) + 100

    # Start at 12:00:00Z (mid-day). Offset = 12 h × 3600 s × samprate = 4_320_000.
    raw = synth_mseed(
        samples,
        sourceid="FDSN:XX_TEST__H_H_Z",
        starttime_str="2024-10-02T12:00:00Z",
        samprate=samprate,
    )

    spec = utc_day_chunk_spec(samprate)
    codec = MseedCodec(fill_value=INT32_FILL)
    decoded = decode(codec, raw, spec)

    expected_offset = 12 * 3600 * int(samprate)
    assert decoded.shape == spec.shape
    np.testing.assert_array_equal(
        decoded[expected_offset : expected_offset + n], samples
    )
    # Front of chunk must be fill.
    assert (decoded[:expected_offset] == INT32_FILL).all()
    # Tail of chunk past the data must be fill.
    assert (decoded[expected_offset + n :] == INT32_FILL).all()


# ---------------------------------------------------------------------------
# float dtype + NaN fill_value
# ---------------------------------------------------------------------------


def test_codec_float32_with_nan_fill(synth_mseed):
    samprate = 50.0
    samples = (np.arange(200, dtype=np.float32) * 0.5)
    raw = synth_mseed(
        samples,
        sourceid="FDSN:XX_TEST__H_H_Z",
        starttime_str="2024-10-02T00:00:00Z",
        samprate=samprate,
    )
    spec = make_chunk_spec((int(samprate * 86400),), "float32", float("nan"))
    codec = MseedCodec(fill_value=float("nan"))
    decoded = decode(codec, raw, spec)
    np.testing.assert_array_equal(decoded[: samples.size], samples)
    assert np.isnan(decoded[samples.size :]).all()


# ---------------------------------------------------------------------------
# serialization round-trip
# ---------------------------------------------------------------------------


def test_codec_to_from_dict_roundtrip():
    codec = MseedCodec(source_id="FDSN:XX_TEST__H_H_Z", chunk_duration_seconds=86400)
    d = codec.to_dict()
    assert d == {
        "name": "earthscope.mseed",
        "configuration": {
            "source_id": "FDSN:XX_TEST__H_H_Z",
            "chunk_duration_seconds": 86400,
        },
    }
    rebuilt = MseedCodec.from_dict(d)
    assert rebuilt == codec


def test_codec_reads_legacy_config_with_fill_value():
    """Stores written before source_id existed carry fill_value in the config."""
    codec = MseedCodec.from_dict(
        {"name": "earthscope.mseed", "configuration": {"fill_value": INT32_FILL, "chunk_duration_seconds": 86400}}
    )
    assert codec.fill_value == INT32_FILL
    assert codec.source_id is None


def test_codec_defaults_to_array_fill_value(synth_mseed):
    raw = synth_mseed(np.arange(1, 11, dtype=np.int32), starttime_str="2024-10-02T00:00:00Z")
    decoded = decode(MseedCodec(), raw, utc_day_chunk_spec(100.0, fill_value=-7))
    assert (decoded[10:] == -7).all()


def test_codec_source_id_filters_interleaved_channels(synth_mseed):
    """A byte range spanning other channels' records decodes only the configured channel."""
    z = np.arange(1, 1001, dtype=np.int32)
    n = np.arange(5001, 6001, dtype=np.int32)
    buf_z = synth_mseed(z, sourceid="FDSN:XX_TEST__H_H_Z", starttime_str="2024-10-02T00:00:00Z")
    buf_n = synth_mseed(n, sourceid="FDSN:XX_TEST__H_H_N", starttime_str="2024-10-02T00:00:00Z")
    interleaved = interleave_records(buf_z, buf_n)
    spec = utc_day_chunk_spec(100.0)
    decoded = decode(MseedCodec(source_id="FDSN:XX_TEST__H_H_Z", fill_value=INT32_FILL), interleaved, spec)
    np.testing.assert_array_equal(decoded[: z.size], z)
    assert (decoded[z.size :] == INT32_FILL).all()


def test_codec_anchors_on_majority_day_despite_leading_spillover(synth_mseed):
    """A record from the previous day at the front must not shift the whole chunk."""
    spill = synth_mseed(np.arange(1, 101, dtype=np.int32), starttime_str="2024-10-01T23:59:59Z")
    today = synth_mseed(np.arange(1001, 3001, dtype=np.int32), starttime_str="2024-10-02T00:00:01Z")
    decoded = decode(MseedCodec(fill_value=INT32_FILL), spill + today, utc_day_chunk_spec(100.0))
    # The spill record covers 23:59:59.00-.99 of the previous day: fully clipped.
    np.testing.assert_array_equal(decoded[100:2100], np.arange(1001, 3001))
    assert (decoded[:100] == INT32_FILL).all()


def test_codec_clips_record_straddling_midnight(synth_mseed):
    samples = np.arange(1, 201, dtype=np.int32)  # 23:59:59.00 .. 00:00:00.99
    raw = synth_mseed(samples, starttime_str="2024-10-01T23:59:59Z")
    raw += synth_mseed(np.arange(1, 1001, dtype=np.int32), starttime_str="2024-10-02T00:00:01Z")
    decoded = decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(100.0))
    np.testing.assert_array_equal(decoded[:100], samples[100:])


def test_codec_supports_zarr_sync_protocol():
    from zarr.abc.codec import _codec_supports_sync

    assert _codec_supports_sync(MseedCodec())
    assert _codec_supports_sync(SyntheticTimeCodec(dt_ns=1))


def test_codec_to_from_dict_handles_nan():
    codec = MseedCodec(fill_value=float("nan"))
    d = codec.to_dict()
    assert d["configuration"]["fill_value"] == "NaN"
    rebuilt = MseedCodec.from_dict(d)
    assert np.isnan(rebuilt.fill_value)
    assert rebuilt.chunk_duration_seconds == codec.chunk_duration_seconds


# ---------------------------------------------------------------------------
# entry point registration
# ---------------------------------------------------------------------------


def test_codec_entry_point():
    cls = get_codec_class("earthscope.mseed")
    assert cls is MseedCodec


# ---------------------------------------------------------------------------
# encode is unsupported
# ---------------------------------------------------------------------------


def test_encode_raises_not_implemented():
    codec = MseedCodec(fill_value=0)
    spec = utc_day_chunk_spec(100.0)
    nd = buffer_prototype.nd_buffer.from_ndarray_like(
        np.zeros(spec.shape, dtype=np.int32)
    )
    with pytest.raises(NotImplementedError):
        asyncio.run(codec._encode_single(nd, spec))


# ---------------------------------------------------------------------------
# defensive: records outside the chunk window are ignored / clipped
# ---------------------------------------------------------------------------


def test_codec_drops_records_after_chunk_end(synth_mseed):
    """Records that start after the chunk window ends are skipped."""
    samprate = 100.0
    samples_in = np.arange(100, dtype=np.int32) + 1
    # 'In' record at the very start of UTC day, 'after' record one full day later.
    buf_in = synth_mseed(
        samples_in,
        starttime_str="2024-10-02T00:00:00Z",
        samprate=samprate,
    )
    samples_out = np.arange(100, dtype=np.int32) + 9000
    buf_out = synth_mseed(
        samples_out,
        starttime_str="2024-10-03T00:00:00Z",
        samprate=samprate,
    )
    raw = buf_in + buf_out

    spec = utc_day_chunk_spec(samprate)
    codec = MseedCodec(fill_value=INT32_FILL)
    decoded = decode(codec, raw, spec)
    # First record landed; second record was past the chunk and dropped.
    np.testing.assert_array_equal(decoded[:100], samples_in)
    assert (decoded[100:] == INT32_FILL).all()


def test_codec_empty_buffer_returns_fill():
    spec = utc_day_chunk_spec(100.0)
    codec = MseedCodec(fill_value=INT32_FILL)
    decoded = decode(codec, b"", spec)
    assert (decoded == INT32_FILL).all()


# ---------------------------------------------------------------------------
# SyntheticTimeCodec
# ---------------------------------------------------------------------------


def _time_chunk_spec(n_samples: int) -> ArraySpec:
    return make_chunk_spec((n_samples,), "int64", 0)


def _decode_time(codec: SyntheticTimeCodec, header: bytes, n_samples: int) -> np.ndarray:
    return decode(codec, header, _time_chunk_spec(n_samples))


def test_synthetic_time_generates_chunk_from_8_byte_header():
    """The 8-byte header is the *only* per-chunk state — the codec generates the rest."""
    sr = 100.0
    dt_ns = int(round(1e9 / sr))  # 10_000_000 ns
    n = 250  # short enough to inspect by eye
    chunk_start_ns = 1_727_827_200 * 10**9  # 2024-10-02T00:00:00Z
    header = np.array([chunk_start_ns], dtype="<i8").tobytes()
    assert len(header) == 8

    codec = SyntheticTimeCodec(dt_ns=dt_ns)
    out = _decode_time(codec, header, n)

    assert out.dtype == np.int64
    assert out.shape == (n,)
    assert out[0] == chunk_start_ns
    # Sample spacing matches dt_ns exactly
    assert (np.diff(out) == dt_ns).all()
    assert out[-1] == chunk_start_ns + (n - 1) * dt_ns


def test_synthetic_time_two_consecutive_days_match_inter_day_offset():
    sr = 200.0
    dt_ns = int(round(1e9 / sr))
    n = int(sr * 86400)
    t0 = 1_727_827_200 * 10**9
    day0_header = np.array([t0], dtype="<i8").tobytes()
    day1_header = np.array([t0 + 86400 * 10**9], dtype="<i8").tobytes()

    codec = SyntheticTimeCodec(dt_ns=dt_ns)
    day0 = _decode_time(codec, day0_header, n)
    day1 = _decode_time(codec, day1_header, n)
    # Last sample of day0 + dt_ns == first sample of day1 (no gap, no overlap).
    assert int(day1[0] - day0[-1]) == dt_ns


def test_synthetic_time_to_from_dict_roundtrip():
    codec = SyntheticTimeCodec(dt_ns=10_000_000)
    d = codec.to_dict()
    assert d == {
        "name": "earthscope.synthetic_time",
        "configuration": {"dt_ns": 10_000_000},
    }
    rebuilt = SyntheticTimeCodec.from_dict(d)
    assert rebuilt == codec


def test_synthetic_time_entry_point():
    cls = get_codec_class("earthscope.synthetic_time")
    assert cls is SyntheticTimeCodec


def test_synthetic_time_rejects_short_header():
    codec = SyntheticTimeCodec(dt_ns=10_000_000)
    with pytest.raises(ValueError, match="8-byte"):
        _decode_time(codec, b"\x00\x00\x00", 100)


def test_synthetic_time_rejects_nonpositive_dt_ns():
    with pytest.raises(ValueError):
        SyntheticTimeCodec(dt_ns=0)
    with pytest.raises(ValueError):
        SyntheticTimeCodec(dt_ns=-5)


def test_synthetic_time_encode_round_trip():
    """Regular arange(N)*dt_ns + chunk_start_ns survives encode → decode."""
    dt_ns = 10_000_000
    chunk_start_ns = 1_727_827_200 * 10**9
    n = 100
    samples = (np.arange(n, dtype="int64") * dt_ns) + chunk_start_ns

    codec = SyntheticTimeCodec(dt_ns=dt_ns)
    nd_in = buffer_prototype.nd_buffer.from_ndarray_like(samples)
    encoded = asyncio.run(codec._encode_single(nd_in, _time_chunk_spec(n)))

    raw = encoded.to_bytes()
    assert len(raw) == 8  # only the 8-byte header survives encode
    decoded = _decode_time(codec, raw, n)
    np.testing.assert_array_equal(decoded, samples)


def test_synthetic_time_encode_rejects_irregular_input():
    """Non-arange data triggers a clear error rather than silent corruption."""
    codec = SyntheticTimeCodec(dt_ns=10_000_000)
    bad = np.array([0, 5_000_000, 10_000_000], dtype="int64")  # half the expected stride
    nd = buffer_prototype.nd_buffer.from_ndarray_like(bad)
    with pytest.raises(ValueError, match="regularly-spaced"):
        asyncio.run(codec._encode_single(nd, _time_chunk_spec(3)))


def test_synthetic_time_encode_handles_datetime64_input():
    """xarray usually CF-encodes datetime64 → int64 before codecs run, but be
    tolerant if a caller hands us raw datetime64 anyway."""
    dt_ns = 10_000_000
    n = 50
    chunk_start = np.datetime64("2024-10-02T00:00:00", "ns")
    samples = chunk_start + np.arange(n, dtype="int64") * np.timedelta64(dt_ns, "ns")

    codec = SyntheticTimeCodec(dt_ns=dt_ns)
    nd = buffer_prototype.nd_buffer.from_ndarray_like(samples)
    encoded = asyncio.run(codec._encode_single(nd, _time_chunk_spec(n)))
    decoded = _decode_time(codec, encoded.to_bytes(), n)
    np.testing.assert_array_equal(decoded, samples.view("int64"))


def test_codec_anchors_segment_starting_before_midnight(synth_mseed):
    """One continuous segment from 23:59 the previous day belongs to the day it mostly covers."""
    samples = np.arange(1, 3601, dtype=np.int32)  # 1 Hz: 23:59:00 .. 00:58:59
    raw = synth_mseed(samples, starttime_str="2024-10-01T23:59:00Z", samprate=1.0)
    decoded = decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(1.0))
    np.testing.assert_array_equal(decoded[: 3600 - 60], samples[60:])
    assert (decoded[3600 - 60 :] == INT32_FILL).all()


# ---------------------------------------------------------------------------
# sampling offset (time_offset_ns)
# ---------------------------------------------------------------------------

# A 40 Hz channel sampling 19.538 ms past each 25 ms step, like IU.ANMO.00.BHZ.
OFFSET_NS = 19_538_000


def _offset_day(synth_mseed):
    first = np.arange(1, 101, dtype=np.int32)
    last = np.arange(1001, 1101, dtype=np.int32)  # ends at 23:59:59.994538, the day's last sample
    raw = synth_mseed(first, starttime_str="2024-10-02T00:00:00.019538Z", samprate=40.0)
    raw += synth_mseed(last, starttime_str="2024-10-02T23:59:57.519538Z", samprate=40.0)
    return raw, first, last


def test_codec_offset_places_samples_exactly(synth_mseed):
    raw, first, last = _offset_day(synth_mseed)
    decoded = decode(MseedCodec(fill_value=INT32_FILL, time_offset_ns=OFFSET_NS), raw, utc_day_chunk_spec(40.0))
    np.testing.assert_array_equal(decoded[:100], first)
    np.testing.assert_array_equal(decoded[-100:], last)  # the day's last sample stays in its chunk


def test_codec_without_offset_rounds_and_drops_the_last_sample(synth_mseed):
    """Arrays written before offsets were recorded keep the old behaviour."""
    raw, first, last = _offset_day(synth_mseed)
    decoded = decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(40.0))
    assert decoded[0] == INT32_FILL
    np.testing.assert_array_equal(decoded[1:101], first)  # 19.5 ms rounds up a whole sample
    np.testing.assert_array_equal(decoded[-99:], last[:-1])  # the last one falls past midnight


def test_codec_offset_config_roundtrip():
    codec = MseedCodec(source_id="FDSN:XX_TEST__B_H_Z", time_offset_ns=OFFSET_NS)
    assert codec.to_dict()["configuration"]["time_offset_ns"] == OFFSET_NS
    assert MseedCodec.from_dict(codec.to_dict()) == codec
    assert "time_offset_ns" not in MseedCodec().to_dict()["configuration"]  # old metadata unchanged
    assert MseedCodec.from_dict({"name": "earthscope.mseed", "configuration": {}}).time_offset_ns == 0


# ---------------------------------------------------------------------------
# layout checks: records whose rate or sample type differs from the array's
# ---------------------------------------------------------------------------


def test_codec_rejects_records_at_a_different_sample_rate(synth_mseed):
    """A channel that switched rates after the array was laid out fails loudly, not misplaced."""
    raw = synth_mseed(np.arange(1, 1001, dtype=np.int32), starttime_str="2024-10-02T00:00:00Z", samprate=100.0)
    with pytest.raises(MseedLayoutError, match=r"sample rate is 100 Hz, but the array holds 40 Hz"):
        decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(40.0))


def test_codec_rejects_a_rate_change_partway_through_the_day(synth_mseed):
    before = synth_mseed(np.arange(1, 1001, dtype=np.int32), starttime_str="2024-10-02T00:00:00Z", samprate=40.0)
    after = synth_mseed(np.arange(1, 1001, dtype=np.int32), starttime_str="2024-10-02T12:00:00Z", samprate=100.0)
    with pytest.raises(MseedLayoutError, match="2024-10-02T12:00:00"):
        decode(MseedCodec(fill_value=INT32_FILL), before + after, utc_day_chunk_spec(40.0))


def test_codec_accepts_rates_within_libmseed_tolerance(synth_mseed):
    samples = np.arange(1, 1001, dtype=np.int32)
    raw = synth_mseed(samples, starttime_str="2024-10-02T00:00:00Z", samprate=100.0 * (1 + 5e-5))
    decoded = decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(100.0))
    np.testing.assert_array_equal(decoded[: samples.size], samples)


def test_codec_rejects_records_of_a_different_sample_type(synth_mseed):
    """Float records in an int32 array would otherwise be cast silently."""
    raw = synth_mseed(np.arange(200, dtype=np.float32) * 0.5, starttime_str="2024-10-02T00:00:00Z")
    with pytest.raises(MseedLayoutError, match="samples decode as float32, but the array holds int32"):
        decode(MseedCodec(fill_value=INT32_FILL), raw, utc_day_chunk_spec(100.0))


def test_codec_layout_check_ignores_other_channels(synth_mseed):
    """Another channel at another rate inside the byte range is filtered out before the check."""
    z = np.arange(1, 1001, dtype=np.int32)
    lhz = synth_mseed(np.arange(1, 101, dtype=np.int32), sourceid="FDSN:XX_TEST__L_H_Z",
                      starttime_str="2024-10-02T00:00:00Z", samprate=1.0)
    hhz = synth_mseed(z, sourceid="FDSN:XX_TEST__H_H_Z", starttime_str="2024-10-02T00:00:00Z")
    codec = MseedCodec(source_id="FDSN:XX_TEST__H_H_Z", fill_value=INT32_FILL)
    decoded = decode(codec, interleave_records(hhz, lhz), utc_day_chunk_spec(100.0))
    np.testing.assert_array_equal(decoded[: z.size], z)
