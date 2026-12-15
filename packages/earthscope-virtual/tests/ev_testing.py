"""Shared fixtures: synthetic miniSEED, and leaf groups written with plain zarr.

These tests never use the build package. A leaf's ``trace`` chunks are raw
miniSEED bytes stored as ordinary zarr chunks, which the ``earthscope.mseed``
codec decodes exactly as it decodes virtual byte ranges.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
import zarr
from pymseed import DataEncoding, MS3Record

from earthscope_virtual.codecs import MseedCodec, SyntheticTimeCodec
from earthscope_virtual.codecs.synthetic_time import encode_header
from earthscope_virtual.conventions import (
    DAY_DIM,
    DAY_TIMES_ARRAY,
    LEAF_DT_ATTR,
    LEAF_T0_ATTR,
    MARK_DIM,
    N_MARKS,
    TIME_ATTRS,
    hour_marks_ns,
)

DATA_DIR = Path(__file__).parent / "data"
NS_PER_DAY = 86_400 * 10**9
INT32_FILL = int(np.iinfo(np.int32).min)
_NAT = np.iinfo(np.int64).min


@pytest.fixture(scope="session")
def sample_mseed_bytes() -> bytes:
    """The bundled multi-record fixture: 3000 int32 samples at 100 Hz."""
    return (DATA_DIR / "sample.mseed").read_bytes()


def synth_mseed(
    samples: np.ndarray,
    *,
    sourceid: str = "FDSN:XX_TEST__H_H_Z",
    starttime_str: str = "2024-10-02T06:30:00Z",
    samprate: float = 100.0,
    encoding: DataEncoding | None = None,
    reclen: int = 512,
) -> bytes:
    """A multi-record miniSEED buffer for ``samples`` (encoding inferred from the dtype)."""
    if np.issubdtype(samples.dtype, np.integer):
        sample_type, default_encoding = "i", DataEncoding.STEIM2
        data = samples.astype(np.int32, copy=False).tolist()
    elif samples.dtype == np.float32:
        sample_type, default_encoding = "f", DataEncoding.FLOAT32
        data = samples.tolist()
    elif samples.dtype == np.float64:
        sample_type, default_encoding = "d", DataEncoding.FLOAT64
        data = samples.tolist()
    else:
        raise TypeError(f"unsupported sample dtype: {samples.dtype!r}")
    msr = MS3Record()
    msr.sourceid = sourceid
    msr.set_starttime_str(starttime_str)
    msr.samprate = samprate
    msr.encoding = encoding if encoding is not None else default_encoding
    msr.reclen = reclen
    return b"".join(msr.generate(data_samples=data, sample_type=sample_type))


@pytest.fixture(name="synth_mseed")
def synth_mseed_fixture() -> Callable[..., bytes]:
    return synth_mseed


def split_records(buf: bytes) -> list[bytes]:
    out, offset = [], 0
    for record in MS3Record.from_buffer(buf):
        out.append(buf[offset : offset + record.reclen])
        offset += record.reclen
    return out


def interleave_records(*buffers: bytes) -> bytes:
    """Interleave the records of several buffers, round-robin."""
    split = [split_records(b) for b in buffers]
    out = []
    for i in range(max(len(s) for s in split)):
        out.extend(s[i] for s in split if i < len(s))
    return b"".join(out)


def write_leaf(
    root: Path,
    path: str,
    *,
    source_id: str,
    sample_rate: float,
    first_day_ns: int,
    n_days: int,
    days: Mapping[int, bytes],
    time_offset_ns: int = 0,
    per_day: bool = True,
) -> None:
    """Write a leaf group under the local store ``root`` with plain zarr.

    ``days`` maps a day index to that day's miniSEED bytes; other days are
    missing chunks (all fill). ``per_day`` writes the current layout
    (``day_times`` from the records, codec ``time_origin="first_sample"``,
    no ``time`` array); ``per_day=False`` the oldest (one fixed offset and a
    ``time`` array of 8-byte origins).
    """
    dt_ns = round(1e9 / sample_rate)
    samples_per_day = NS_PER_DAY // dt_ns
    t0_ns = first_day_ns + time_offset_ns
    store = zarr.storage.LocalStore(root)
    group = zarr.open_group(store, mode="a").require_group(path)
    group.attrs.update({LEAF_T0_ATTR: t0_ns, LEAF_DT_ATTR: dt_ns})
    group.create_array(
        "trace",
        shape=(n_days * samples_per_day,),
        chunks=(samples_per_day,),
        dtype="int32",
        fill_value=INT32_FILL,
        serializer=MseedCodec(
            source_id=source_id,
            time_offset_ns=time_offset_ns,
            time_origin="first_sample" if per_day else "fixed",
        ),
        compressors=None,
        dimension_names=["time"],
        attributes={"_FillValue": INT32_FILL, "sample_rate": sample_rate, "fdsn_source_id": source_id},
    )
    if per_day:
        table = np.full((n_days, N_MARKS), _NAT, dtype="int64")
        for i, raw in days.items():
            starts, last = [], None
            for record in MS3Record.from_buffer(raw):  # pymseed reuses the record object
                starts.append(record.starttime)
                last = record.endtime if last is None else max(last, record.endtime)
            marks = hour_marks_ns(first_day_ns + i * NS_PER_DAY, starts)
            table[i] = [min(starts), last, *(_NAT if m is None else m for m in marks)]
        array = group.create_array(DAY_TIMES_ARRAY, shape=table.shape, chunks=table.shape, dtype="datetime64[ns]",
                                   fill_value=np.datetime64("NaT", "ns"), dimension_names=[DAY_DIM, MARK_DIM])
        array[:] = table.view("datetime64[ns]")
    else:
        group.create_array(
            "time",
            shape=(n_days * samples_per_day,),
            chunks=(samples_per_day,),
            dtype="int64",
            fill_value=0,
            serializer=SyntheticTimeCodec(dt_ns=dt_ns),
            compressors=None,
            dimension_names=["time"],
            attributes=dict(TIME_ATTRS),
        )
        for i in range(n_days):  # 8-byte origins, written straight into the store
            (root / path / "time" / "c").mkdir(parents=True, exist_ok=True)
            (root / path / "time" / "c" / str(i)).write_bytes(encode_header(t0_ns + i * NS_PER_DAY))
    for i, raw in days.items():  # miniSEED bytes as the trace chunks
        (root / path / "trace" / "c").mkdir(parents=True, exist_ok=True)
        (root / path / "trace" / "c" / str(i)).write_bytes(raw)
