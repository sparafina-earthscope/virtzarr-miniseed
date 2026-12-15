"""Tests for StationXML: parsing, the client, and the inventory metadata refresh.

Uses a saved ``level=channel`` response for IU.ANMO (155 channels, 729 epochs).
"""

from __future__ import annotations

import math
import threading
import time
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest
import zarr

from earthscope_virtual.inventory import open_inventory, read_inventory
from earthscope_virtual.reader import open_lazy_datatree
from earthscope_virtual_build.parser import StationDocument, StationXMLClient
from earthscope_virtual_build.processing import (
    ingest,
    local_repository,
    refresh_metadata,
    resolve_manifest,
)

from evb_testing import DATA_DIR, STATION_URL_RE, Trace

ANMO_XML = (DATA_DIR / "anmo_stationxml_channel.xml").read_bytes()
DAY = date(2025, 10, 2)


def ns(text: str) -> int:
    return int(np.datetime64(text, "ns").astype("int64"))


@pytest.fixture(scope="module")
def anmo() -> StationDocument:
    return StationDocument.from_xml("IU", "ANMO", ANMO_XML)


# ---------------------------------------------------------------------------
# channel epochs
# ---------------------------------------------------------------------------


def test_channel_metadata_current_epoch(anmo):
    meta = anmo.channel_metadata("00", "BHZ", ns("2025-10-02T12:00"))
    assert meta.site == "Albuquerque, New Mexico, USA"
    assert meta.sensor == "Streckeisen STS-6A VBB Seismometer"
    assert (meta.latitude, meta.longitude, meta.elevation) == (34.94591, -106.4572, 1632.7)
    assert meta.units == "m/s" and meta.sample_rate == 40.0


def test_channel_defined_multiple_times_uses_epoch_in_force(anmo):
    """IU.ANMO.10.BH1 has back-to-back epochs that differ in azimuth and sensitivity."""
    before = anmo.channel_metadata("10", "BH1", ns("1999-01-12T23:59:59"))
    after = anmo.channel_metadata("10", "BH1", ns("1999-01-13T00:00:00"))
    assert before.epoch_end == "1999-01-13T00:00:00.0000"
    assert after.epoch_start == "1999-01-13T00:00:00.0000"  # [start, end): the boundary belongs to the new epoch


def test_channel_metadata_unknown_channel(anmo):
    assert anmo.channel_metadata("99", "XYZ", ns("2025-01-01")) is None


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------


def test_client_query_parameters_and_cache(httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    with StationXMLClient() as client:
        doc = client.document("IU", "ANMO")
        assert client.document("IU", "ANMO") is doc
    (request,) = httpx_mock.get_requests()
    assert dict(request.url.params) == {
        "net": "IU", "sta": "ANMO", "level": "channel", "format": "xml", "includecomments": "true", "nodata": "404",
    }


def test_client_no_data_is_none_and_cached(httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, status_code=404)
    with StationXMLClient() as client:
        assert client.document("XX", "NONE") is None
        assert client.document("XX", "NONE") is None
    assert len(httpx_mock.get_requests()) == 1


def test_client_retries_transient_errors(httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, status_code=503)
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    with StationXMLClient(backoff_seconds=0.01) as client:
        assert client.document("IU", "ANMO") is not None


def test_client_raises_on_client_errors(httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, status_code=400)
    with StationXMLClient() as client, pytest.raises(httpx.HTTPStatusError):
        client.document("IU", "ANMO")


@pytest.mark.parametrize("limit", [1, 2])
def test_client_caps_requests_in_flight(monkeypatch, limit, httpx_mock):  # httpx_mock: lifts the network guard
    active = peak = 0
    lock = threading.Lock()

    class Response:
        status_code = 200
        content = ANMO_XML

        def raise_for_status(self):
            pass

    def fake_get(self, url, params=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return Response()

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    client = StationXMLClient(max_active_requests=limit)
    threads = [threading.Thread(target=client.document, args=("IU", f"S{i}")) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == limit


# ---------------------------------------------------------------------------
# metadata lives only in /meta, written by refresh_metadata
# ---------------------------------------------------------------------------


@pytest.fixture
def repo(local_archive, tmp_path):
    # IU.ANMO with channels 00.BHZ (40 Hz, matches StationXML) and 00.LHZ (1 Hz).
    rng = np.random.default_rng(0)
    local_archive.write(
        "IU", "ANMO", DAY,
        [
            Trace("00", "BHZ", "00:00:00", 40.0, rng.integers(-9, 9, 4000, dtype=np.int32)),
            Trace("00", "LHZ", "00:00:00", 1.0, rng.integers(-9, 9, 600, dtype=np.int32)),
        ],
    )
    repo = local_repository(tmp_path / "repo", local_archive.archive)
    ingest(repo, resolve_manifest(local_archive.manifest(DAY, DAY), local_archive.archive))
    return repo


def _inventory(repo):
    """The stored inventory, metadata columns included (the reader fetches those live instead)."""
    data = open_inventory(repo.readonly_session("main").store, station_metadata=False).set_index("path")
    rows = read_inventory(zarr.open_group(repo.readonly_session("main").store, mode="r"))
    stored = pd.DataFrame([{"path": r.path, **r.metadata(), "metadata_as_of": r.metadata_as_of_ns} for r in rows.values()])
    stored["metadata_as_of"] = pd.to_datetime(stored["metadata_as_of"], unit="ns")
    return data.join(stored.set_index("path"))


def test_ingest_writes_no_station_metadata(repo):
    inv = _inventory(repo)
    assert inv["latitude"].isna().all() and (inv["site"] == "").all()
    assert inv["metadata_as_of"].isna().all()
    tree = open_lazy_datatree(repo.readonly_session("main").store)
    assert "site" not in tree["IU/ANMO"].attrs
    assert "sensor" not in tree["IU/ANMO/00.BHZ"]["trace"].attrs
    assert "latitude" not in tree["IU/ANMO/00.BHZ"].attrs  # only a refresh writes coordinates


def test_refresh_fills_inventory_and_commits(repo, httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    result = refresh_metadata(repo)
    assert (result.stations, result.channels, result.changed) == (1, 2, 2)
    assert result.rate_mismatches == [] and result.missing_channels == []

    row = _inventory(repo).loc["IU/ANMO/00.BHZ"]
    assert row["site"] == "Albuquerque, New Mexico, USA"
    assert row["sensor"] == "Streckeisen STS-6A VBB Seismometer" and row["units"] == "m/s"
    assert np.isclose(row["latitude"], 34.94591) and np.isclose(row["elevation"], 1632.7)
    assert not np.isnat(np.datetime64(row["metadata_as_of"]))
    head = next(repo.ancestry(branch="main"))
    assert head.id == result.snapshot_id and head.metadata["metadata_refresh"] is True


def test_ingest_after_refresh_keeps_metadata(repo, local_archive, httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    later = date(2025, 10, 3)
    local_archive.write("IU", "ANMO", later, [Trace("00", "BHZ", "00:00:00", 40.0, np.arange(100, dtype=np.int32))])
    ingest(repo, resolve_manifest(local_archive.manifest(later, later), local_archive.archive))
    row = _inventory(repo).loc["IU/ANMO/00.BHZ"]
    assert row["sensor"] == "Streckeisen STS-6A VBB Seismometer"
    assert row["end"].date() == later
    leaf = open_lazy_datatree(repo.readonly_session("main").store)["IU/ANMO/00.BHZ"]
    assert math.isclose(leaf.attrs["latitude"], 34.94591)  # the append kept the leaf's coordinates


def test_refresh_applies_revisions_as_a_set(repo, httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)

    # A revision that renames the sensor and drops the units for the current epoch.
    revised = ANMO_XML.replace(b"Streckeisen STS-6A VBB Seismometer", b"Streckeisen STS-6A (revised)")
    revised = revised.replace(b"<Name>m/s</Name>", b"<Name></Name>")
    httpx_mock.add_response(url=STATION_URL_RE, content=revised)
    result = refresh_metadata(repo)
    row = _inventory(repo).loc["IU/ANMO/00.BHZ"]
    assert row["sensor"] == "Streckeisen STS-6A (revised)"
    assert row["units"] == ""  # cleared, not left over from the old values
    assert result.changed >= 1


def test_refresh_reports_rate_mismatch_and_missing_channels(local_archive, tmp_path, httpx_mock):
    rng = np.random.default_rng(1)
    local_archive.write(
        "IU", "ANMO", DAY,
        [
            Trace("00", "BHZ", "00:00:00", 20.0, rng.integers(-9, 9, 500, dtype=np.int32)),  # StationXML says 40
            Trace("77", "HHZ", "00:00:00", 100.0, rng.integers(-9, 9, 500, dtype=np.int32)),  # not in StationXML
        ],
    )
    repo = local_repository(tmp_path / "repo", local_archive.archive)
    ingest(repo, resolve_manifest(local_archive.manifest(DAY, DAY), local_archive.archive))
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    result = refresh_metadata(repo)
    assert result.rate_mismatches == [("IU/ANMO/00.BHZ", 20.0, 40.0)]
    assert result.missing_channels == ["IU/ANMO/77.HHZ"]
    assert _inventory(repo).loc["IU/ANMO/77.HHZ", "site"] == ""


def test_refresh_keeps_values_when_station_unavailable(repo, httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    httpx_mock.add_response(url=STATION_URL_RE, status_code=404)
    result = refresh_metadata(repo)
    assert result.unavailable == ["IU.ANMO"] and result.changed == 0
    assert _inventory(repo).loc["IU/ANMO/00.BHZ", "site"] == "Albuquerque, New Mexico, USA"


def test_refresh_station_filter(repo):
    result = refresh_metadata(repo, stations=[("XX", "NONE")])
    assert result.snapshot_id is None and result.channels == 0


def test_bbox_follows_coordinates(repo, httpx_mock):
    import struct

    import xarray as xr

    def bbox():
        meta = xr.open_zarr(repo.readonly_session("main").store, group="meta", consolidated=False)
        return meta["bbox"].values[0]

    assert struct.unpack("<BII", bbox()) == (1, 3, 0)  # empty until refreshed
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    lon, lat = struct.unpack_from("<dd", bbox(), 13)
    assert math.isclose(lat, 34.94591) and math.isclose(lon, -106.4572)


def test_point_box_wkb():
    import struct

    from earthscope_virtual.inventory import _point_box_wkb

    wkb = _point_box_wkb(-122.5, 46.25)
    assert struct.unpack_from("<BIII", wkb) == (1, 3, 1, 5)
    assert struct.unpack_from("<dd", wkb, 13) == (-122.5, 46.25)
    assert struct.unpack("<BII", _point_box_wkb(float("nan"), 1.0)) == (1, 3, 0)


def test_refresh_records_coordinates_on_each_leaf(repo, httpx_mock):
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    tree = open_lazy_datatree(repo.readonly_session("main").store)
    for path in ("IU/ANMO/00.BHZ", "IU/ANMO/00.LHZ"):
        attrs = tree[path].attrs
        assert math.isclose(attrs["latitude"], 34.94591) and math.isclose(attrs["longitude"], -106.4572)
        assert math.isclose(attrs["elevation"], 1632.7)
        assert pd.Timestamp(attrs["station_metadata_as_of"]).tzinfo is not None
    assert math.isclose(tree["IU/ANMO/00.BHZ"].ds.attrs["latitude"], 34.94591)  # and on the opened dataset


def test_refresh_rewrites_a_leaf_only_when_its_coordinates_change(repo, httpx_mock):
    def leaf_attrs():
        return dict(zarr.open_group(repo.readonly_session("main").store, mode="r")["IU/ANMO/00.BHZ"].attrs)

    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    first = leaf_attrs()
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    assert leaf_attrs() == first  # same coordinates: untouched, recorded time and all

    moved = ANMO_XML.replace(b"34.94591", b"34.95")
    httpx_mock.add_response(url=STATION_URL_RE, content=moved)
    refresh_metadata(repo)
    assert leaf_attrs()["latitude"] == 34.95
    assert leaf_attrs()["station_metadata_as_of"] >= first["station_metadata_as_of"]


def test_refresh_leaves_no_coordinates_on_channels_stationxml_lacks(local_archive, tmp_path, httpx_mock):
    local_archive.write("IU", "ANMO", DAY, [Trace("77", "HHZ", "00:00:00", 100.0, np.arange(500, dtype=np.int32))])
    repo = local_repository(tmp_path / "repo", local_archive.archive)
    ingest(repo, resolve_manifest(local_archive.manifest(DAY, DAY), local_archive.archive))
    httpx_mock.add_response(url=STATION_URL_RE, content=ANMO_XML)
    refresh_metadata(repo)
    attrs = zarr.open_group(repo.readonly_session("main").store, mode="r")["IU/ANMO/77.HHZ"].attrs
    assert "latitude" not in attrs and "station_metadata_as_of" in attrs  # checked, and unknown
