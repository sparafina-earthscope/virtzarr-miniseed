"""Live station metadata from fdsnws-station (earthscope_virtual.stations), against a mocked service."""

from __future__ import annotations

import math
import re

import pandas as pd
import pytest

from earthscope_virtual import stations
from earthscope_virtual.stations import fetch_station_metadata

CHANNEL_URL = re.compile(r"https://service\.earthscope\.org/fdsnws/station/1/query\?.*level=channel.*")
STATION_URL = re.compile(r"https://service\.earthscope\.org/fdsnws/station/1/query\?.*level=station.*")

CHANNEL_HEADER = (
    "#Network | Station | Location | Channel | Latitude | Longitude | Elevation | Depth | Azimuth | Dip "
    "| SensorDescription | Scale | ScaleFreq | ScaleUnits | SampleRate | StartTime | EndTime"
)
CHANNEL_TEXT = "\n".join([
    CHANNEL_HEADER,
    "XX|AAA|00|LHZ|1.0|2.0|100.0|5.0|0.0|-90.0|Old sensor|1.0E9|0.02|m/s|1.0|2020-01-01T00:00:00.0000|2024-06-01T00:00:00.0000",
    "XX|AAA|00|LHZ|1.5|2.5|110.0|6.0|0.0|-90.0|New sensor|2.0E9|0.02|m/s|1.0|2024-06-01T00:00:00.0000|",
    "XX|BBB||BHN|3.0|4.0|10.0|0.0|90.0|0.0|Sensor B|3.0E8|1.0|m/s**2|20.0|2023-01-01T00:00:00.0000|",
]) + "\n"
STATION_TEXT = "\n".join([
    "#Network | Station | Latitude | Longitude | Elevation | SiteName | StartTime | EndTime ",
    "XX|AAA|1.0|2.0|100.0|Old site|2020-01-01T00:00:00.0000|2024-06-01T00:00:00.0000",
    "XX|AAA|1.5|2.5|110.0|New site|2024-06-01T00:00:00.0000|",
    "XX|BBB|3.0|4.0|10.0|Site B|2023-01-01T00:00:00.0000|",
]) + "\n"


def _inventory(*rows):
    """Inventory rows (path, start, end) as open_inventory returns them."""
    out = []
    for path, start, end in rows:
        net, sta, key = path.split("/")
        loc, cha = key.split(".")
        out.append({"path": path, "network": net, "station": sta, "location": loc, "channel": cha,
                    "start": pd.Timestamp(start), "end": pd.Timestamp(end)})
    return pd.DataFrame(out)


def _mock_service(httpx_mock):
    httpx_mock.add_response(url=CHANNEL_URL, text=CHANNEL_TEXT)
    httpx_mock.add_response(url=STATION_URL, text=STATION_TEXT)


def test_epoch_in_force_at_the_last_sample(httpx_mock):
    _mock_service(httpx_mock)
    inv = _inventory(
        ("XX/AAA/00.LHZ", "2024-05-01", "2024-07-01"),  # spans the epoch change: the later epoch wins
        ("XX/BBB/.BHN", "2024-05-01", "2024-05-02"),
    )
    meta = fetch_station_metadata(inv)
    a, b = meta.loc["XX/AAA/00.LHZ"], meta.loc["XX/BBB/.BHN"]
    assert (a.site, a.latitude, a.elevation, a.depth, a.sensor, a.scale) == ("New site", 1.5, 110.0, 6.0, "New sensor", 2.0e9)
    assert a.epoch_start == pd.Timestamp("2024-06-01") and pd.isna(a.epoch_end)
    assert (b.site, b.azimuth, b.dip, b.units) == ("Site B", 90.0, 0.0, "m/s**2")


def test_earlier_data_gets_the_earlier_epoch(httpx_mock):
    _mock_service(httpx_mock)
    a = fetch_station_metadata(_inventory(("XX/AAA/00.LHZ", "2024-01-01", "2024-05-31"))).loc["XX/AAA/00.LHZ"]
    assert (a.site, a.latitude, a.sensor) == ("Old site", 1.0, "Old sensor")
    assert a.epoch_end == pd.Timestamp("2024-06-01")


def test_one_query_per_level_for_the_networks_and_span(httpx_mock):
    _mock_service(httpx_mock)
    fetch_station_metadata(_inventory(
        ("XX/AAA/00.LHZ", "2024-05-01", "2024-07-01"),
        ("XX/BBB/.BHN", "2024-04-01T12:00:00", "2024-05-02"),
    ))
    requests = httpx_mock.get_requests()
    assert sorted(r.url.params["level"] for r in requests) == ["channel", "station"]
    for r in requests:
        assert r.url.params["net"] == "XX" and r.url.params["format"] == "text"
        assert (r.url.params["starttime"], r.url.params["endtime"]) == ("2024-04-01T12:00:00", "2024-07-01T00:00:00")


def test_networks_are_batched(httpx_mock):
    httpx_mock.add_response(url=CHANNEL_URL, status_code=204, is_reusable=True)
    httpx_mock.add_response(url=STATION_URL, status_code=204, is_reusable=True)
    fetch_station_metadata(
        _inventory(("AA/S/00.LHZ", "2024-01-01", "2024-01-02"), ("BB/S/00.LHZ", "2024-01-01", "2024-01-02"),
                   ("CC/S/00.LHZ", "2024-01-01", "2024-01-02")),
        networks_per_request=2,
    )
    channel = [r.url.params["net"] for r in httpx_mock.get_requests() if r.url.params["level"] == "channel"]
    assert channel == ["AA,BB", "CC"]


def test_unknown_channels_are_blank(httpx_mock):
    httpx_mock.add_response(url=CHANNEL_URL, status_code=204)  # nothing matches
    httpx_mock.add_response(url=STATION_URL, status_code=204)
    row = fetch_station_metadata(_inventory(("XX/ZZZ/00.LHZ", "2024-01-01", "2024-01-02"))).loc["XX/ZZZ/00.LHZ"]
    assert row.site == "" and row.sensor == "" and math.isnan(row.latitude) and pd.isna(row.epoch_start)


def test_transient_errors_are_retried(httpx_mock, monkeypatch):
    monkeypatch.setattr(stations.time, "sleep", lambda s: None)
    httpx_mock.add_response(url=CHANNEL_URL, status_code=503)
    _mock_service(httpx_mock)
    meta = fetch_station_metadata(_inventory(("XX/BBB/.BHN", "2024-05-01", "2024-05-02")))
    assert meta.loc["XX/BBB/.BHN", "site"] == "Site B"


def test_client_errors_are_raised(httpx_mock):
    import httpx

    httpx_mock.add_response(url=CHANNEL_URL, status_code=400)
    with pytest.raises(httpx.HTTPStatusError):
        fetch_station_metadata(_inventory(("XX/BBB/.BHN", "2024-05-01", "2024-05-02")))
