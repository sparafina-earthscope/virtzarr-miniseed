"""The catalog client: matching catalog content to public objects."""

from __future__ import annotations

import threading
import time
from datetime import date

import httpx
from dataclasses import replace
import pytest

from earthscope_virtual_build.parser import CatalogClient, ObjectSource, parse_catalog_items, s3_source_lookup
from earthscope_virtual_build.parser import catalog as catalog_module

from evb_testing import anmo_catalog, default_traces

DAY = date(2024, 10, 2)
URL = "s3://earthscope-geophysical-data/miniseed/UW/2024/276/AAA.UW.2024.276"
SOURCE = ObjectSource(url=URL, etag="abc", version_id="pub-v", source_key="miniseed/UW/2024/276/AAA.UW.2024.276#2",
                      source_version_id="src-v")


def _item(sid="FDSN:UW_AAA__B_H_Z", offset=0, count=512, start="2024-10-02T00:00:00.000000Z",
          end="2024-10-02T23:59:59.950000Z", version="src-v", marks=()):
    return {"source_id": sid, "byte_offset": offset, "byte_count": count, "start": start, "end": end,
            "object_version_id": version, "ts_time_byteoffset": [{"timestamp": m, "offset": 0} for m in marks]}


def test_items_become_entries_for_the_public_object():
    entries, rejected = parse_catalog_items(
        [_item(marks=["2024-10-02T01:00:00.000000Z", "2024-10-02T00:00:00.000000Z"])], SOURCE
    )
    assert rejected == []
    (e,) = entries
    assert (e.url, e.etag, e.version_id, e.day, e.channel) == (URL, "abc", "pub-v", DAY, "BHZ")
    assert e.marks == tuple(sorted(e.marks)) and len(e.marks) == 2


def test_items_for_another_version_are_rejected():
    entries, rejected = parse_catalog_items([_item(version="older")], SOURCE)
    assert entries == [] and rejected[0][1].startswith("catalog version differs")


def test_split_channels_merge_into_one_range():
    items = [_item(offset=0, count=512, end="2024-10-02T06:00:00.000000Z"),
             _item(offset=4096, count=1024, start="2024-10-02T12:00:00.000000Z")]
    (e,), _ = parse_catalog_items(items, SOURCE)
    assert (e.offset, e.length) == (0, 5120)
    assert e.start_ns < e.end_ns


def test_items_carry_the_catalogs_tear_count_and_time_order():
    (e,), _ = parse_catalog_items([{**_item(), "discontinuity_count": 3, "time_ordered_records": False}], SOURCE)
    assert (e.discontinuities, e.time_ordered) == (3, False)
    (e,), _ = parse_catalog_items([_item()], SOURCE)  # not given: unknown
    assert (e.discontinuities, e.time_ordered) == (None, None)


def test_split_channels_add_their_tears():
    items = [{**_item(offset=0, end="2024-10-02T06:00:00.000000Z"), "discontinuity_count": 1, "time_ordered_records": True},
             {**_item(offset=4096, start="2024-10-02T12:00:00.000000Z"), "discontinuity_count": 2,
              "time_ordered_records": False}]
    (e,), _ = parse_catalog_items(items, SOURCE)
    assert (e.discontinuities, e.time_ordered) == (3, False)
    (e,), _ = parse_catalog_items([items[0], _item(offset=4096, start="2024-10-02T12:00:00.000000Z")], SOURCE)
    assert (e.discontinuities, e.time_ordered) == (None, None)  # one part unknown: the whole is


def test_items_outside_the_objects_day_are_left_out():
    item = _item(start="2024-10-01T23:00:00.000000Z", end="2024-10-01T23:59:59.000000Z")
    entries, rejected = parse_catalog_items([item], SOURCE)
    assert entries == [] and rejected[0][1].startswith("data outside the object's day")


def test_saved_anmo_catalog():
    manifest = anmo_catalog()
    assert len(manifest.entries) == 39 and manifest.rejected == ()
    assert {e.day for e in manifest.entries} == {date(2026, 9, 7)}
    bhz = next(e for e in manifest.entries if e.source_id == "FDSN:IU_ANMO_00_B_H_Z")
    assert bhz.url.startswith("s3://earthscope-geophysical-data/") and bhz.etag
    assert len(bhz.marks) == 24
    assert (bhz.discontinuities, bhz.time_ordered) == (0, True)


def test_head_lookup_reads_the_source_metadata():
    def handler(request):
        assert request.method == "HEAD"
        assert str(request.url) == "https://earthscope-geophysical-data.s3.us-east-2.amazonaws.com/miniseed/UW/2024/276/AAA.UW.2024.276"
        return httpx.Response(200, headers={
            "etag": '"abc"', "x-amz-version-id": "pub-v",
            "x-amz-meta-source-object-key": SOURCE.source_key, "x-amz-meta-source-version-id": "src-v"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert s3_source_lookup(client)(URL) == SOURCE

    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as client:
        assert s3_source_lookup(client)(URL) is None


def test_client_pages_through_the_catalog(local_archive, monkeypatch):
    monkeypatch.setattr(catalog_module, "PAGE_SIZE", 1)
    url = local_archive.write("UW", "AAA", DAY, default_traces("AAA", DAY))
    client = local_archive.catalog_client()
    entries, rejected = client.entries(url)
    assert len(entries) == 2 and rejected == []


def test_client_reports_objects_it_cannot_use(local_archive):
    url = local_archive.write("UW", "AAA", DAY, default_traces("AAA", DAY))
    missing = url.replace("AAA.UW", "ZZZ.UW").replace("/AAA", "/ZZZ")
    no_meta = CatalogClient(lookup=lambda u: None, client=local_archive.catalog_client()._client)
    assert no_meta.entries(url) == ([], [(url, "public object has no source object metadata")])

    manifest = local_archive.catalog_client().manifest([url, missing], DAY, DAY)
    assert len(manifest.entries) == 2
    assert manifest.rejected == ((missing, "no object (404)"),)

    empty = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"items": [], "has_next": False})))
    entries, rejected = CatalogClient(lookup=local_archive.source, client=empty).entries(url)
    assert entries == [] and rejected[0][1].startswith("not in the catalog")


def test_client_retries_transient_failures():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"items": [_item()], "has_next": False})

    client = CatalogClient(lookup=lambda u: SOURCE, client=httpx.Client(transport=httpx.MockTransport(handler)),
                           backoff_seconds=0)
    entries, _ = client.entries(URL)
    assert len(entries) == 1 and len(calls) == 2


@pytest.mark.parametrize("limit", [1, 2])
def test_client_caps_catalog_requests_in_flight(limit):
    from concurrent.futures import ThreadPoolExecutor

    active = peak = 0
    lock = threading.Lock()

    def handler(request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return httpx.Response(200, json={"items": [_item()], "has_next": False})

    client = CatalogClient(lookup=lambda u: SOURCE, client=httpx.Client(transport=httpx.MockTransport(handler)),
                           max_active_requests=limit)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(client.entries, [URL] * 8))
    assert peak == limit


def test_client_rejects_bad_limits():
    with pytest.raises(ValueError):
        CatalogClient(max_active_requests=0)


def test_manifest_sends_head_requests_concurrently():
    """HEADs (to S3) overlap each other; catalog requests still respect their own cap."""
    active = peak = 0
    lock = threading.Lock()

    def lookup(url):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return replace(SOURCE, url=url)

    def handler(request):
        return httpx.Response(200, json={"items": [_item()], "has_next": False})

    client = CatalogClient(lookup=lookup, client=httpx.Client(transport=httpx.MockTransport(handler)), head_workers=4)
    urls = [URL.replace("276", f"{d:03d}").replace("2024.276", f"2024.{d:03d}") for d in range(270, 280)]
    manifest = client.manifest(urls, date(2024, 9, 26), date(2024, 10, 5))
    assert peak == 4
    # Every catalog answer is dated 2024-10-02 (day 276): kept for that object, out of day for the other 9.
    assert [e.url for e in manifest.entries] == [URL]
    assert len(manifest.rejected) == 9
