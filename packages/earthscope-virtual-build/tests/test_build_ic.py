"""Tests for the build_ic bulk builder, against a local archive and local catalog providers."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from build_ic import BuildConfig, IcechunkBuilder, iter_batches, iter_station_days, plan_batches
from build_ic.listing import network_year_prefixes
from earthscope_virtual_build.processing import local_repository
from earthscope_virtual.reader import open_lazy_datatree

from evb_testing import default_traces

# Spans a month and a year boundary.
DAYS = [date(2023, 12, 30), date(2023, 12, 31), date(2024, 1, 1), date(2024, 1, 2), date(2024, 2, 1)]


@pytest.fixture
def archive(local_archive):
    for day in DAYS:
        for sta in ("AAA", "BBB"):
            local_archive.write("UW", sta, day, default_traces(sta, day))
    local_archive.write("XX", "CCC", DAYS[0], default_traces("CCC", DAYS[0]))
    return local_archive


class LocalManifests:
    """Manifest provider backed by the local archive; records calls."""

    def __init__(self, local_archive, *, fail=(), drop=(), etag=None):
        self.local_archive = local_archive
        self.fail, self.drop, self.etag = set(fail), set(drop), etag
        self.calls = []

    def __call__(self, batch):
        self.calls.append(batch.key)
        if batch.key in self.fail:
            raise RuntimeError("catalog unavailable")
        manifest = self.local_archive.manifest(batch.start, batch.end)
        entries = tuple(replace(e, etag=self.etag) for e in manifest.entries if e.url not in self.drop)
        return replace(manifest, entries=entries)


def _builder(repo, manifests, archive, **config):
    return IcechunkBuilder(repo, manifests, BuildConfig(prefix="miniseed/", **config), archive=archive.archive)


@pytest.fixture
def repo(tmp_path, archive):
    return local_repository(tmp_path / "repo", archive.archive)


# ---------------------------------------------------------------------------
# listing / planning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("miniseed/", ["miniseed/UW/2023/", "miniseed/UW/2024/", "miniseed/XX/2023/"]),
        ("miniseed/UW/", ["miniseed/UW/2023/", "miniseed/UW/2024/"]),
        ("miniseed/UW/2024", ["miniseed/UW/2024/"]),
        ("miniseed/UW/2024/001", ["miniseed/UW/2024/"]),
        ("miniseed/U", ["miniseed/UW/2023/", "miniseed/UW/2024/"]),
    ],
)
def test_network_year_prefixes(archive, prefix, expected):
    assert list(network_year_prefixes(archive.archive, prefix)) == expected


def test_prefix_outside_archive_is_rejected(archive):
    with pytest.raises(ValueError, match="not under"):
        list(network_year_prefixes(archive.archive, "other/UW"))


def test_iter_station_days_narrows_to_prefix(archive):
    (objects,) = iter_station_days(archive.archive, "miniseed/UW/2024/001")
    assert {(o.station, o.day) for o in objects} == {("AAA", date(2024, 1, 1)), ("BBB", date(2024, 1, 1))}
    assert all(o.etag for o in objects)


def test_batches_are_chronological_per_station(archive):
    keys = [b.key for b in iter_batches(archive.archive, "miniseed/")]
    assert keys == sorted(keys)
    assert keys[:2] == [("UW", "2023-12", "AAA"), ("UW", "2023-12", "BBB")]
    by_year = plan_batches(next(iter_station_days(archive.archive, "miniseed/UW/2024")), "year")
    assert [(b.key, len(b.objects)) for b in by_year] == [(("UW", "2024", "AAA"), 3), (("UW", "2024", "BBB"), 3)]


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def test_build_whole_prefix(repo, archive):
    manifests = LocalManifests(archive)
    report = _builder(repo, manifests, archive).run()

    assert report.failed == {}
    assert report.station_days == len(DAYS) * 2 + 1
    assert report.batches == 7  # UW: 3 months x 2 stations; XX: 1
    assert len(report.commits) == 1
    tree = open_lazy_datatree(repo.readonly_session("main").store)
    leaf = tree["UW/AAA/.BHZ"]
    # One array from 2023-12-30 through 2024-02-01, built by appending month batches.
    assert leaf.sizes["time"] == ((DAYS[-1] - DAYS[0]).days + 1) * 20 * 86400
    from earthscope_virtual.inventory import open_inventory

    inventory = open_inventory(repo.readonly_session("main").store, station_metadata=False)
    assert len(inventory) == 6  # 3 stations x 2 channels, one row each
    t = default_traces("AAA", DAYS[-1])[0]
    i = (DAYS[-1] - DAYS[0]).days * 20 * 86400 + 6 * 3600 * 20
    np.testing.assert_array_equal(leaf["trace"].isel(time=slice(i, i + t.samples.size)).values, t.samples)
    assert np.isnan(leaf["trace"].isel(time=slice(5 * 20 * 86400, 6 * 20 * 86400)).values).all()


def test_commit_cadence_and_metadata(repo, archive):
    report = _builder(repo, LocalManifests(archive), archive, commit_every=4).run()
    assert len(report.commits) == 3  # 4 + 4 + 3 station-days
    head = next(repo.ancestry(branch="main"))
    assert head.metadata["complete"] is True
    assert head.metadata["checkpoint"] == ["XX", "2023-12", "CCC"]
    assert head.metadata["build_scope"] == "miniseed/"
    url = archive.archive.url("XX", "CCC", DAYS[0])
    assert head.metadata["object_versions"][url].startswith("version-")


def test_resume_after_interruption(repo, archive):
    batches = list(iter_batches(archive.archive, "miniseed/"))
    crash_at = batches[3].key

    class Crashing(LocalManifests):
        def __call__(self, batch):
            if batch.key == crash_at:
                raise KeyboardInterrupt  # not an Exception: aborts the whole run
            return super().__call__(batch)

    with pytest.raises(KeyboardInterrupt):
        _builder(repo, Crashing(archive), archive, commit_every=1).run()
    assert next(repo.ancestry(branch="main")).metadata["complete"] is False

    manifests = LocalManifests(archive)
    report = _builder(repo, manifests, archive).run()
    assert report.resumed_after == list(batches[2].key)
    assert manifests.calls == [b.key for b in batches[3:]]

    manifests.calls.clear()
    report = _builder(repo, manifests, archive).run()  # finished: full, idempotent rerun
    assert report.resumed_after is None
    assert len(manifests.calls) == len(batches)


def test_failed_batches_are_reported_not_fatal(repo, archive):
    failing = ("UW", "2024-01", "AAA")
    report = _builder(repo, LocalManifests(archive, fail=[failing]), archive).run()
    assert list(report.failed) == ["UW.AAA 2024-01 (2 days)"]
    assert report.batches == 6


def test_unindexed_objects_are_reported(repo, archive):
    missing = archive.archive.url("UW", "BBB", DAYS[2])
    report = _builder(repo, LocalManifests(archive, drop=[missing]), archive).run()
    assert report.unindexed == 1 and report.unindexed_examples == [missing]


def test_etag_mismatch_is_skipped(repo, archive):
    report = _builder(repo, LocalManifests(archive, etag="stale"), archive).run()
    assert report.etag_mismatch == report.station_days * 2  # every channel-day entry
    assert report.channel_days == 0


def test_dry_run_cli(archive, capsys, monkeypatch):
    import json

    from build_ic import cli

    monkeypatch.setattr(cli, "OpenDataArchive", lambda: archive.archive)
    assert cli.main(["miniseed/UW/2024", "--repo", "unused", "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["station_days"] == 6 and summary["batches"] == 4
    assert summary["catalog_requests"] == 6


def test_storage_for_parses_targets(tmp_path):
    from build_ic.cli import storage_for

    assert storage_for(str(tmp_path / "r"), None) is not None
    with pytest.raises(SystemExit):
        storage_for("gs://bucket/x", None)


def test_resolved_batch_is_scoped_to_listing(repo, archive):
    """Entries for other stations/days in the provider's answer are ignored."""
    builder = _builder(repo, LocalManifests(archive), archive)
    batch = next(iter_batches(archive.archive, "miniseed/UW/2024"))
    item = builder._resolve(batch)
    assert {s.entry.station for s in item.resolved.segments} == {batch.station}
    assert dataclasses.is_dataclass(item)


# ---------------------------------------------------------------------------
# catalog provider
# ---------------------------------------------------------------------------


def test_build_through_the_catalog(repo, archive):
    """The real provider, its HTTP answered by the local archive: hour marks reach day_times."""
    import zarr

    from build_ic import CatalogManifests

    manifests = CatalogManifests(archive.catalog_client())
    report = _builder(repo, manifests, archive).run()
    manifests.close()
    assert not report.failed and report.unindexed == 0 and report.channels_created == 6
    group = zarr.open_group(repo.readonly_session("main").store, mode="r")["UW/AAA/.BHZ"]
    times = group["day_times"][:]
    assert times.shape[1] == 26 and not np.isnat(times[0, 2:]).all()


def test_objects_the_catalog_cannot_describe_are_reported(repo, archive):
    """A public object whose source version the catalog lacks is skipped and reported, not guessed at."""
    from dataclasses import replace as dc_replace

    from build_ic import CatalogManifests

    stale = sorted(archive.objects)[0]
    lookup = lambda url: dc_replace(archive.source(url), source_version_id="republished") if url == stale else archive.source(url)  # noqa: E731
    manifests = CatalogManifests(archive.catalog_client(lookup=lookup))
    report = _builder(repo, manifests, archive).run()
    manifests.close()
    assert report.unindexed == 1 and report.unindexed_examples == [stale]
    assert report.skipped.get("catalog version differs from the public object's source", 0) > 0


# ---------------------------------------------------------------------------
# station metadata refresh
# ---------------------------------------------------------------------------


def test_build_refreshes_metadata_at_the_end(repo, archive, httpx_mock):
    from earthscope_virtual_build.parser import StationXMLClient

    from evb_testing import STATION_URL_RE

    httpx_mock.add_response(url=STATION_URL_RE, status_code=404, is_reusable=True)
    builder = IcechunkBuilder(
        repo, LocalManifests(archive), BuildConfig(prefix="miniseed/UW/2024"),
        archive=archive.archive, stationxml=StationXMLClient(),
    )
    report = builder.run()
    assert report.metadata is not None
    assert report.metadata.stations == 2  # only the stations this build wrote
    assert report.metadata.unavailable == ["UW.AAA", "UW.BBB"]
    head = next(repo.ancestry(branch="main"))
    assert head.metadata["metadata_refresh"] is True and report.commits[-1] == head.id
    assert sorted(r.url.params["sta"] for r in httpx_mock.get_requests()) == ["AAA", "BBB"]


def test_build_matching_nothing_on_a_new_repo(repo, archive, httpx_mock):
    """No station-days: no commits and no refresh, rather than a crash opening the empty repo."""
    from earthscope_virtual_build.parser import StationXMLClient

    config = BuildConfig(prefix="miniseed/UW/", start=date(2030, 1, 1), end=date(2030, 1, 7))
    report = IcechunkBuilder(
        repo, LocalManifests(archive), config, archive=archive.archive, stationxml=StationXMLClient()
    ).run()
    assert report.station_days == 0 and report.commits == [] and report.metadata is None
    assert httpx_mock.get_requests() == []


def test_refresh_cli(repo, archive, httpx_mock, tmp_path):
    import json

    from build_ic import cli

    from evb_testing import STATION_URL_RE

    _builder(repo, LocalManifests(archive), archive).run()
    httpx_mock.add_response(url=STATION_URL_RE, status_code=404, is_reusable=True)
    report = tmp_path / "refresh.json"
    repo_path = tmp_path / "repo"
    assert cli.refresh_main(["--repo", str(repo_path), "--station", "UW.AAA", "--report", str(report)]) == 0
    assert json.loads(report.read_text())["unavailable"] == ["UW.AAA"]


# ---------------------------------------------------------------------------
# station / day selection
# ---------------------------------------------------------------------------


def test_selection_filters_station_and_days(archive):
    from build_ic import Selection

    sel = Selection("miniseed/", frozenset({"AAA"}), date(2023, 12, 31), date(2024, 1, 1))
    objects = [o for group in iter_station_days(archive.archive, sel) for o in group]
    assert [(o.network, o.station, o.day) for o in objects] == [
        ("UW", "AAA", date(2023, 12, 31)),
        ("UW", "AAA", date(2024, 1, 1)),
    ]
    assert sel.scope == "miniseed/ stations=AAA days=2023-12-31..2024-01-01"


def test_selection_skips_years_outside_range(archive, monkeypatch):
    from build_ic import Selection, listing

    listed = []
    real = listing.obs.list
    monkeypatch.setattr(listing.obs, "list", lambda store, prefix, **kw: listed.append(prefix) or real(store, prefix, **kw))
    list(iter_station_days(archive.archive, Selection("miniseed/UW/", start=date(2024, 1, 1))))
    assert listed == ["miniseed/UW/2024/"]


def test_week_then_following_week_appends(repo, archive):
    """The CLI workflow: one week, then the next, into the same repository."""
    week1 = BuildConfig(prefix="miniseed/UW/", stations=frozenset({"AAA"}), start=date(2023, 12, 25), end=date(2023, 12, 31))
    week2 = BuildConfig(prefix="miniseed/UW/", stations=frozenset({"AAA"}), start=date(2024, 1, 1), end=date(2024, 1, 7))
    r1 = IcechunkBuilder(repo, LocalManifests(archive), week1, archive=archive.archive).run()
    r2 = IcechunkBuilder(repo, LocalManifests(archive), week2, archive=archive.archive).run()
    assert (r1.station_days, r2.station_days) == (2, 2)
    assert r2.resumed_after is None  # a different scope: not mistaken for an unfinished week 1
    tree = open_lazy_datatree(repo.readonly_session("main").store)
    assert sorted(tree["UW"].children) == ["AAA"]
    leaf = tree["UW/AAA/.BHZ"]
    assert leaf.ds.xindexes["time"].t0_ns == np.datetime64("2023-12-30", "ns").astype("int64")
    assert leaf.sizes["time"] == 4 * 20 * 86400  # Dec 30 .. Jan 2


def test_resume_is_scoped_to_filters(repo, archive):
    cfg = dict(prefix="miniseed/UW/", stations=frozenset({"AAA"}))
    crash_at = ("UW", "2024-01", "AAA")

    class Crashing(LocalManifests):
        def __call__(self, batch):
            if batch.key == crash_at:
                raise KeyboardInterrupt
            return super().__call__(batch)

    with pytest.raises(KeyboardInterrupt):
        IcechunkBuilder(repo, Crashing(archive), BuildConfig(**cfg, commit_every=1), archive=archive.archive).run()
    other = IcechunkBuilder(repo, LocalManifests(archive), BuildConfig(prefix="miniseed/UW/", stations=frozenset({"BBB"})),
                            archive=archive.archive).run()
    assert other.resumed_after is None
    again = IcechunkBuilder(repo, LocalManifests(archive), BuildConfig(**cfg), archive=archive.archive).run()
    assert again.resumed_after == ["UW", "2023-12", "AAA"]


def test_dry_run_cli_with_filters(archive, capsys, monkeypatch):
    import json

    from build_ic import cli

    monkeypatch.setattr(cli, "OpenDataArchive", lambda: archive.archive)
    argv = ["miniseed/UW/2024", "--station", "AAA", "--start", "2024-01-01", "--end", "2024-01-02",
            "--repo", "unused", "--dry-run"]
    assert cli.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["station_days"] == 2 and summary["batches"] == 1 and summary["catalog_requests"] == 2
    assert summary["scope"] == "miniseed/UW/2024 stations=AAA days=2024-01-01..2024-01-02"


def test_cli_rejects_reversed_dates():
    from build_ic import cli

    with pytest.raises(SystemExit):
        cli.parse_args(["miniseed/", "--repo", "x", "--start", "2024-02-01", "--end", "2024-01-01"])


@pytest.mark.parametrize(
    ("prefix", "start", "end", "ok"),
    [
        ("miniseed/IU/2025", "2026-01-01", "2026-01-07", False),
        ("miniseed/IU/2025/", "2024-12-25", "2024-12-31", False),
        ("miniseed/IU/2025/032", "2026-01-01", None, False),
        ("miniseed/IU/2025", "2024-12-25", "2025-01-07", True),  # overlaps the year
        ("miniseed/IU/2025", "2025-01-01", None, True),
        ("miniseed/IU/", "2026-01-01", "2026-01-07", True),  # no year in the prefix
    ],
)
def test_cli_rejects_dates_outside_prefix_year(prefix, start, end, ok, capsys):
    from build_ic import cli

    argv = [prefix, "--repo", "x", "--start", start] + (["--end", end] if end else [])
    if ok:
        cli.parse_args(argv)
    else:
        with pytest.raises(SystemExit):
            cli.parse_args(argv)
        assert "outside the prefix's year" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# a channel that changes sample rate partway through a batch
# ---------------------------------------------------------------------------

RATE_DAYS = [date(2024, 3, 1), date(2024, 3, 2), date(2024, 3, 3), date(2024, 3, 4)]


@pytest.fixture
def rate_change(local_archive, tmp_path):
    """UW.DDD.BHZ at 20 Hz for two days, then 40 Hz, all inside one month batch."""
    from evb_testing import Trace

    rng = np.random.default_rng(1)
    for day, rate in zip(RATE_DAYS, (20.0, 20.0, 40.0, 40.0)):
        local_archive.write("UW", "DDD", day, [Trace("", "BHZ", "00:00:00", rate, rng.integers(1, 9, 500, dtype=np.int32))])
    return local_archive, local_repository(tmp_path / "rate-repo", local_archive.archive)


def _day_values(repo, day):
    leaf = open_lazy_datatree(repo.readonly_session("main").store)["UW/DDD/.BHZ"]
    i = (day - RATE_DAYS[0]).days * 20 * 86400
    return leaf["trace"].isel(time=slice(i, i + 500)).values


def test_build_skips_days_after_a_rate_change(rate_change):
    archive, repo = rate_change
    report = _builder(repo, LocalManifests(archive), archive).run()
    assert sum(n for reason, n in report.skipped.items() if reason.startswith("sample rate/dtype changed")) == 2
    assert not np.isnan(_day_values(repo, RATE_DAYS[1])).any()
    assert np.isnan(_day_values(repo, RATE_DAYS[2])).all()  # skipped: a missing chunk, not 40 Hz data on a 20 Hz grid


def test_build_with_verify_first_stores_the_change_but_reads_fail_loudly(rate_change):
    from earthscope_virtual.codecs import MseedLayoutError

    archive, repo = rate_change
    report = _builder(repo, LocalManifests(archive), archive, verify="first").run()
    assert not any(reason.startswith("sample rate/dtype changed") for reason in report.skipped)
    assert not np.isnan(_day_values(repo, RATE_DAYS[1])).any()
    with pytest.raises(MseedLayoutError, match="sample rate is 40 Hz, but the array holds 20 Hz"):
        _day_values(repo, RATE_DAYS[2])


@pytest.mark.parametrize(("argv", "expected"), [([], "ends"), (["--verify", "every"], "every")])
def test_cli_verify_reaches_the_builder(argv, expected, tmp_path, monkeypatch):
    from build_ic import cli

    seen = {}

    class Capture:
        def __init__(self, repo, manifests, config, **kwargs):
            seen["verify"] = config.verify

        def run(self):
            raise SystemExit(0)

    monkeypatch.setattr(cli, "IcechunkBuilder", Capture)
    with pytest.raises(SystemExit):
        cli.main(["miniseed/UW/2024", "--repo", str(tmp_path / "r"), "--no-stationxml", *argv])
    assert seen == {"verify": expected}


def test_cli_rejects_unknown_verify_mode():
    from build_ic import cli

    with pytest.raises(SystemExit):
        cli.parse_args(["miniseed/UW/2024", "--repo", "unused", "--verify", "some"])
