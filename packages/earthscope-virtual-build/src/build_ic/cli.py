"""Command line: build an Icechunk repository from a prefix of the open-data bucket.

Examples::

    # what would be processed (lists the bucket only; no API calls, no writes)
    build-icechunk miniseed/IU/2004 --repo s3://my-bucket/iu.icechunk --dry-run

    # build; AWS credentials for the *target* bucket come from the environment
    build-icechunk miniseed/IU/ --repo s3://my-bucket/iu.icechunk --region us-east-2 \\
        --report iu-report.json

    # one station, one week
    build-icechunk miniseed/IU/2025 --station ANMO --start 2025-01-01 --end 2025-01-07 \\
        --repo s3://my-bucket/iu-anmo.icechunk --region us-east-2

    # pick up station metadata revisions (e.g. on a schedule)
    refresh-icechunk-metadata --repo s3://my-bucket/iu.icechunk --region us-east-2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import icechunk as ic

from earthscope_virtual_build.parser import DEFAULT_CATALOG_URL, CatalogClient, StationXMLClient
from earthscope_virtual_build.parser.segments import DEFAULT_VERIFY, VERIFY_MODES
from earthscope_virtual_build.parser.stationxml import DEFAULT_STATION_BASE_URL
from earthscope_virtual_build.processing import OpenDataArchive, open_or_create_repository, refresh_metadata

from .builder import BuildConfig, IcechunkBuilder
from .listing import Selection, iter_station_days, plan_batches
from .manifests import DEFAULT_MAX_ACTIVE_REQUESTS, CatalogManifests

logger = logging.getLogger("build_ic")


def storage_for(repo: str, region: str | None) -> ic.Storage:
    """Icechunk storage for ``s3://bucket/prefix`` (credentials from the environment) or a local path."""
    parsed = urlparse(repo)
    if parsed.scheme == "s3":
        return ic.s3_storage(
            bucket=parsed.netloc, prefix=parsed.path.strip("/") or None, region=region, from_env=True
        )
    if parsed.scheme in ("", "file"):
        return ic.local_filesystem_storage(str(Path(parsed.path).absolute()))
    raise SystemExit(f"unsupported --repo {repo!r}; use s3://bucket/prefix or a local path")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="build-icechunk",
        description="Build or extend an Icechunk repository of virtual references to every "
        "station-day miniSEED object under PREFIX of the EarthScope open-data bucket.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("prefix", help="bucket prefix, e.g. miniseed/, miniseed/IU/ or miniseed/IU/2004")
    p.add_argument("--repo", required=True, help="target repository: s3://bucket/path or a local path")
    p.add_argument("--region", default=None, help="AWS region of the target repository bucket")
    p.add_argument("--branch", default="main")
    p.add_argument("--station", action="append", default=None, metavar="STA",
                   help="only these station codes (repeatable, or comma-separated)")
    p.add_argument("--start", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                   help="first day to process (inclusive)")
    p.add_argument("--end", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                   help="last day to process (inclusive)")
    p.add_argument("--span", choices=["month", "year"], default="month",
                   help="station-days per batch (one write each)")
    p.add_argument("--max-catalog-requests", type=int, default=DEFAULT_MAX_ACTIVE_REQUESTS,
                   help="max catalog requests in flight at once, across the whole build")
    p.add_argument("--commit-every", type=int, default=2000, metavar="STATION_DAYS",
                   help="commit after this many station-days")
    p.add_argument("--commit-minutes", type=float, default=10.0, help="...or after this many minutes")
    p.add_argument("--concurrency", type=int, default=4,
                   help="batches resolved in parallel (their catalog requests still obey "
                   "--max-catalog-requests)")
    p.add_argument("--peek-workers", type=int, default=8, help="first-record reads in parallel per batch")
    p.add_argument("--verify", choices=VERIFY_MODES, default=DEFAULT_VERIFY,
                   help="channel-days whose first record is read for sample rate and encoding: "
                        "each channel's first day in a batch, its first and last day (and every "
                        "day if they differ), or every day")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="ignore the checkpoint of an unfinished build of this prefix")
    p.add_argument("--no-record-versions", dest="record_versions", action="store_false",
                   help="leave object version ids out of commit metadata")
    p.add_argument("--no-stationxml", dest="stationxml", action="store_false",
                   help="skip the end-of-build StationXML refresh of the inventory")
    p.add_argument("--max-stationxml-requests", type=int, default=1,
                   help="max StationXML requests in flight at once, across the whole build")
    p.add_argument("--station-url", default=DEFAULT_STATION_BASE_URL, help="fdsnws-station base URL")
    p.add_argument("--catalog-url", default=DEFAULT_CATALOG_URL)
    p.add_argument("--dry-run", action="store_true", help="list and plan only; no API calls or writes")
    p.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    p.add_argument("-v", "--verbose", action="count", default=0)
    args = p.parse_args(argv)
    if args.start and args.end and args.end < args.start:
        p.error("--end is before --start")
    problem = selection_for(args).problem()
    if problem:
        p.error(problem)
    return args


def selection_for(args: argparse.Namespace) -> Selection:
    stations = None
    if args.station:
        stations = frozenset(code.strip() for value in args.station for code in value.split(",") if code.strip())
    return Selection(args.prefix, stations, args.start, args.end)


def dry_run(archive: OpenDataArchive, args: argparse.Namespace) -> dict:
    per_network_year: Counter[str] = Counter()
    batches = station_days = size = 0
    selection = selection_for(args)
    for objects in iter_station_days(archive, selection):
        first = objects[0]
        per_network_year[f"{first.network}/{first.day:%Y}"] += len(objects)
        planned = plan_batches(objects, args.span)
        batches += len(planned)
        station_days += len(objects)
        size += sum(o.size for o in objects)
        logger.info("%s/%s: %d station-days", first.network, f"{first.day:%Y}", len(objects))
    return {
        "scope": selection.scope,
        "batches": batches,
        "catalog_requests": station_days,  # one per station-day (plus a HEAD of the object)
        "station_days": station_days,
        "archive_bytes": size,
        "station_days_per_network_year": dict(per_network_year),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose > 1 else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.verbose == 0:
        logging.getLogger("httpx").setLevel(logging.WARNING)

    archive = OpenDataArchive()
    if args.dry_run:
        summary = dry_run(archive, args)
        print(json.dumps(summary, indent=2))
        if args.report:
            args.report.write_text(json.dumps(summary, indent=2))
        return 0

    repo = open_or_create_repository(storage_for(args.repo, args.region), archive)
    selection = selection_for(args)
    config = BuildConfig(
        prefix=args.prefix,
        stations=selection.stations,
        start=selection.start,
        end=selection.end,
        branch=args.branch,
        span=args.span,
        commit_every=args.commit_every,
        commit_minutes=args.commit_minutes,
        concurrency=args.concurrency,
        peek_workers=args.peek_workers,
        verify=args.verify,
        resume=args.resume,
        record_versions=args.record_versions,
    )
    manifests = CatalogManifests(CatalogClient(args.catalog_url, max_active_requests=args.max_catalog_requests))
    stationxml = (
        StationXMLClient(args.station_url, max_active_requests=args.max_stationxml_requests)
        if args.stationxml
        else None
    )
    try:
        report = IcechunkBuilder(repo, manifests, config, archive=archive, stationxml=stationxml).run()
    finally:
        manifests.close()
        if stationxml is not None:
            stationxml.close()

    print(report.summary())
    if args.report:
        args.report.write_text(json.dumps(report.to_dict(), indent=2))
    return 1 if report.failed else 0


def parse_refresh_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="refresh-icechunk-metadata",
        description="Refresh the /meta inventory's StationXML columns (site, coordinates, sensor, "
        "units) from fdsnws-station, picking up metadata revisions. Never touches the data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--repo", required=True, help="repository: s3://bucket/path or a local path")
    p.add_argument("--region", default=None, help="AWS region of the repository bucket")
    p.add_argument("--branch", default="main")
    p.add_argument("--station", action="append", default=None, metavar="NET.STA",
                   help="refresh only these stations (repeatable); default: every station in the inventory")
    p.add_argument("--max-stationxml-requests", type=int, default=1,
                   help="max StationXML requests in flight at once")
    p.add_argument("--station-url", default=DEFAULT_STATION_BASE_URL, help="fdsnws-station base URL")
    p.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    return p.parse_args(argv)


def refresh_main(argv: list[str] | None = None) -> int:
    args = parse_refresh_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    stations = None
    if args.station:
        try:
            stations = [tuple(s.split(".", 1)) for s in args.station]
        except ValueError:
            raise SystemExit("--station must look like NET.STA") from None
    repo = open_or_create_repository(storage_for(args.repo, args.region), OpenDataArchive())
    with StationXMLClient(args.station_url, max_active_requests=args.max_stationxml_requests) as client:
        result = refresh_metadata(repo, client=client, stations=stations, branch=args.branch)  # type: ignore[arg-type]
    print(result.summary())
    if args.report:
        args.report.write_text(json.dumps(dataclasses.asdict(result), indent=2))
    return 1 if result.failed else 0


if __name__ == "__main__":
    sys.exit(main())
