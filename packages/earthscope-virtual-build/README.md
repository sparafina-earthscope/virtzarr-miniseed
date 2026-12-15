# earthscope-virtual-build (internal)

Builds virtual [Zarr](https://zarr.dev) / [Icechunk](https://icechunk.io)
datasets over EarthScope's station-day miniSEED archive. Readers don't need
this package: they install [`earthscope-virtual`](../earthscope-virtual),
whose codecs, conventions and `/meta` schema this package writes against.

Where each channel's records live comes from the EarthScope catalog
(`catalog-api.prod.earthscope.org/miniseed/content`): for every channel in a
station-day object, the byte range, the first and last sample time, and an
hourly index of record start times. The catalog indexes the internal
repository objects; each public open-data object names the one it was copied
from in its S3 metadata (`x-amz-meta-source-object-key`, e.g.
`…/ANMO.IU.2026.002#3` for a republished object, and
`x-amz-meta-source-version-id`). So each station-day costs one anonymous
`HEAD` of the public object (which also gives its ETag and version id) and
one catalog request for exactly that source key and version. Catalog items
for any other version are rejected: a republished object's offsets differ
from the original's. The bucket is read anonymously.

Ships two import packages:

* `earthscope_virtual_build`: the library (parser, processing, StationXML);
* `build_ic`: the bulk builder, with the `build-icechunk` and
  `refresh-icechunk-metadata` commands.

## Quickstart

```python
import earthscope_virtual as ev                 # reading
import earthscope_virtual_build as evb          # building
from datetime import date

# 1. Ask the catalog where one station's data lives, day by day (inclusive).
manifest = evb.catalog_manifest("IU", "ANMO", date(2025, 10, 2), date(2025, 10, 3))

# 2. Resolve it: one small range read per channel (its first record) supplies
#    the sample rate, encoding and sampling offset that the catalog lacks.
resolved = evb.resolve_manifest(manifest)
print(resolved.summary())

# 3a. Explore in memory...
dt = ev.open_lazy_datatree(evb.build_manifest_store(resolved))

# 3b. ...or persist the references to Icechunk, ETag-pinned.
repo = evb.local_repository("earthscope.icechunk")  # or open_or_create_repository(ic.s3_storage(...))
print(evb.ingest(repo, resolved).summary())
evb.refresh_metadata(repo)                      # station metadata for the /meta inventory
```

For the VirtualiZarr parser interface, `evb.CatalogParser()(url, registry)`
returns a `ManifestStore` for one station-day object (`url` in the public
bucket), with `registry = evb.OpenDataArchive().registry()`.

## Versions and ETags

* **Icechunk refs are pinned to ETags.** Each trace chunk is written with the
  public object's ETag (from the same `HEAD` that matched it to the catalog)
  as its Icechunk checksum. If the archive object
  is later replaced, Icechunk refuses to read that chunk rather than decoding
  the wrong bytes; re-ingesting that day picks up the new object and ETag.
  Entries without an ETag fall back to a last-modified pin at resolve time.
* **Commits record object versions.** Each ingest commit's metadata holds
  `{"objects": {url: {"version_id": ..., "etag": ...}}}` for every object it
  references (`repo.ancestry(...)` → `snapshot.metadata`).
* virtualizarr 2.8 has no per-chunk ETag support, so `ingest` lets virtualizarr
  create and resize the arrays (and write the inlined time chunks) and writes
  the trace refs itself with `IcechunkStore.set_virtual_refs`. Reads through an
  in-memory `ManifestStore` are not ETag-checked.
* Icechunk cannot pin an S3 *version id*, only an ETag or a modification time.
  The recorded version ids are for provenance and recovery
  (e.g. `obstore.get(store, key, options={"version": version_id})`).

## Timing

Each channel-day's first and last sample time and its 24 hour marks (the
start time of the record in effect during each hour, from the catalog's
hourly index) are stored in the leaf's `day_times`. A day's origin is its midnight plus the
sub-sample offset of its first sample (offsets within 100 µs of the second,
or 1% of a sample if smaller, count as 0: that is clock jitter), and the
trace codec (`time_origin="first_sample"`) derives the same offset from each
chunk's earliest sample. So offset changes between days, e.g. after a
restart, are exact with no extra reads. Readers refine timestamps hour by
hour from the marks (see the `earthscope-virtual` README), so a change that
persists shifts timestamps from the next hour on. New leaves have no `time`
array, so each commit writes three arrays per touched channel: `trace`,
`day_times` (chunks of 16 days, 3.3 KB) and `day_catalog` (chunks of 256
days, 2 KB), the last two stored inside the manifest.

`day_catalog` keeps the catalog's `discontinuity_count` and
`time_ordered_records` for each channel-day, and `/meta` counts them per
channel (`discontinuity_days`, `discontinuities`, `unordered_days`), recounted
over the whole array on each ingest so re-ingesting a day never double
counts. A leaf built before `day_catalog` existed gets one on its next
ingest, with -1 (unknown) for its earlier days. For exact gaps and overlaps,
readers use `earthscope_virtual.find_time_tears`.

A day whose `end - start` is not a whole number of samples changed timing
*within* the day; within each hour, samples after a change are rounded to
the hour's grid. Ingest reports these (`IngestResult.timing_irregular`; "channel-days with
timing changes" in the build report) and keeps a per-channel count in
`/meta` (`timing_irregular_days`). Readers find the days and hours with
`earthscope_virtual.find_timing_changes`.

These days are worth a look, but are not in themselves errors: a restart at
a new timing is normal, and the data around it is placed to within half a
sample. They are no longer how sample-rate or encoding changes would show up:
the build skips those days (`--verify`) and the codec refuses to decode them
(`MseedLayoutError`).

Leaves from earlier layouts (`day_bounds`, `data_start`/`data_end`) cannot
be appended to; rebuild.

## Keeping a repository up to date

`ingest` is incremental and safe to re-run, so a daily job is just
`catalog_manifest` for the newest days followed by `ingest`:

| Days in the manifest, relative to a channel already in the repo | What happens |
| --- | --- |
| after the channel's current end | appended; skipped days become missing chunks |
| inside the channel's current range | that day's reference is overwritten, with its current ETag (late or republished data) |
| before the channel's time origin | reported in `result.skipped` |
| channel not yet in the repo | created, starting at the manifest's first day |
| sample rate or dtype differs from the stored array | reported in `result.skipped` |

A channel's sample rate and encoding are not in the catalog; they come from
reading the first record of a channel-day (a *peek*). `verify` on
`resolve_manifest` (and `--verify` on `build-icechunk`) picks which days are
peeked:

| `verify` | Peeks | Catches |
| --- | --- | --- |
| `"first"` | each channel's earliest day | nothing: later days are assumed to match |
| `"ends"` (default) | its earliest and latest day; every day if those disagree or a peek fails | a change that persists to the end of the window |
| `"every"` | every channel-day | any change |

Days that are not peeked take the earliest day's properties. Days that no
longer match the channel's array are reported in `result.skipped` rather than
written. A change that `"ends"` misses (one undone before the window ends) is
still never decoded onto the wrong grid: the trace codec raises
`MseedLayoutError` for that day instead (see the `earthscope-virtual`
README). `verify_every_day=True` is the older spelling of `verify="every"`.
`resolve_manifest` accepts any `concurrent.futures.Executor` for the peeks.

Data reaches the bucket about two days after the facility receives it, and
the bucket publishes object-created notifications on SNS
(`arn:aws:sns:us-east-2:161057982967:earthscope-geophysical-data-object_created`).

## Building a repository for a bucket prefix

`build-icechunk` walks every station-day object under a prefix of the
open-data bucket and writes ETag-pinned virtual references to an Icechunk
repository on S3. Every example below writes to the **same** repository:
build one repository and grow it, rather than one per network or station
(see [One repository](#one-repository)).

```bash
REPO=s3://my-bucket/earthscope.icechunk

# Plan only: list the bucket, count batches; no API calls, no writes.
build-icechunk miniseed/IU/2004 --repo $REPO --dry-run

# Build. Credentials for the *target* bucket come from the environment;
# the open-data bucket itself is read anonymously.
build-icechunk miniseed/IU/ --repo $REPO --region us-east-2 --report iu-report.json

# Another network, into the same repository.
build-icechunk miniseed/II/ --repo $REPO --region us-east-2 --report ii-report.json

# Keep it current: the newest days of one station (or of everything).
build-icechunk miniseed/IU/2026 --station ANMO --start 2026-09-01 --end 2026-09-07 \
    --repo $REPO --region us-east-2
```

`PREFIX` can be `miniseed/`, a network (`miniseed/IU/`), a year
(`miniseed/IU/2004`), or anything finer; `--station` and an inclusive
`--start`/`--end` narrow it (dates outside a year prefix are rejected).

* **Batches.** One station over one calendar month (`--span year` for fewer,
  larger writes) is one write, plus two first-record reads per channel (its
  first and last day in the batch; every day if they disagree; see
  `--verify`).
* **Catalog requests.** One per station-day (plus a `HEAD` of the public
  object), with at most `--max-catalog-requests` (1) in flight across the
  whole build. A request backing off after a 429/5xx keeps its slot.
* **Pipelining.** `--concurrency` batches are resolved in parallel; a single
  writer applies them in chronological order, so each channel is appended
  oldest-first.
* **Station metadata.** After the last commit, the inventory's StationXML
  columns are refreshed for the stations written (one request per station, at
  most `--max-stationxml-requests` (1) in flight), in one extra commit;
  `--no-stationxml` skips it.
* **Commits.** Every `--commit-every` station-days (2,000) or
  `--commit-minutes` (10), and at the end, each recording object versions and
  a checkpoint. Manifests are split per 365 days along `time`, and a commit
  rewrites up to 16 manifests at once (Icechunk's
  `max_concurrent_manifest_fetches_during_commit`; its default is 1).
* **Resume.** Rerunning a scope (prefix plus filters) whose last build didn't
  finish resumes after its checkpoint (`--no-resume` to start over).
* **Checks.** Catalog items must be for the exact version the public object
  was copied from (others are skipped as "catalog version differs"), listing
  ETags are compared with the `HEAD`'s (mismatches skipped), listed objects
  without usable catalog entries are reported ("unindexed"), and so are
  channel-days with timing changes. `--report`
  writes everything as JSON; the exit status is non-zero if a batch failed.

Run prefixes in chronological order: a channel's array starts at the first
day written. Use one writer per branch.

### One repository

Put every network and station in one repository, under its
`/<network>/<station>/<location>.<channel>` groups, and select what you need
when reading, rather than building a repository per network or station:

```python
store = ev.open_repository(ic.s3_storage(bucket="my-bucket", prefix="earthscope.icechunk",
                                         region="us-east-2", from_env=True)).readonly_session("main").store
ev.open_lazy_datatree_parallel(store, group="IU/ANMO")             # one station
inv = ev.open_inventory(store)                                     # or search the inventory...
ev.open_lazy_datatree_parallel(store, paths=inv[inv.network == "IU"].path)  # ...and open what matches
```

* **Why one.** One inventory (`/meta`) to search, one place to keep
  current, one history of commits and object versions, and readers that
  never need to know which repository holds a station. Opening a group or
  `paths=` reads only those leaves, so a large repository costs readers
  nothing extra.
* **Builds take turns.** There is one writer per branch, so builds of
  different prefixes into the repository run one after another, not at the
  same time (`--concurrency` still overlaps the reads within a build).
  Every commit also rewrites `/meta`, so concurrent writers would conflict.
* **Oldest first, per channel.** A channel's array starts at the first day
  written for it, and days before that are skipped ("before the array
  origin"). Build each network's history before keeping it current: build
  `miniseed/IU/` (all years, oldest first) before adding last week, not the
  other way round. Networks and stations don't constrain each other.
* **Separate repositories still make sense** for things that must not mix:
  a test build, a different archive, or a layout change that needs a
  rebuild (build the new one next to the old, then switch readers).

## Station metadata (StationXML)

The repository keeps only a few discovery fields per channel in `/meta` and
refreshes them from `fdsnws-station`, the source of truth:

```python
evb.refresh_metadata(repo)                              # every station in the inventory
evb.refresh_metadata(repo, stations=[("IU", "ANMO")])
```

```bash
refresh-icechunk-metadata --repo s3://my-bucket/earthscope.icechunk --region us-east-2
```

* One `level=channel` request per station; it contains every station epoch.
* Each row's metadata columns are replaced **as a set** from the channel epoch
  in force at the channel's last sample, so epochs never mix.
  `metadata_as_of` records when they were fetched.
* Each channel's `latitude`, `longitude` and `elevation` are also written to
  its leaf group's attributes, with `station_metadata_as_of`; leaves whose
  coordinates haven't changed are not rewritten.
* Ingest maintains only the data columns, so later ingests keep the metadata
  (in `/meta` and on the leaves).
* Descriptive attributes added after a repository was built (the root's ACDD
  attributes, `trace`'s `long_name` and `units`) are filled in by its next
  ingest, for the channels that ingest touches; existing values are never
  overwritten.
* Unavailable or failing stations keep their values and are reported;
  channels missing from StationXML are cleared and reported; StationXML's
  nominal sample rate is checked against the arrays.
* Each refresh is one commit.

## Architecture

```
src/earthscope_virtual_build/
  _time.py         UTC-day grid, sampling offsets
  parser/          VirtualiZarr parsing of station-day objects
    catalog.py           public object -> its source -> catalog items -> ManifestEntry
    manifest.py          ManifestEntry (path, range, ETag, version, hour marks), Manifest
    segments.py          first-record peek -> sample rate, encoding, dtype, offset
    arrays.py            segments -> ManifestArrays / ManifestGroups
    parser.py            CatalogParser: parser(object_url, registry) -> ManifestStore
    stationxml.py        StationXML client (cached, rate-limited), epoch lookup
  processing/      resolving against the archive, persisting
    archive.py           OpenDataArchive: bucket location, anonymous access
    build.py             resolve_manifest, build_manifest_store
    icechunk.py          repository config, incremental ETag-pinned ingest
    inventory.py         /meta rows from segments and StationXML
    metadata.py          refresh_metadata
src/build_ic/      bulk builds over a bucket prefix
    listing.py           prefix walk -> station-day objects -> station-month batches
    manifests.py         catalog entries per batch
    builder.py           pipelined resolve/write loop, commit cadence, resume
    cli.py               build-icechunk, refresh-icechunk-metadata
```

`OpenDataArchive.local(path)` points the same layout at a local directory,
which is how the test suite runs offline.
