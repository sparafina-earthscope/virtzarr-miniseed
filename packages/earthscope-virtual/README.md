# earthscope-virtual

Read virtual [Zarr](https://zarr.dev) / [Icechunk](https://icechunk.io)
datasets over EarthScope's station-day miniSEED archive.

The datasets hold byte-range references into the public
[EarthScope AWS Open Data bucket](https://registry.opendata.aws/earthscope-geophysical-data/)
(`s3://earthscope-geophysical-data`, us-east-2), so no miniSEED is copied. This
package provides the Zarr codecs that decode those byte ranges on read
(through [`pymseed`](https://github.com/EarthScope/pymseed)), and openers
that return xarray DataTrees with a lazy time axis. The archive is read
anonymously, so no AWS account is needed to read the data itself.

```bash
pip install earthscope-virtual
```

Requires Python ≥ 3.12. Dependencies: zarr, icechunk, xarray, dask, numpy,
pandas, pymseed.

## Quickstart

```python
import icechunk as ic
import earthscope_virtual as ev

# Open a repository. Credentials are only for the bucket holding the
# repository; the archive bytes it references are read anonymously.
storage = ic.s3_storage(bucket="my-bucket", prefix="earthscope.icechunk", region="us-east-2", from_env=True)
repo = ev.open_repository(storage)
store = repo.readonly_session("main").store

# Find channels with the /meta inventory (a pandas DataFrame)...
inv = ev.open_inventory(store)
lp = inv[(inv.sample_rate == 1.0) & inv.channel.str.endswith("Z")]

# ...and open just those, lazily.
tree = ev.open_lazy_datatree_parallel(store, paths=lp.path, trace_dtype="float32")
tree["IU/ANMO/00.LHZ"]["trace"].sel(time=slice("2025-10-02", "2025-10-03")).plot()
```

`ev.open_lazy_datatree_parallel(store, group="IU/ANMO")` opens a subtree, and
`ev.open_lazy_datatree(store)` opens everything through xarray's own tree
walk. Both accept any Zarr store built for this layout, not only Icechunk.

## Reading efficiently

* **Use the openers.** They install a `ChunkedTimeIndex` (one origin per
  channel-day) that answers `.sel(time=...)` with a binary search and
  arithmetic. Stock `xarray.open_zarr` would instead build an in-memory index
  over every timestamp: 10 million for three days at 40 Hz, and billions for
  a year at 100 Hz. If you open a leaf group yourself, call
  `ev.install_time_index(ds)` on it.
* **`trace_dtype`.** `"float64"` (default) and `"float32"` decode gaps to NaN;
  `None` keeps the stored int32 with `_FillValue` in gaps. A 200 Hz
  channel-day is 17.28M samples: 138 MB as float64, 69 MB as float32 or int32.
  float32 is exact for counts up to ±2**24.
* **A stored chunk is one channel-day.** Selecting one minute still fetches
  and decodes that channel's whole day, so batch nearby reads.
* **`days_per_chunk`.** Dask chunks span several days: `"auto"` (default)
  aims for about 2**24 samples each (1 day at 100 Hz, 4 at 40 Hz, about six
  months at 1 Hz), so low-rate channels don't produce a task per day. Days
  inside a dask chunk are fetched concurrently. Pass an int to choose.
* **Raise zarr's read concurrency.** zarr fetches at most 10 chunks at a time
  per process by default, so a six-month dask chunk is about 18 rounds of
  requests. Set `zarr.config.set({"async.concurrency": 32})` (or more) in a
  single process. Dask worker *processes* don't see that setting: set the
  environment variable `ZARR_ASYNC__CONCURRENCY` before starting them.
* **Retries.** `ev.open_repository` retries failed requests, virtual-chunk
  fetches included (up to 6 tries). A repository otherwise uses the retry
  settings recorded when it was created, and one created on local disk
  records a single try, so one transient failure (e.g. a DNS lookup while
  many workers connect at once) would fail the whole read.
* **Concurrency.** Each chunk decodes in one libmseed call that releases the
  GIL, so dask threads scale; run compute in us-east-2, next to the archive.
* **`paths=`** opens the leaves you name without walking the tree; use it with
  the inventory for large repositories.

## Layout

```
/meta                                     inventory: one row per channel
    path, source_id, network, station, location, channel, dtype   (record)  string
    sample_rate                                                   (record)  float64
    start, end                                                    (record)  datetime64[ms]
    site, sensor, units                                           (record)  string
    latitude, longitude, elevation                                (record)  float64
    metadata_as_of                                                (record)  datetime64[ms]
    timing_irregular_days                                         (record)  int64
    discontinuity_days, discontinuities, unordered_days           (record)  int64
    bbox                                                          (record)  WKB bytes
/<network>/<station>/<location>.<channel>
    trace       (time)        int32 / float32 / float64, one chunk per UTC day
    day_times   (day, mark)   datetime64[ns], per channel-day: first sample, last sample, 24 hour marks (NaT: none)
    day_catalog (day, catalog_field)  int32, per channel-day: the catalog's discontinuity count, records in time order (1/0) (-1: unknown)
```

* **Timestamps are the channel's real sample times.** Each channel samples at
  a sub-sample offset from the second (IU.ANMO.00.BHZ: 19.538 ms past each
  25 ms step), and the offset can change, e.g. after a restart. Each day's
  chunk starts at its own *origin*: midnight plus that day's offset, from the
  day's first sample. So timestamps are exact for every day, and a day's
  last sample stays in its day. Different channels sit on different grids;
  align them explicitly before combining sample by sample.
* **Hour by hour within a day.** Each hour's timestamps follow the offset of
  its *hour mark* (the start time of the record in effect during that hour,
  from the EarthScope catalog's hourly index), kept within half a sample of
  the day's grid so every sample stays in the same slot. A restart at a new
  offset then shifts timestamps from the next hour on, rather than leaving
  them on the old grid until midnight. Changes inside an hour (a clock
  drifting during a short burst of data) are rounded, by up to half a
  sample. Days whose first and last samples are not a whole number of
  samples apart are counted per channel in `/meta` (`timing_irregular_days`).
* `day_times[:, 0]` / `[:, 1]` hold each channel-day's first and last sample
  time and `[:, 2 + h]` hour `h`'s mark. The openers build the time index
  from it and leave it out of the datasets.
* `day_catalog[:, 0]` / `[:, 1]` hold what the EarthScope catalog says about
  each channel-day's records: its `discontinuity_count` (time tears, gaps
  and overlaps together) and whether they are in time order. The openers
  leave it out of the datasets too; `/meta` sums it per channel (see
  [Gaps and overlaps](#gaps-and-overlaps-time-tears)).
* There is no stored time array (keeping commits to three small arrays per
  channel).
  Timestamps follow from `day_times` and the leaf attributes: see
  `earthscope_virtual.conventions`, or let the openers build them.
* `trace` sets `_FillValue`, so gaps and missing days decode to NaN.
* Leaf attributes `earthscope_t0_ns` (first day's start plus the default
  offset) and `earthscope_dt_ns` (sample period); see
  `earthscope_virtual.conventions`.
* Once station metadata has been refreshed, leaf attributes `latitude`,
  `longitude` (degrees) and `elevation` (metres) from StationXML, and
  `station_metadata_as_of` (when they were recorded), so a leaf opened on its
  own says where it is. Like `/meta`'s metadata columns, they are for
  finding data; query `fdsnws-station` for the epoch you process.
* `trace` attributes `long_name` (`NET.STA.LOC.CHA samples`) and, for integer
  traces, `units: counts` (raw digitizer counts; float channels may already
  be in physical units, so they carry none).
* Root attributes follow [ACDD-1.3](https://wiki.esipfed.org/ACDD)
  (`Conventions`, `title`, `summary`, `source`). Not CF: there is no stored
  time coordinate (see [Why a custom opener](#why-a-custom-opener)).

### The inventory (`/meta`)

One row per channel of data columns (path, ids, sample rate, dtype, first and
last sample time), stored in the repository. Station metadata is not taken
from the repository: `open_inventory` fetches it live from EarthScope's
[`fdsnws-station`](https://service.earthscope.org/fdsnws/station/1/), so
revisions show up without a rebuild. It asks for whole networks over the
inventory's time span (two text-format queries, a second or two for tens of
thousands of channels) and adds, per channel, the epoch in force at its last
sample: `site`, `latitude`, `longitude`, `elevation`, `depth`, `azimuth`,
`dip`, `sensor`, `units`, `scale` (sensitivity), `epoch_start`, `epoch_end`.
Channels the service does not know get empty values.

```python
inv = ev.open_inventory(store)                          # data + live station metadata
inv = ev.open_inventory(store, station_metadata=False)  # data columns only, offline
meta = ev.fetch_station_metadata(inv)                   # the metadata alone, indexed by path
```

These columns are for **finding** data; for processing (instrument response),
query `fdsnws-station` for the time window you process, e.g. with ObsPy.

`/meta` follows the
[zarr-datafusion-search](https://github.com/developmentseed/zarr-datafusion-search)
layout, so it can also be queried with SQL. zarr-datafusion-search 0.1.2 cannot
read Icechunk 2 sessions yet, so copy `/meta` to a plain Zarr store first
(it is small; `export_inventory` fills the copy's `site`, coordinates,
`elevation`, `sensor` and `units` from the live service, as `open_inventory`
does), and use `datafusion` 53.x, which its table provider is built against:

```python
import obstore
from datafusion import SessionContext
from zarr_datafusion_search import ZarrTable

ev.export_inventory(store, "meta.zarr")
table = await ZarrTable.from_obstore(obstore.store.LocalStore("meta.zarr"), "/meta")
ctx = SessionContext()
ctx.register_table("channels", table)   # keep `table` referenced while querying
ctx.sql("SELECT path FROM channels WHERE sample_rate = 1.0 AND channel LIKE '%Z'").to_pandas()
```

Unknown coordinates are NaN, which SQL sorts above every number, so add
`NOT isnan(latitude)` to range filters. `count(*)` fails in 0.1.2; count a
column instead.

## Without the openers

The codecs register with zarr on install, so any zarr-python 3 reader can
decode the arrays:

```python
import zarr
trace = zarr.open_array(store, path="IU/ANMO/00.BHZ/trace", mode="r")
trace[:40]   # the first second of the first day, as int32
```

Opening an Icechunk repository without `ev.open_repository` needs the
archive authorized explicitly:

```python
ic.Repository.open(storage, authorize_virtual_chunk_access={
    "s3://earthscope-geophysical-data/": ic.Credentials.S3(ic.s3_anonymous_credentials())})
```

## Why a custom opener

The codecs alone decode the samples, and plain xarray opens the groups
(`xr.open_datatree(store, engine="zarr", consolidated=False, chunks=None)`),
but:

* **No timestamps.** There is no stored `time` array (it would add
  another array to every commit). Timestamps are computed from `day_times` and the
  leaf attributes, per day and per hour, by `ChunkedTimeIndex`. Plain xarray
  sees a `time` dimension with no coordinate, so `.sel(time=...)` doesn't
  work.
* **A stored time array wouldn't be lazy.** xarray builds an in-memory index
  over every value of a dimension coordinate (billions for a year at 100 Hz).
  `create_default_indexes=False` keeps it lazy, but then there is no index
  to select with. `ChunkedTimeIndex` stores one origin per hour and answers
  `.sel` with arithmetic, keeping the coordinate a dask array.
* **Serial, slow opens.** `xr.open_datatree` opens groups one at a time, and
  `chunks={}` makes dask serialize the whole Icechunk session for every
  variable (slow, and it can deadlock). The openers give dask explicit
  tokens and open leaves concurrently: about a minute for 24,000 leaves from
  outside AWS, almost all of it reading each leaf's `day_times` and building
  the datasets.

If you open groups yourself, `ev.install_time_index(ds)` adds the lazy time
index to one leaf dataset. `ev.open_lazy_datatree_parallel_zarr_meta` takes
the same arguments as `ev.open_lazy_datatree_parallel` and returns the same
tree, built from the Zarr metadata without `xr.open_dataset` (about 15%
faster for a full open).

## The time index (`ChunkedTimeIndex`)

Each leaf's `time` coordinate is backed by a custom xarray index that stores
only *origins*: one timestamp per hour (or per day for leaves without hour
marks), built from `day_times` and the leaf attributes (see
[Layout](#layout)). Within an hour the samples are regular, so slot `k` of
hour `h` is at `origin[h] + k * dt`.

* **Selection is arithmetic.** `.sel(time=...)` finds the hour with a binary
  search over the origins, then the slot by division; nothing is decoded and
  no timestamp array is built. Memory is 8 bytes per hour: about 70 KB per
  channel-year, whatever the sample rate.
* **The coordinate stays lazy.** `ds["time"]` is a dask array, chunked like
  `trace`, that computes timestamps only for the chunks you load.
* **Selection rules.** A scalar label selects the sample at or before it.
  Slices follow pandas' partial-string rules (`"2025-10-02"` covers the whole
  day). `method="nearest"` is not supported. Contiguous `isel` slices keep
  the index; integer or stepped `isel` drops it.
* **Timestamps are monotonic** even when the offset changes between hours,
  so slices across hour and day boundaries behave normally.
* `ds.xindexes["time"].to_pandas_index()` materializes every timestamp, if
  you really need them (8 bytes per sample).

## Gaps and overlaps (time tears)

miniSEED stores a channel-day as a sequence of small records, each with the
time of its first sample and the sample rate in its header; there is no grid.
A *time tear* is where consecutive records don't line up: the next record
starts later than the previous one ended (a gap, e.g. a telemetry outage) or
earlier (an overlap, e.g. duplicated records).

When a chunk is decoded, libmseed joins records that follow on within half a
sample into continuous segments, so a tear splits the day into segments. The
codec places each segment at the slot nearest its start on the day's grid:

* **Gaps are NaN.** Data from 1:00–1:30 and 1:35–2:00 reads as data, then
  NaN for 1:30–1:35 (12,000 samples at 40 Hz), then data; the int32 fill
  value with `trace_dtype=None`. The time coordinate runs straight through
  the gap, so slices across it work normally.
* **Resuming on the same timing** (the usual case after an outage, the
  digitizer kept running): samples after the gap land exactly on their
  slots.
* **Resuming at a new sub-sample timing** (e.g. after a restart): samples are
  rounded to the nearest slot, by at most half a sample, until the next hour
  mark picks up the new timing. Such days are counted in `/meta`
  (`timing_irregular_days`); `ev.find_timing_changes(store, path)` lists
  them, with the hour from which timestamps follow the new timing and how
  far it sits from the day's grid, from `day_times` alone (no samples are
  read). One edge case: when the new timing is close to half a sample from
  the old grid, the very first sample of that hour can still round into the
  previous hour's last slot, labelled up to half a sample early; the rest of
  the hour is exact.
* **Overlaps** map both segments to the same slots; the one decoded later
  wins, so which of the overlapping samples you read depends on decode
  order. `find_time_tears` (below) shows where that happens.
* **A different sample rate or sample type** (e.g. a channel switched from 40
  to 100 Hz, or from integer to float encoding, after its array was laid out)
  cannot be placed on the grid. The codec raises
  `earthscope_virtual.MseedLayoutError` naming the channel and the first
  record that doesn't fit, rather than return misplaced or silently cast
  samples. Builds skip such days by default, so this only happens for
  changes a build's checks missed: arrays built with `verify="first"` or by
  earlier versions, or a change undone within one batch (see
  `verify` in the `earthscope-virtual-build` README).

### Finding tears

Two ways, a cheap one for finding suspect channels and an exact one for the
days you care about:

* **`/meta`, from the catalog.** `discontinuity_days` (days the EarthScope
  catalog reports tears for), `discontinuities` (its tears in all) and
  `unordered_days` (days whose records aren't in time order). They come free
  with the build, but don't tell gaps from overlaps or say where in the day
  they are. They cover the days ingested since these columns were added;
  earlier days count as unknown, not as clean.
* **`find_time_tears`, from the records.** Fetches the chosen days' stored
  bytes (ETag-checked, like reading `trace`), reads only their record
  headers, and lists every gap and overlap with its first and last time and
  number of samples:

```python
tears = ev.find_time_tears(store, "IU/ANMO/00.BHZ", start="2025-10-02", end="2025-10-03")
tears[tears.kind == "overlap"]          # path, day, kind, start, end, samples
```

```python
inv = ev.open_inventory(store, station_metadata=False)
suspect = inv[inv.discontinuity_days > 0].path     # then look closer at those
```

Each day costs one fetch of its byte range (a whole channel-day), so ask for
the days you need. Gaps also show as NaN in the data you load
(`trace.isnull()`).

## Compatibility

Leaves written before per-day origins (a stored `time` array) read as
before: one offset for every day (0 for the oldest arrays, whose timestamps
are rounded to the second's grid). Leaves with the interim `data_start` /
`data_end` arrays read with per-day origins. Leaves with `day_bounds` (builds
between those and hour marks) are not supported: rebuild them.
`RegularTimeIndex` and `install_regular_time_index` remain available. The
codec also accepts the older `fill_value` configuration.
