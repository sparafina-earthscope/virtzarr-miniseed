# Changes made for the icechunk-datacube-ingestion review

Branch: `sophia-review` · Date: 2026-12-14

This document describes the changes made for the seven recommendations in
[ICECHUNK-SKILL-EVALUATION.md](ICECHUNK-SKILL-EVALUATION.md). For each one it
covers what changed, why, every judgment call made along the way (with the
alternatives and their pros and cons), and what it means for existing
repositories.

## Summary

| # | Recommendation | What was done | Commit |
|---|---|---|---|
| 1 | Codec checks sample rate and dtype | The codec raises `MseedLayoutError` instead of returning misplaced or silently cast samples | `5f20c4f` |
| 2 | Check more days during the build | New `verify` option (`first` / `ends` / `every`), default `ends`; `build-icechunk --verify` | `2f0a757` |
| 3 | Bigger round-trip test, offline (no CI) | Whole-day comparison helper; offline synthetic test; whole-day network tests | `c823df5` |
| 4 | Record overlaps | Catalog tear counts per channel in `/meta`, and `find_time_tears` for exact gaps and overlaps | `8863bd2` |
| 5 | Improve the metadata | ACDD root attributes; `trace` `long_name` / `units`; leaf coordinates from StationXML | `09571de` |
| 6 | One repository in the docs | READMEs build into one repository, and explain its constraints | not yet committed |
| 7 | Review timing-irregular days | `find_timing_changes` lists the days and hours; the half-sample caveat is documented | not yet committed |

**Tests:** before, 239 offline and 3 network tests. After, 302 offline and 10
network tests (`pytest -m network`, against the public bucket). All of them
pass, and ruff and mypy are clean on both packages.

**Behaviour changes that affect existing repositories or users** (details
under each recommendation):

- Reading a day whose records don't fit the array (wrong rate or dtype) now
  raises an error instead of returning wrong data (1).
- Builds read up to twice as many first records by default (2).
- Each commit writes three arrays per touched channel instead of two (4).
- The new `/meta` tear counts cover only days ingested from now on (4).
- The next ingest adds new root and `trace` attributes to older
  repositories; existing values are never overwritten (5).

---

## 1. The codec checks sample rate and dtype

### What changed

- [mseed.py](packages/earthscope-virtual/src/earthscope_virtual/codecs/mseed.py): before placing any
  samples, `_check_layout` works out the array's sample rate from the chunk
  length and `chunk_duration_seconds`. It raises the new `MseedLayoutError`
  if a segment's rate differs by more than 0.01%, or if its samples decode to
  a different dtype than the array's. The message names the channel and the
  time of the first record that doesn't fit.
- `MseedLayoutError` is exported from `earthscope_virtual` and
  `earthscope_virtual.codecs`.
- There are 5 new codec tests: a rate change, a change partway through a day,
  a rate inside the tolerance, a dtype change, and another channel at another
  rate mixed into the same bytes.

### Why

The codec placed each segment using the sample rate in its own record
headers, into a chunk sized for the rate the array was built with. A channel
whose rate changed after its array was laid out, e.g. from 40 to 100 Hz,
therefore decoded to truncated, misplaced samples with wrong timestamps, and
nothing reported it. An encoding change from integer to float was cast
silently to the stored dtype. This was the only issue in the evaluation where
users could get wrong numbers without knowing.

### Judgment calls

**1a. Raise an error, rather than skip the records that don't fit or warn.**

- *Alternatives:* leave the mismatched records as gaps (NaN) and log a
  warning; or decode them anyway and warn.
- *Pros of raising:* nobody can miss it. Wrong data is never returned, and
  the message says which channel and which time to look at.
- *Cons:* the whole day becomes unreadable, not just the bad records, and so
  does any dask chunk that contains it. Repositories built before this change
  that already hold such days will now fail on those days.

**1b. The rate tolerance is libmseed's 0.01%, not the build's 1e-9.**

- *Pros:* it's the same tolerance libmseed uses to join records into one
  segment, so the codec and libmseed agree on what counts as "the same rate".
  Record headers normally state exact nominal rates, so legitimate data
  passes.
- *Cons:* a header that states a rate slightly off nominal, within 0.01%,
  is accepted. Across a long continuous segment that could still drift
  against the grid, by up to 8.6 s over a full day at the limit. This is
  unlikely for real headers, but it isn't ruled out.

**1c. The dtype must match exactly.**

- *Pros:* it catches integer-to-float changes, and libmseed unpacks every
  integer encoding to int32, so there are no false alarms among integer
  encodings.
- *Cons:* if the encoding-to-dtype mapping in the build ever changes, the
  codec will reject arrays built under the old mapping. That's intended,
  but anyone changing the mapping needs to know.

**1d. No changes were needed in the reader.** `trace_dtype="float32"` /
`"float64"` are applied by xarray after decoding, so the codec always sees
the stored dtype. I checked this before adding the dtype check.

---

## 2. Check more days during the build

### What changed

- [segments.py](packages/earthscope-virtual-build/src/earthscope_virtual_build/parser/segments.py):
  `resolve_segments` takes `verify="first" | "ends" | "every"`. With `"ends"`
  it reads each channel's first and last day. If those disagree on rate or
  dtype, or either read fails, it reads every remaining day of that channel.
- `resolve_manifest`, `BuildConfig.verify` and a new
  `build-icechunk --verify` flag pass the option through.
  `verify_every_day=True` still works, and means `"every"`.
- There are new segment tests (every mode, a change in the middle of a
  window, a change that reverts, an unreadable first day, an invalid mode),
  builder tests (a 20 → 40 Hz change within a month batch) and a CLI test.

### Why

Each channel's rate and dtype came from reading its **earliest** day only.
Every later day in the window inherited them, and the bulk builder always
used that default over station-month batches. A change partway through a
month was therefore written onto the wrong grid. Recommendation 1 catches
this when the data is read; this change catches it before bad references are
written.

### Judgment calls

**2a. The default is `"ends"`, rather than `"every"` or the old `"first"`.**

- *Pros:* it catches every change that lasts to the end of a batch, the
  common case (a new sensor or a reconfiguration), for at most twice the
  reads of `"first"`.
- *Cons:* it misses a change that is undone within one batch. Such days are
  still written, but recommendation 1 makes them fail on read rather than
  return wrong data. `"every"` closes the gap, at one read per channel-day.

**2b. When the two ends disagree, every day of that channel is read.**

- *Alternatives:* skip the whole channel for that batch, or binary-search
  for the day of the change.
- *Pros:* each day is placed or skipped on its own properties, so the days
  before the change are kept. It's simple and easy to test.
- *Cons:* it adds a second round of reads for that batch, which is slower.
  A binary search would read fewer days, but would assume the change is a
  single step.

**2c. The library default changed too, not only the builder's.**

- *Pros:* one consistent default everywhere, and direct `resolve_manifest`
  users get the safer behaviour as well.
- *Cons:* it's a behaviour change for library users, with more reads. The
  old behaviour is still available as `verify="first"`.

**2d. A failed first-day read no longer skips the whole channel.** Before,
an unreadable earliest day skipped every day of that channel in the window.
Now the channel escalates to reading every day, so only the unreadable day
is skipped. That keeps more data, but it changes what gets reported as
skipped.

---

## 3. Bigger round-trip test, without CI

### What changed

- [evb_testing.py](packages/earthscope-virtual-build/tests/evb_testing.py):
  `assert_day_matches_source` compares a whole stored channel-day with the
  source bytes. It checks that every source sample sits in the slot whose
  timestamp is nearest its own time (within a tolerance) and holds its value;
  that slots hit by overlapping records hold one of the overlapping samples;
  and that every other slot is a gap.
- [test_round_trip.py](packages/earthscope-virtual-build/tests/test_round_trip.py)
  (offline): one synthetic station over six days that cross a month boundary,
  built with the real bulk builder, so the second batch appends to the first.
  It has four channels: 100 Hz, 40 Hz with a 19.538 ms offset, 1 Hz over whole
  days, and float32. The 40 Hz channel gets a clean day, a gap, an overlap, a
  restart at a new timing, a missing day and another clean day. One test
  passes deliberately wrong inputs to prove the comparison catches bad data.
- [test_live.py](packages/earthscope-virtual-build/tests/test_live.py) (network): whole-day
  comparisons for five IU.ANMO channels from 0.1 to 100 Hz.

### Why

The existing round-trip test checked one record of one channel, and only
over the network. Step 7 of the skill asks for the built store to be
validated against the original files.

### Judgment calls

**3a. No CI configuration, as you asked.** The offline tests run with
`uv run pytest`, and the network tests with `uv run pytest -m network`.

- *Pros:* no infrastructure to maintain, and the offline test runs with the
  rest of the suite in about a second.
- *Cons:* nothing runs the tests automatically, so regressions are only
  caught when someone runs them.

**3b. The source is decoded record by record (`MS3Record`) rather than
through the codec's single `MS3TraceList` call.**

- *Pros:* the comparison doesn't share the merge-and-place code it's
  checking.
- *Cons:* both paths still use libmseed underneath, so a libmseed decoding
  bug would affect both and go unnoticed.

**3c. Samples are matched by nearest timestamp, and each day's first and
last slot are left out.** Which day's chunk holds a sample at midnight, or
spill-over from a neighbouring day, is a rounding choice. Without the
exclusion the test would fail on correct data. *Cons:* two slots per day go
unchecked.

**3d. Synthetic data offline, real data online.** Synthetic data can cover
every case deliberately and runs without a network, but it can't capture
every quirk of real data; the five network tests cover that.

**3e. Tolerances.** Synthetic regular days must be exact (0 ns). Real
regular days may be off by the library's own clock-jitter tolerance, at most
100 µs. Days with a timing change may be off by up to half a sample.

**3f. Finding: the first sample after a restart can be labelled up to half
a sample early.** In the restart test, the new timing sits 12.462 ms from
the old grid, almost half of the 25 ms sample period. The first new-timing
sample of the next hour (06:00:00.007) rounds into the previous hour's last
slot, labelled 12.462 ms early, while every later sample in that hour is
exact. That's within the documented "up to half a sample" rounding, so the
test was made exact from one sample into the hour, with a comment
explaining why. The code wasn't changed; see 7c.

---

## 4. Record overlaps

### What changed

**Part A: the catalog's counts in `/meta`.**

- The catalog's `discontinuity_count` and `time_ordered_records`, which were
  ignored before, are now parsed into each manifest entry
  ([catalog.py](packages/earthscope-virtual-build/src/earthscope_virtual_build/parser/catalog.py)).
- They're stored per channel-day in a new leaf array, `day_catalog` (day × 2,
  int32, −1 meaning unknown), written next to `day_times`
  ([icechunk.py](packages/earthscope-virtual-build/src/earthscope_virtual_build/processing/icechunk.py)).
- `/meta` gets three new columns: `discontinuity_days`, `discontinuities` and
  `unordered_days`. They're recounted from the whole array on every ingest.
- The openers hide `day_catalog`, as they hide `day_times`.

**Part B: `find_time_tears`.**

- `earthscope_virtual.find_time_tears(store, path, start, end)`
  ([tears.py](packages/earthscope-virtual/src/earthscope_virtual/reader/tears.py)) fetches the
  chosen days' stored bytes (ETag-checked), reads only the record headers,
  and returns one row per gap or overlap, with its first and last time and
  its number of samples.

### Why

Where records overlap, the codec maps both to the same slots and the one
decoded later wins. Nothing recorded that this had happened, and overlaps,
unlike gaps, can't be seen in the data: an overlapped slot holds a
valid-looking sample.

### Judgment calls

**4a. Both parts (your decision).** Exact counts at build time weren't an
option: they would mean reading every record header, which in practice
means downloading the whole archive. The options were catalog counts only,
the read-time function only, both, or exact counts at build. You chose both.

- *Pros:* cheap `/meta` columns for finding suspect channels, and exact
  detail for the days you choose. `find_time_tears` also checks the catalog,
  because it reads the records themselves.
- *Cons:* more code to maintain (one reader module, `tears.py`, about 140 lines), and
  a larger public API.

**4b. Per-day values are stored in a new array, rather than only per-channel
totals.**

- *Alternatives:* add up the counts in `/meta` directly, or widen `day_times`.
- *Pros:* re-ingesting a day, which the daily update job does for late data,
  replaces that day's values instead of adding to them. The same approach
  already keeps `timing_irregular_days` correct.
- *Cons:* each commit now writes **three** arrays per touched channel
  instead of two, so one more manifest is rewritten per channel. Adding to
  `/meta` directly would double-count on re-ingest. Widening `day_times`
  would break existing leaves, whose shape can only grow along `day`.

**4c. What `discontinuity_count` means is an assumption.** I took it to count
gaps and overlaps together. The saved IU.ANMO catalog reports 0 everywhere,
so I couldn't confirm it against data that has tears. The test archive copies
the assumption: it counts tears between consecutive records.

- *Pros:* it's the most plausible reading. The network test does show that
  the catalog and `find_time_tears` agree on real data with no tears.
- *Cons:* if the catalog defines it differently (counting only gaps, or
  counting per item), the `/meta` columns mean something different from what
  the docs say. **Worth confirming with the catalog's owners.**

**4d. Edge rules.** When one channel's records span several catalog items,
their counts are added up, and time-ordered means all items are in order.
If any item lacks a value, the day is unknown (−1), not zero. Days ingested
before this change count as unknown, not clean.

**4e. `day_catalog` layout.** It uses 256-day chunks (2 KB), stored inside
the manifest, and is hidden from the opened datasets. *Pros:* the cost per
commit stays small, and the datasets look the same as before. *Cons:* to
see the values per day you have to open it with zarr.

**4f. How `find_time_tears` defines a tear.** A run of samples starting more
than half a sample from where the previous one ended. That's when the codec
stops treating records as continuous, so tears match what the codec does.
Tears are reported for the day whose chunk holds their start. Gaps before a
day's first sample or after its last aren't reported, because `day_times`
already holds those times. *Cons:* each checked day fetches the whole
channel-day's bytes, so the function is meant for chosen days, not whole
archives.

---

## 5. Improve the metadata

### What changed

- `trace` gets `long_name` ("NET.STA.LOC.CHA samples") and, on integer
  traces only, `units: "counts"`.
- Root attributes follow ACDD-1.3: `Conventions`, `title` and `summary`,
  alongside the existing `source`, `layout` and `inventory`.
- `refresh_metadata` writes `latitude`, `longitude` and `elevation` from
  StationXML onto each leaf group, with `station_metadata_as_of`. Leaves
  whose coordinates haven't changed are not rewritten.
- The next ingest adds missing root and `trace` attributes to older
  repositories, for the channels it touches, and never overwrites existing
  values.

### Why

The skill asks for appropriate metadata, such as CF or GeoZarr. Before this
change, a leaf on its own didn't say what its numbers were or where its
station was, and the root carried no standard discovery fields.

### Judgment calls

**5a. ACDD-1.3, not CF.**

- *Alternatives:* `Conventions: "CF-1.x"`, or CF Discrete Sampling Geometry
  (`featureType: timeSeries`, with coordinate variables).
- *Pros:* ACDD covers dataset-level discovery fields (title, summary,
  source), which the root genuinely provides, so the claim is accurate.
- *Cons:* tools that look specifically for CF won't treat the data as CF.
  Claiming CF would be wrong anyway, because CF expects stored coordinate
  variables and this layout deliberately stores no `time` array.

**5b. `units: "counts"` only on integer traces.**

- *Pros:* integer encodings really are raw digitizer counts.
- *Cons:* float channels, such as pressure or temperature, have no units at
  all. They may already be in physical units, which only the channel's
  response says, and a guess could mislead.

**5c. Coordinates are written by the StationXML refresh, not by ingest.**

- *Pros:* it keeps the existing rule that ingest writes no station metadata,
  and it reuses the refresh's existing request for each station.
- *Cons:* a repository that has never been refreshed has no coordinates on
  its leaves.

**5d. Coordinates on leaves can go stale.** The design so far keeps station
metadata only in `/meta`, and readers fetch live values, so revisions show
up without a rebuild. Values on leaves fall behind until the next refresh,
so the docs present them as discovery fields only: use `fdsnws-station` for
processing. *Pros:* a leaf opened on its own says where it is. *Cons:* a
second copy of the metadata that can disagree with the live service.

**5e. `station_metadata_as_of` means "when these values were recorded", not
"when they were last checked".** A refresh that finds the same coordinates
leaves the leaf untouched. *Pros:* it avoids rewriting tens of thousands of
leaves on every refresh. *Cons:* the name could be read as "last checked";
the docs say otherwise, and `/meta`'s `metadata_as_of` records the last
check.

**5f. Older repositories get missing attributes filled in, never
overwritten.** I checked this explicitly, because appending alone didn't add
the new `trace` attributes to older leaves. *Pros:* existing repositories
improve without a rebuild, and nothing set by hand is lost. *Cons:* only the
channels an ingest touches are updated, so leaves that never get new data
keep the old attributes.

**5g. Not done:** `standard_name` (CF has none for raw counts), and
latitude/longitude as coordinate variables (that would mean three more
arrays per leaf).

---

## 6. One repository in the docs

### What changed

- [earthscope-virtual-build README](packages/earthscope-virtual-build/README.md): every
  build example writes to one `earthscope.icechunk` repository, growing it
  network by network and keeping it current. A new section, "One
  repository", shows how to select a group or inventory paths when reading,
  and explains the constraints.
- [earthscope-virtual README](packages/earthscope-virtual/README.md): the quickstart opens
  `earthscope.icechunk`.

### Why

The skill prefers one store holding many groups over many stores. The docs
built one repository per network or per station (`iu.icechunk`,
`iu-anmo.icechunk`).

### Judgment calls

**6a. Docs only, nothing enforced in code.** Nothing stops anyone from
building several repositories, and sometimes that's right (6d). *Cons:* it
relies on people reading the docs.

**6b. The constraints are written down, not hidden.** One repository means:
- *Builds take turns:* there's one writer per branch, and every commit
  rewrites `/meta`, so builds of different prefixes can't run at the same
  time. Separate repositories could be built in parallel.
- *Oldest first, per channel:* a channel's array starts at the first day
  written for it, and earlier days are skipped. A network's history must be
  built before it's kept current, and earlier years can't be backfilled
  later without a rebuild.

These are real costs of one repository. In return you get one inventory to
search, one place to keep current, and one history of commits and object
versions.

**6c. The notebooks were left alone.** Both example notebooks point at an
existing test repository (`iu-anmo-v8.icechunk`), and renaming it in the
notebooks would break them.

**6d. Separate repositories are still recommended for** test builds, other
archives, and layout changes that need a rebuild: build the new repository
next to the old one, then switch readers.

---

## 7. Review timing-irregular days

### What changed

- `earthscope_virtual.find_timing_changes(store, path, start, end)`
  ([timing.py](packages/earthscope-virtual/src/earthscope_virtual/reader/timing.py)) lists the
  days whose timing changed, the hour from which timestamps follow the new
  timing, and how far that hour sits from the day's grid. It reads only
  `day_times`; no samples are read.
- Both READMEs explain that timing-irregular days are worth a look but are
  not errors, and describe the half-sample edge case from 3f.
- Tests: the offline restart cases at 40 Hz and 1 Hz, a check that the
  reported shift equals the one the opened `time` coordinate uses, and a
  network check that agrees with the catalog's first and last times.

### Why

After recommendations 1 and 2, timing-irregular days are no longer how
sample-rate or encoding changes show up. What was left was to make these
days easy to find (`/meta` only had a count per channel) and to document
what the timestamps do around them.

### Judgment calls

**7a. How I read this recommendation.** "Treat these days as worth a second
look" became: give users a way to list the days and hours, and document the
behaviour. *Alternative:* add more warnings to the build. *Cons of my
reading:* nothing in the build changes, so someone still has to look.

**7b. Built only from `day_times`, reusing the time index's own
helpers.**

- *Pros:* free (one small array per leaf), and it agrees with the
  timestamps by construction; a test checks this.
- *Cons:* it imports private helpers from the reader (`_hour_origins`,
  `_day_times`), so a refactor of the time index has to keep them in step.
  The resolution is one hour: a change after a day's last hour mark is
  reported with no hour.

**7c. The half-sample label offset is documented, not fixed.** Fixing it
would mean changing how the codec rounds, or how the time index places hour
origins, near the half-sample boundary. That's a timing change in the
codec, with its own compatibility risks for existing repositories, to move
one sample per restart by under half a sample. *Cons:* the edge case remains,
though it is now described where users will read about it.

---

## Notes on how the work was done

- **Environment:** `uv` wasn't installed, so it was installed into a
  temporary folder, and the project's `.venv` was created from `uv.lock`
  (`.venv` is gitignored). The test runs used the locked package versions.
- **Repository:** the folder was turned into a git repository during the
  session (one commit, "new branch", on `main`). `sophia-review` branches
  from it, and there is **no remote**, so its history isn't connected to the
  original GitHub repository. To open a pull request upstream, apply these
  commits to a clone of that repository.
- **Not verified:** the catalog's definition of `discontinuity_count` (4c);
  behaviour at full archive scale (only unit, synthetic and single-station
  network tests were run); and the extra commit cost in practice (4b).

## Suggested follow-ups

1. Confirm the meaning of `discontinuity_count` with the catalog's owners.
2. Measure commit times with the third array on a large build.
3. Decide whether reads of existing repositories should get a migration
   note, since days that don't fit their array now raise `MseedLayoutError`.
4. Consider adding the tests to CI once there is a remote.
