# Evaluation against the icechunk-datacube-ingestion skill

Date: 2026-12-14

**Summary.** The design is strong and meets most of the skill's goals. It
departs from the skill's prescribed workflow in places where that workflow
doesn't fit miniSEED. The one real problem: by default, the bulk builder can
store wrong data for some channel-days without any warning (see
[The main problem](#the-main-problem-unchecked-days-can-store-wrong-data)).

## Where this repo sits in the skill

The skill doesn't support miniSEED. For formats like this it says to look for
a third-party VirtualiZarr parser or "develop a new software package". This
repo is that package: a custom parser, a custom Zarr codec
(`earthscope.mseed`) and a custom reader, built on VirtualiZarr and Icechunk.
So the question is whether the result meets the skill's goals, not whether it
followed the skill's steps.

## The skill's six goals

| Goal | Verdict | Notes |
|---|---|---|
| **Single store, multiple groups** | ✅ Mostly | One repo, organised as `/<network>/<station>/<location>.<channel>` plus `/meta`. But the README examples build one repo per network or per station (`iu.icechunk`, `iu-anmo.icechunk`). The skill prefers one store holding many groups, so the docs should recommend one repo and filter by group. |
| **Simple datacube** | ⚠️ Not a datacube, for good reason | Each channel is its own 1-D `trace(time)` array, with its own sample rate and sub-sample timing offset. A shared datacube would mean resampling, and dimensions of different lengths are one of the skill's own hard blockers. A tree of 1-D arrays is the right model; it just isn't the cube the skill expects. |
| **Correct data values** | ⚠️ Mostly right, but tested thinly and has one hole | The codec is checked against pymseed. The live round-trip test ([test_live.py:36](packages/earthscope-virtual-build/tests/test_live.py#L36)) checks only one record of one channel, and only runs on request (`-m network`). |
| **Appropriate metadata (CF/GeoZarr)** | ⚠️ Weak | There is no stored `time` coordinate. Arrays have no `units` (e.g. `"counts"`) or `long_name`. The root has no `Conventions` attribute, and leaves don't carry lat/lon. Readers using only CF tools or plain `xr.open_zarr` get no timestamps. This is a deliberate trade-off and it's documented, but it makes the data hard to use without this package. |
| **Contains all requested data** | ✅ | Unindexed objects, ETag mismatches, catalog version mismatches and skipped days are all reported, and the build writes a JSON report. |
| **Efficient to open and access** | ✅ Strong | Manifests are split every 365 days, small chunks are stored inline, and commits fetch manifests concurrently. `ChunkedTimeIndex` makes time lookups cost 8 bytes per hour, and leaves open in parallel. Each chunk is one channel-day, which matches the source objects. |

## The skill's seven steps

- **Steps 1–3 (requirements, Arraylake bucket config, scanning the bucket):**
  the Arraylake parts don't apply, since the repo uses plain Icechunk on S3 with
  anonymous reads, which is fine. Scanning the bucket is covered by
  [listing.py](packages/earthscope-virtual-build/src/build_ic/listing.py) and
  `build-icechunk --dry-run`.
- **Step 4 (plan the concatenation):** done well. The code appends along
  `time` with one chunk per UTC day.
- **Step 5 (check assumptions, e.g. with `pandera.xarray`):** pandera isn't
  used. Checks are done in other ways: catalog version matching, ETag pinning
  and a first-record read per channel. This is the weakest step (next
  section).
- **Step 6 (small subset first, then scale):** covered by the `--station` /
  `--start` / `--end` filters, resumable checkpoints and rate-limited catalog
  requests.
- **Step 7 (compare against a direct read of the source):** only partly done
  (see the table above).
- **Progress tracking:** there is no `INGESTION-PROGRESS.md`. The build report
  and the checkpoints in commit metadata do the same job.

## The main problem: unchecked days can store wrong data

When `verify_every_day=False`, each channel's sample rate and dtype are read
from its **earliest day only**. Every later day in the batch just inherits
them
([segments.py:192](packages/earthscope-virtual-build/src/earthscope_virtual_build/parser/segments.py#L192)).
The bulk builder always uses that default
([builder.py:231](packages/earthscope-virtual-build/src/build_ic/builder.py#L231)),
and each batch spans a station-month.

So if a channel's sample rate or encoding changes partway through a month
(e.g. 40 → 100 Hz), `group_channels` never notices. The codec then places
samples using the rate in each record's own header
([mseed.py:210](packages/earthscope-virtual/src/earthscope_virtual/codecs/mseed.py#L210))
into a chunk sized for the old rate. The result is truncated or misplaced
samples with wrong timestamps, and no error. An encoding change (int → float)
would also be cast silently to the stored dtype.

Recommendations 1 and 2 below fix this.

## Recommendations, in order of importance and impact

Importance means the risk of wrong data; impact means how much each change
improves the result. Items 1–3 deal with whether the data is correct and
should come first. Items 4–6 improve how usable and clear it is.

1. **Make the codec check sample rate and dtype.** It can work out the
   expected rate from the chunk shape and `chunk_duration_seconds`. If a
   segment's `samprate` doesn't match, or the decoded dtype differs, it should
   raise an error rather than place the samples. This is the only item where
   users can get wrong numbers without knowing. It is a small, contained
   change in one function
   ([mseed.py](packages/earthscope-virtual/src/earthscope_virtual/codecs/mseed.py)),
   and once it's in, bad chunks fail loudly when read instead of returning
   wrong values.
2. **Check more days during the build.** Use `verify_every_day=True` in the
   bulk builder, or at least check the first and last day of each batch.
   Item 1 catches the problem when data is read; this catches it before bad
   references are written, so the repository never holds them. It costs extra
   range reads, which is why checking the first and last day is the cheaper
   middle ground.
3. **Make the round-trip test bigger and run a version offline in CI.**
   Compare whole channel-days for several channels and sample rates, including
   a day with a gap, a day with an overlap and a timing-irregular day. Check
   the timestamps too, against `MS3TraceList` segment start times. Run a
   smaller version offline in CI using the sample `.mseed` file. Today one
   record of one channel is checked, and only on request. A test like this
   would have found the problem above, and it guards against the timing code
   changing behaviour later.
4. **Record overlaps.** Where records overlap, the one decoded later wins
   ([earthscope-virtual README](packages/earthscope-virtual/README.md)) and
   nothing records that a choice was made. Values stay valid but which ones
   are kept is arbitrary. A per-channel count in `/meta` tells users where to
   look.
5. **Improve the metadata.** Add `units: "counts"` and a `long_name` to
   `trace`, a `Conventions` attribute at the root, and lat/lon/elevation as
   leaf attributes. Nothing is wrong today; this makes the data easier to find
   and use with tools other than this package, without breaking the custom
   openers.
6. **Recommend one repository in the README.** Change the README examples so
   they build into one repository and select networks or stations by group,
   instead of one repository per network or station. This is a docs-only
   change that keeps users from splitting data across repositories, as the
   skill advises. It's easy, but little depends on it.
7. **Review timing-irregular days.** Treat days flagged in `timing_irregular`
   as worth a second look. This is the least important item: it is only a
   partial signal for the problem above, and items 1 and 2 cover that problem
   fully.
