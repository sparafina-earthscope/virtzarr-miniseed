# virtzarr-miniseed

Virtual [Zarr](https://zarr.dev) / [Icechunk](https://icechunk.io) datasets
over EarthScope's station-day miniSEED archive in the public
[AWS Open Data bucket](https://registry.opendata.aws/earthscope-geophysical-data/).
The datasets hold byte-range references into the archive; nothing is copied.

This repository holds two separately published packages:

| Package | Audience | Contents |
| --- | --- | --- |
| [`earthscope-virtual`](packages/earthscope-virtual) | **public**: anyone reading the datasets | Zarr codecs, xarray openers with a lazy time index, the `/meta` inventory schema, `open_repository` |
| [`earthscope-virtual-build`](packages/earthscope-virtual-build) | **internal**: building and maintaining the datasets | EarthScope catalog client, ETag-pinned Icechunk ingest, StationXML refresh, the `build-icechunk` CLI |

The build package depends on the public one; the public package never imports
the build side or its dependencies (virtualizarr, httpx, obstore,
obspec-utils), which a test enforces.

## Development

The repository root is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/)
(not itself published):

```bash
uv sync                    # both packages (editable) + dev tools
uv run pytest              # both offline suites
uv run pytest -m network   # end-to-end checks against the public bucket
uv run build-icechunk --help
uv build --package earthscope-virtual          # wheels, one package at a time
uv build --package earthscope-virtual-build
```

Each suite's shared helpers live in a uniquely named module
(`ev_testing`, `evb_testing`) so both run in one pytest session.

`example/` is a separate project with notebooks; `read_icechunk.ipynb` reads a
repository using only the public package.
