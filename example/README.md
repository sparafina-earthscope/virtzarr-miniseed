# earthscope-virtual examples

A standalone `uv` project for the notebooks in this directory. The parent
library is an **editable path dependency** (`[tool.uv.sources]` in
`pyproject.toml`), so edits under `../src/earthscope_virtual/` are picked up on
the next kernel restart.

```bash
cd example
uv sync
uv run jupyter lab read_icechunk.ipynb
```


The environment ships `dask-labextension`, which adds a **Dask** tab to
JupyterLab's sidebar for the task stream, worker, and memory dashboards once a
`distributed.Client` is running.
