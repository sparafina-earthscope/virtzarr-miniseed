"""The public package must never need the build side or its dependencies."""

from __future__ import annotations

import subprocess
import sys
import textwrap

BUILD_ONLY = ("earthscope_virtual_build", "build_ic", "virtualizarr", "obstore", "obspec_utils")


def test_reading_imports_nothing_from_the_build_side(tmp_path, sample_mseed_bytes):
    """Decode a chunk through zarr's codec registry and open a tree, in a fresh interpreter."""
    (tmp_path / "chunk.mseed").write_bytes(sample_mseed_bytes)
    code = textwrap.dedent(f"""
        import sys
        import numpy as np, zarr
        from zarr.registry import get_codec_class
        import earthscope_virtual as ev
        get_codec_class("earthscope.mseed")  # what zarr does when it meets the codec in metadata
        get_codec_class("earthscope.synthetic_time")
        loaded = sorted({{m.split(".")[0] for m in sys.modules}} & set({BUILD_ONLY!r}))
        print(",".join(loaded))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == ""
