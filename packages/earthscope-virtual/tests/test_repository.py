"""open_repository: reading virtual chunks from an Icechunk repository, without the build package."""

from __future__ import annotations

import icechunk as ic
import numpy as np
import pytest
import zarr

from earthscope_virtual import open_lazy_datatree, open_repository
from earthscope_virtual.codecs import MseedCodec
from earthscope_virtual.conventions import LEAF_DT_ATTR, LEAF_T0_ATTR

from ev_testing import INT32_FILL, synth_mseed

SOURCE = "FDSN:XX_AAA_00_L_H_Z"
DAY0_NS = int(np.datetime64("2024-10-01", "ns").astype("int64"))


@pytest.fixture
def repo_path(tmp_path):
    """A repository whose trace chunk is a virtual reference into a local miniSEED file."""
    archive = tmp_path / "archive"
    archive.mkdir()
    raw = synth_mseed(np.arange(600, dtype=np.int32), sourceid=SOURCE, samprate=1.0,
                      starttime_str="2024-10-01T01:00:00Z")
    padding = b"\0" * 512  # the channel's bytes start mid-object
    (archive / "AAA.XX.2024.275").write_bytes(padding + raw)

    prefix = f"file://{archive}/"
    config = ic.RepositoryConfig.default()
    config.set_virtual_chunk_container(ic.VirtualChunkContainer(prefix, ic.local_filesystem_store(str(archive))))
    path = tmp_path / "repo"
    repo = ic.Repository.create(
        ic.local_filesystem_storage(str(path)),
        config=config,
        authorize_virtual_chunk_access={prefix: ic.Credentials.LocalFileSystemAccess()},
    )
    session = repo.writable_session("main")
    leaf = zarr.open_group(session.store, mode="w").require_group("XX/AAA/00.LHZ")
    leaf.attrs.update({LEAF_T0_ATTR: DAY0_NS, LEAF_DT_ATTR: 10**9})
    leaf.create_array("trace", shape=(86_400,), chunks=(86_400,), dtype="int32", fill_value=INT32_FILL,
                      serializer=MseedCodec(source_id=SOURCE), compressors=None, dimension_names=["time"],
                      attributes={"_FillValue": INT32_FILL})
    session.store.set_virtual_ref("XX/AAA/00.LHZ/trace/c/0", f"{prefix}AAA.XX.2024.275", offset=512,
                                  length=len(raw))
    session.commit("one virtual chunk")
    return path


def test_open_repository_authorizes_recorded_locations(repo_path):
    repo = open_repository(ic.local_filesystem_storage(str(repo_path)))
    trace = open_lazy_datatree(repo.readonly_session("main").store)["XX/AAA/00.LHZ"]["trace"]
    np.testing.assert_array_equal(trace.sel(time=slice("2024-10-01T01:00:00", "2024-10-01T01:09:59")).values,
                                  np.arange(600))


def test_plain_open_is_refused_without_authorization(repo_path):
    repo = ic.Repository.open(ic.local_filesystem_storage(str(repo_path)))
    array = zarr.open_array(repo.readonly_session("main").store, path="XX/AAA/00.LHZ/trace", mode="r")
    with pytest.raises(Exception, match="virtual chunk"):
        array[:10]


def test_credentials_override(repo_path, monkeypatch):
    seen = {}
    real_open = ic.Repository.open

    def spy(storage, **kwargs):
        seen.update(kwargs["authorize_virtual_chunk_access"])
        return real_open(storage, **kwargs)

    monkeypatch.setattr(ic.Repository, "open", spy)
    storage = ic.local_filesystem_storage(str(repo_path))
    prefix = next(iter(ic.Repository.fetch_config(storage).virtual_chunk_containers))
    override = ic.Credentials.LocalFileSystemAccess()
    open_repository(storage, credentials={prefix: override, "s3://other/": None})
    assert seen == {prefix: override}  # replaced, and None entries dropped


def test_default_credentials():
    from earthscope_virtual.repository import default_credentials

    assert isinstance(default_credentials("s3://earthscope-geophysical-data/"), ic.Credentials.S3)
    assert default_credentials("gs://bucket/") is None


def test_reads_retry_failed_requests(repo_path):
    """Readers retry even if the repository recorded a single try (as local-disk repositories do)."""
    storage = ic.local_filesystem_storage(str(repo_path))
    assert ic.Repository.fetch_config(storage).storage.retries.max_tries == 1
    retries = open_repository(storage).config.storage.retries
    assert (retries.max_tries, retries.initial_backoff_ms, retries.max_backoff_ms) == (6, 100, 5000)
    custom = ic.RepositoryConfig.default()
    custom.storage = ic.StorageSettings(retries=ic.StorageRetriesSettings(max_tries=2))
    assert open_repository(storage, config=custom).config.storage.retries.max_tries == 2
