"""Check the full fresh download and a subsequent restart with local HDF5 data."""

import io
from email.message import Message
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock
from urllib.response import addinfourl

import h5py
import numpy as np
import pytest


@pytest.mark.parametrize("recovers", [True, False])
def test_retry_truncated_hdf5(tmp_path, monkeypatch, recovers):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if not (scripts / "download_tng.py").is_file():
        pytest.skip("The local download script is outside version control.")
    monkeypatch.syspath_prepend(str(scripts))
    downloader = import_module("download_tng")

    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as h5:
        h5["rows"] = np.arange(100)
    good = buffer.getvalue()
    truncated = good[:-512]
    url = "https://example.org/snap.hdf5"
    path = tmp_path / "snap.hdf5"
    bodies = [truncated] * (1 if recovers else 4)
    if recovers:
        path.write_bytes(truncated)  # Repair a bad file left by an earlier run.
        bodies.append(good)
    fetch = Mock(
        side_effect=[addinfourl(io.BytesIO(body), Message(), url) for body in bodies]
    )
    sleep = Mock()
    monkeypatch.setattr(downloader, "urlopen", fetch)
    monkeypatch.setattr(downloader.time, "sleep", sleep)
    if recovers:
        downloader.download(url, path, "test-key")
        assert path.read_bytes() == good
        downloader.download(url, path, "test-key")
    else:
        with pytest.raises(downloader.InvalidHDF5Error, match=path.name):
            downloader.download(url, path, "test-key")
        assert not path.exists()
    assert fetch.call_count == len(bodies)
    assert sleep.call_count == len(bodies) - 1


@pytest.mark.parametrize(
    ("run", "chunks"), [("TNG50", 680), ("TNG100", 448), ("TNG300", 600)]
)
def test_fresh_download(tmp_path, monkeypatch, capsys, run, chunks):
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_tng.py"
    if not script.is_file():
        pytest.skip("The local download script is outside version control.")
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setenv("TNG_API_KEY", "test-key")
    dest = tmp_path / run if run == "TNG100" else tmp_path / "custom directory"
    args = [run] if run == "TNG100" else [run, "--dest", str(dest)]
    offsets_path = dest / "stellar_offsets_099.hdf5"
    offsets_buffer = io.BytesIO()
    rows = np.arange(chunks * 6).reshape(chunks, 6)
    rows[0] = 0
    with h5py.File(offsets_buffer, "w") as full:
        full["FileOffsets/SnapByType"] = rows
        full["Subhalo/SnapByType"] = rows[:2]
    data = io.BytesIO()
    with h5py.File(data, "w") as snap:
        snap.create_group("Header")
    requests = []

    class Response(io.BytesIO):
        @property
        def headers(self):
            return {"Content-Length": str(len(self.getvalue()))}

    def fetch(request, *, timeout):
        assert timeout > 0
        if (
            request.full_url
            == f"https://www.tng-project.org/api/{run}-1/snapshots/7/?format=json"
        ):
            requests.append("metadata-7")
            return Response(b'{"redshift": 10.0}')
        assert request.full_url.startswith(
            f"https://www.tng-project.org/api/{run}-1/files/"
        )
        endpoint = request.full_url.split("/files/")[1]
        requests.append(endpoint)
        return Response(
            offsets_buffer.getvalue()
            if endpoint.startswith("offsets.")
            else data.getvalue()
        )

    download_tng = import_module("download_tng")
    monkeypatch.setattr(
        "os.link",
        Mock(side_effect=PermissionError("Hard links are disabled on scratch")),
    )
    monkeypatch.setattr(
        "fcntl.lockf", Mock(side_effect=OSError("Function not implemented"))
    )
    monkeypatch.setattr(download_tng, "SCRATCH", tmp_path)
    monkeypatch.setattr(download_tng, "urlopen", fetch)
    download_tng.main(args)
    catalog_requests = [
        f"groupcat-99/?{group}={field}"
        for group, fields in download_tng.CATALOG.items()
        for field in fields
    ]
    assert requests == ["offsets.99.hdf5", *catalog_requests] + [
        f"snapshot-99.{i}.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime"
        for i in range(chunks)
    ]
    assert f"Ready: {chunks} snapshot chunks" in capsys.readouterr().out
    with h5py.File(offsets_path) as compact:
        np.testing.assert_array_equal(compact["FileStarStart"][:], rows[:, 4])
        np.testing.assert_array_equal(compact["SubhaloStarStart"][:], rows[:2, 4])
    requests.clear()
    download_tng.main(args)
    other = "TNG300" if run == "TNG100" else "TNG100"
    with pytest.raises(SystemExit, match="offsets do not match"):
        download_tng.main([other, "--dest", str(dest)])
    assert not requests

    # A second snapshot in the same folder gets independent offsets, catalogs,
    # and chunks. Both snapshots can then resume without any network requests.
    download_tng.main([*args, "--snapshot", "007"])
    catalogs_7 = [
        endpoint.replace("groupcat-99/", "groupcat-7/") for endpoint in catalog_requests
    ]
    chunk_requests = [
        f"snapshot-7.{i}.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime"
        for i in range(chunks)
    ]
    assert requests == [
        "offsets.7.hdf5",
        *catalogs_7,
        chunk_requests[0],
        "metadata-7",
        *chunk_requests[1:],
    ]
    for tag in ("007", "099"):
        assert (dest / f"stellar_offsets_{tag}.hdf5").is_file()
        assert (dest / f"catalog_{tag}" / "GroupPos.hdf5").is_file()
        assert (dest / f"snapdir_{tag}" / f"snap_{tag}.{chunks - 1}.hdf5").is_file()
    requests.clear()
    download_tng.main([*args, "--snapshot", "7"])
    download_tng.main(args)
    assert not requests
