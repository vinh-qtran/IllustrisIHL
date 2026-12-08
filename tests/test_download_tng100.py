"""Check the full fresh download and a subsequent restart with local HDF5 data."""

import io
import runpy
from pathlib import Path

import h5py
import numpy as np
import pytest


def test_fresh_download(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_tng100.py"
    if not script.is_file():
        pytest.skip("The local download script is outside version control.")
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "DEST", tmp_path)
    monkeypatch.setenv("TNG_API_KEY", "test-key")
    offsets_path = tmp_path / "stellar_offsets_099.hdf5"
    offsets_buffer = io.BytesIO()
    rows = np.arange(448 * 6).reshape(448, 6)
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
        endpoint = request.full_url.split("/files/")[1]
        requests.append(endpoint)
        return Response(
            offsets_buffer.getvalue()
            if endpoint == "offsets.99.hdf5"
            else data.getvalue()
        )

    monkeypatch.setitem(main.__globals__, "urlopen", fetch)
    main()
    catalog_requests = [
        f"groupcat-99/?{group}={field}"
        for group, fields in main.__globals__["CATALOG"].items()
        for field in fields
    ]
    assert requests == ["offsets.99.hdf5", *catalog_requests] + [
        f"snapshot-99.{i}.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime"
        for i in range(448)
    ]
    assert "Ready: 448 snapshot chunks" in capsys.readouterr().out
    with h5py.File(offsets_path) as compact:
        np.testing.assert_array_equal(compact["FileStarStart"][:], rows[:, 4])
        np.testing.assert_array_equal(compact["SubhaloStarStart"][:], rows[:2, 4])
    requests.clear()
    main()
    assert not requests
