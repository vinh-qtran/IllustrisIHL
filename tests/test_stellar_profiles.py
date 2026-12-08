"""Compare the file-based census to a direct sum with known stellar owners."""

from itertools import pairwise

import h5py
import numpy as np
import pytest
from astropy.table import Table

from illustrisihl.stellar_profiles import (
    APERTURES,
    _halo_environment,
    main,
    measure_profiles,
)


def test_download_layout_and_aperture_census(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog_099"
    catalog.mkdir()
    # Subhalo 1 is empty. Subhalo 0 spans two nonempty files; some rows are gaps.
    lengths = np.zeros((4, 6), dtype=int)
    lengths[:, 4] = [4, 0, 3, 2]
    fields = {
        "Group_M_Mean200": [50, 60, 50, 49],
        "Group_R_Mean200": [20, 5, 20, 3],
        "GroupPos": [[0, 0, 0], [22, 0, 0], [0, 0, 0], [10, 0, 0]],
        "GroupFirstSub": [0, 3, -1, 1],
        "GroupVel": np.zeros((4, 3)),
        "SubhaloGrNr": [0, 3, 0, 1],
        "SubhaloPos": [[0, 0, 0], [10, 0, 0], [8, 0, 0], [22, 0, 0]],
        "SubhaloLenType": lengths,
    }
    for name, values in fields.items():
        with h5py.File(catalog / f"{name}.hdf5", "w") as out:
            if name == "SubhaloLenType":
                out[f"Subhalo/{name}"] = values
            else:
                out[name] = values
    boundaries = [0, 3, 3, 9, 14]
    with h5py.File(tmp_path / "stellar_offsets_099.hdf5", "w") as out:
        out["FileStarStart"] = boundaries[:-1]
        out["SubhaloStarStart"] = [1, 5, 6, 9]

    x = np.array([40, 0, 99, 2, 21, 4, 8, 20, 21, 19, 22, 0.5, 0.25, 99])
    mass = np.array([1, 101, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37])
    formation = np.ones(len(x))
    formation[[1, 12]] = [0, -1]
    owner = np.array([-1, 0, 0, 0, 0, -1, 2, 2, 2, 3, 3, -1, -1, -1])
    snapdir = tmp_path / "snapdir_099"
    snapdir.mkdir()
    for chunk, (low, high) in enumerate(pairwise(boundaries)):
        with h5py.File(snapdir / f"snap_099.{chunk}.hdf5", "w") as out:
            attrs = out.create_group("Header").attrs
            attrs["HubbleParam"], attrs["BoxSize"] = 0.5, 100.0
            attrs["NumPart_ThisFile"] = [0, 0, 0, 0, high - low, 0]
            if high > low:
                pos = np.zeros((high - low, 3))
                pos[:, 0] = x[low:high]
                out["PartType4/Coordinates"] = pos
                out["PartType4/GFM_StellarFormationTime"] = formation[low:high]
                out["PartType4/Masses"] = mass[low:high]

    result = measure_profiles(tmp_path, block_size=2)
    np.testing.assert_array_equal(result["group_id"], np.repeat([0, 1, 2], 5))
    np.testing.assert_array_equal(result["q"], np.tile(APERTURES, 3))
    for row in result:
        host = row["group_id"]
        dx = np.abs(x - fields["GroupPos"][host][0])
        inside = (
            np.minimum(dx, 100 - dx) <= row["q"] * fields["Group_R_Mean200"][host]
        ) & (formation > 0)
        central = (owner == fields["GroupFirstSub"][host]) & (owner >= 0)
        own_sat = (owner == 2) & (host == 0)
        other = (owner >= 0) & ~central
        for col, mask in (
            ("Tq", inside),
            ("Cq", inside & central),
            ("Sq", inside & (owner >= 0) & ~central),
            ("Uq", inside & (owner < 0)),
            ("Sq_own", inside & own_sat),
            ("Sq_external", inside & other & ~own_sat),
        ):
            assert row[f"{col}_Msun"] == mass[mask].sum() * 2e10
        if host == 2:
            assert row["central_inside_other_r200m"] == -1

    monkeypatch.setattr("sys.argv", ["stellar_profiles", str(tmp_path)])
    main()
    result_from_csv = Table.read(
        tmp_path / "stellar_profiles_099.csv", format="ascii.csv"
    )
    np.testing.assert_array_equal(result_from_csv.as_array(), result.as_array())
    with pytest.raises(SystemExit, match="2"):
        main()

    # An interrupted download must never silently reduce the total.
    (snapdir / "snap_099.3.hdf5").unlink()
    with pytest.raises(FileNotFoundError):
        measure_profiles(tmp_path)


def test_containment_and_approaching_halos():
    # Target 0 is centered at 97; its central is at 0 in the periodic box.
    # Two smaller neighbors contain its central, neither is a target.
    pos = np.zeros((5, 3))
    pos[:, 0] = [97, 4, 99, 90, 40]
    radius = np.array([6.0, 4.0, 1.0, 3.0, 2.0])
    mass = np.array([10.0, 4.0, 1.0, 9.0, 12.0])
    vel = np.zeros_like(pos)
    vel[:, 0] = [0, -2, 0, -3, 0]
    subpos = pos.copy()
    subpos[0, 0] = 0
    targets = np.array([0, 4])
    args = (targets, mass, radius, pos, vel, targets, subpos, 100.0)
    info = _halo_environment(*args)
    np.testing.assert_array_equal(info["central_inside_other_r200m"], [1, 0])
    np.testing.assert_array_equal(info["containing_group_id"], [1, -1])
    np.testing.assert_array_equal(info["major_infall_candidate"], [1, 0])
    np.testing.assert_array_equal(info["infall_partner_id"], [1, -1])
    np.testing.assert_allclose(info["infall_mass_ratio"], [0.4, 0])
    # Mild peculiar infall is outweighed by Hubble expansion.
    vel[1, 0] = -0.6
    info = _halo_environment(*args)
    assert info["infall_partner_id"][0] == -1
    assert info["central_inside_other_r200m"][0] == 1
