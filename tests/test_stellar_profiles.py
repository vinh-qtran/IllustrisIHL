"""Compare the file-based census to a direct sum with known stellar owners."""

from itertools import pairwise
from unittest.mock import Mock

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


@pytest.mark.parametrize(
    ("box", "has_box_header", "snapshot", "chunks", "min_mass"),
    [
        (75_000.0, True, 99, 448, 1e11),
        (100.0, True, 50, 4, 1e11),
        (205_000.0, False, 50, 600, 1e12),
        (35_000.0, False, 50, 680, 1e10),
    ],
)
def test_download_layout_and_aperture_census(
    tmp_path, monkeypatch, box, has_box_header, snapshot, chunks, min_mass
):
    tag = f"{snapshot:03d}"
    catalog = tmp_path / f"catalog_{tag}"
    catalog.mkdir()
    # Subhalo 1 is empty. Subhalo 0 spans two nonempty files; some rows are gaps.
    lengths = np.zeros((4, 6), dtype=int)
    lengths[:, 4] = [4, 0, 3, 2]
    fields = {
        "Group_M_Mean200": np.array([1, 12, 1, 0.98]) * min_mass / 2e10,
        "Group_R_Mean200": [20, 5, 20, 3],
        "GroupPos": [[0, 0, 0], [22, 0, 0], [0, 0, 0], [10, 0, 0]],
        "GroupFirstSub": [0, 3, -1, 1],
        "GroupVel": np.zeros((4, 3)),
        "SubhaloGrNr": [0, 3, 0, 1],
        "SubhaloPos": [[0, 0, 0], [10, 0, 0], [8, 0, 0], [22, 0, 0]],
        "SubhaloLenType": lengths,
    }
    fields["GroupVel"][1, 0] = -1.04
    for name, values in fields.items():
        with h5py.File(catalog / f"{name}.hdf5", "w") as out:
            if name == "SubhaloLenType":
                out[f"Subhalo/{name}"] = values
            else:
                out[name] = values
    boundaries = [0, 3, 3, 9, 14]
    boundaries.extend([14] * (chunks + 1 - len(boundaries)))
    with h5py.File(tmp_path / f"stellar_offsets_{tag}.hdf5", "w") as out:
        out["FileStarStart"] = boundaries[:-1]
        out["SubhaloStarStart"] = [1, 5, 6, 9]

    x = np.array([40, 0, box - 1, 2, 21, 4, 8, 20, 21, 19, 22, 0.5, 0.25, box - 1])
    mass = np.array([1, 101, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37])
    formation = np.ones(len(x))
    formation[[1, 12]] = [0, -1]
    owner = np.array([-1, 0, 0, 0, 0, -1, 2, 2, 2, 3, 3, -1, -1, -1])
    snapdir = tmp_path / f"snapdir_{tag}"
    snapdir.mkdir()
    for chunk, (low, high) in enumerate(pairwise(boundaries)):
        with h5py.File(snapdir / f"snap_{tag}.{chunk}.hdf5", "w") as out:
            attrs = out.create_group("Header").attrs
            attrs["HubbleParam"] = 0.5
            if has_box_header:
                attrs["BoxSize"] = box
                if snapshot == 50:
                    attrs["Time"] = 0.5
            attrs["NumPart_ThisFile"] = [0, 0, 0, 0, high - low, 0]
            if high > low:
                pos = np.zeros((high - low, 3))
                pos[:, 0] = x[low:high]
                out["PartType4/Coordinates"] = pos
                out["PartType4/GFM_StellarFormationTime"] = formation[low:high]
                out["PartType4/Masses"] = mass[low:high]

    if not has_box_header:
        (tmp_path / f"snapshot_{tag}.json").write_text('{"redshift": 1.0}')
    result = measure_profiles(tmp_path, block_size=2, snapshot=snapshot)
    assert result["infall_partner_id"][0] == (1 if snapshot == 50 else -1)
    np.testing.assert_array_equal(result["group_id"], np.repeat([0, 1, 2], 5))
    np.testing.assert_array_equal(result["q"], np.tile(APERTURES, 3))
    for row in result:
        host = row["group_id"]
        dx = np.abs(x - fields["GroupPos"][host][0])
        inside = (
            np.minimum(dx, box - dx) <= row["q"] * fields["Group_R_Mean200"][host]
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
            assert row[f"N_{col}"] == np.count_nonzero(mask)
            assert result[f"N_{col}"].dtype == np.dtype("int64")
        assert row["N_Tq"] == row["N_Cq"] + row["N_Sq"] + row["N_Uq"]
        assert row["N_Sq"] == row["N_Sq_own"] + row["N_Sq_external"]
        if host == 2:
            assert row["central_inside_other_r200m"] == -1

    argv = ["stellar_profiles", str(tmp_path)]
    if snapshot != 99:
        argv += ["--snapshot", str(snapshot)]
    monkeypatch.setattr("sys.argv", argv)

    monkeypatch.setattr(
        "os.link",
        Mock(side_effect=PermissionError("Hard links are disabled on scratch")),
    )
    output = tmp_path / f"stellar_profiles_{tag}.csv"
    output.write_text("previous result\n")
    main()
    result_from_csv = Table.read(output, format="ascii.csv")
    assert result_from_csv.colnames == result.colnames
    for name in result.colnames:
        np.testing.assert_array_equal(result_from_csv[name], result[name])
    saved = output.read_bytes()

    # An interrupted download must never silently reduce the total.
    (snapdir / f"snap_{tag}.3.hdf5").unlink()
    with pytest.raises(FileNotFoundError):
        main()
    assert output.read_bytes() == saved


@pytest.mark.parametrize("destination", ["missing/result.csv", "existing_dir"])
def test_invalid_output_before_measurement(tmp_path, monkeypatch, capsys, destination):
    (tmp_path / "existing_dir").mkdir()
    measure = Mock()
    monkeypatch.setattr("illustrisihl.stellar_profiles.measure_profiles", measure)
    monkeypatch.setattr(
        "sys.argv",
        ["stellar_profiles", str(tmp_path), "--output", str(tmp_path / destination)],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    measure.assert_not_called()
    assert str(tmp_path) in capsys.readouterr().err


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
    np.testing.assert_allclose(info["container_mass_ratio"], [4 / 10, np.nan])
    np.testing.assert_array_equal(info["major_infall_candidate"], [1, 0])
    np.testing.assert_array_equal(info["infall_partner_id"], [1, -1])
    np.testing.assert_allclose(info["infall_mass_ratio"], [0.4, 0])
    # Mild peculiar infall is outweighed by Hubble expansion.
    vel[1, 0] = -0.6
    info = _halo_environment(*args)
    assert info["infall_partner_id"][0] == -1
    assert info["central_inside_other_r200m"][0] == 1
    mass[1] = 20
    info = _halo_environment(*args)
    assert info["container_mass_ratio"][0] == 2
