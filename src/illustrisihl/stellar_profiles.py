"""Measure cumulative stellar masses from download_tng100.py's snapshot-99 files."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

APERTURES = np.array([0.05, 0.1, 0.2, 0.4, 1.0])
COMPONENTS = ("Tq", "Cq", "Sq", "Uq")


def _catalog_field(root, field, selection=()):
    """Read a one-field API export, which may use a root or grouped dataset."""
    path = root / "catalog_099" / f"{field}.hdf5"
    group = "Subhalo" if field.startswith("Subhalo") else "Group"
    with h5py.File(path, "r") as catalog:
        for key in (field, f"{group}/{field}", "data", group):
            if isinstance(catalog.get(key), h5py.Dataset):
                return catalog[key][selection]
        msg = f"Cannot find {field} in {path}; root keys: {list(catalog)}"
        raise KeyError(msg)


def _subhalo_intervals(root, starts):
    """Discard empty intervals but preserve the original global subhalo IDs."""
    lengths = _catalog_field(root, "SubhaloLenType", np.s_[:, 4]).astype(np.int64)
    if starts.shape != lengths.shape or np.any(lengths < 0):
        msg = "Subhalo offsets and type-4 catalog lengths are inconsistent."
        raise ValueError(msg)
    ids = np.flatnonzero(lengths)
    starts = starts[ids]
    ends = starts + lengths[ids]  # exclusive
    if np.any(starts < 0) or np.any(starts[1:] < ends[:-1]):
        msg = "Subhalo type-4 intervals overlap or are out of order."
        raise ValueError(msg)
    return starts, ends, ids


def _owners(rows, starts, ends, ids):
    """Return the subhalo owning each original global type-4 row, or -1."""
    owners = np.full(rows.shape, -1, dtype=np.int64)
    if starts.size:
        # First interval whose exclusive end is strictly greater than the row.
        index = np.searchsorted(ends, rows, side="right")
        candidates = np.flatnonzero(index < starts.size)
        bound = candidates[rows[candidates] >= starts[index[candidates]]]
        owners[bound] = ids[index[bound]]
    return owners


def _accumulate(shell_mass, positions, masses, owners, centers, radii, centrals, box):
    """Add one block of true stars to the disjoint radial shells of all hosts."""
    positions = positions % box
    tree = cKDTree(positions, boxsize=box)
    # Ask for the outer boundary once. An exact distance cut follows below.
    neighbors = tree.query_ball_point(centers, np.nextafter(radii, np.inf))
    for host, hits in enumerate(neighbors):
        if not hits:
            continue
        idx = np.asarray(hits)
        delta = positions[idx] - centers[host]
        delta -= box * np.rint(delta / box)
        distance2 = np.einsum("ij,ij->i", delta, delta)
        edges2 = (APERTURES * radii[host]) ** 2
        shell = np.searchsorted(edges2, distance2, side="left")
        inside = shell < len(APERTURES)
        idx, shell = idx[inside], shell[inside]

        owner = owners[idx]
        mass = masses[idx]
        central = (owner >= 0) & (owner == centrals[host])
        other = (owner >= 0) & (owner != centrals[host])
        unassigned = owner == -1
        shell_mass[host, :, 0] += np.bincount(
            shell, weights=mass, minlength=len(edges2)
        )
        for column, mask in enumerate((central, other, unassigned), start=1):
            shell_mass[host, :, column] += np.bincount(
                shell[mask], weights=mass[mask], minlength=len(edges2)
            )


def measure_profiles(data_dir, min_mass_msun=1e12, *, block_size=250_000) -> Table:
    """Return one row per selected FoF group and aperture for TNG100-1 at z=0.

    Group IDs refer to the original catalog. Stellar masses are current solar
    masses. Sq includes every other subhalo contributing stars to the sphere,
    including subhalos belonging to other FoF groups.
    """
    root = Path(data_dir)
    if block_size <= 0 or not np.isfinite(min_mass_msun) or min_mass_msun < 0:
        msg = (
            "Block size must be positive and the mass threshold finite and nonnegative."
        )
        raise ValueError(msg)
    with h5py.File(root / "stellar_offsets_099.hdf5", "r") as offsets:
        file_starts = offsets["FileStarStart"][:].astype(np.int64)
        intervals = _subhalo_intervals(
            root, offsets["SubhaloStarStart"][:].astype(np.int64)
        )
    if file_starts.size == 0 or file_starts[0] != 0 or np.any(np.diff(file_starts) < 0):
        msg = "Invalid snapshot chunk offsets."
        raise ValueError(msg)
    snapdir = root / "snapdir_099"
    with h5py.File(snapdir / "snap_099.0.hdf5", "r") as first:
        # Some API subsets omit original header attributes. These fallbacks
        # are specific to the TNG100-1 data product this module accepts.
        header = first["Header"].attrs if "Header" in first else {}
        h = float(header.get("HubbleParam", 0.6774))
        box = float(header.get("BoxSize", 75_000.0))
    mass_unit = 1e10 / h
    halo_mass = _catalog_field(root, "Group_M_Mean200").astype(np.float64) * mass_unit
    group_ids = np.flatnonzero(halo_mass >= min_mass_msun)
    centers = _catalog_field(root, "GroupPos")[group_ids].astype(np.float64) % box
    radii = _catalog_field(root, "Group_R_Mean200")[group_ids].astype(np.float64)
    centrals = _catalog_field(root, "GroupFirstSub")[group_ids].astype(np.int32)
    shell_mass = np.zeros((len(group_ids), len(APERTURES), len(COMPONENTS)))

    for chunk, first_row in enumerate(file_starts):
        path = snapdir / f"snap_099.{chunk}.hdf5"
        with h5py.File(path, "r") as snap:
            particles = snap.get("PartType4")
            nrows = len(particles["Masses"]) if particles is not None else 0
            if (
                chunk + 1 < len(file_starts)
                and first_row + nrows != file_starts[chunk + 1]
            ):
                msg = f"{path}: type-4 row count disagrees with the next chunk offset."
                raise ValueError(msg)
            attrs = snap["Header"].attrs if "Header" in snap else {}
            if "NumPart_ThisFile" in attrs and nrows != attrs["NumPart_ThisFile"][4]:
                msg = f"{path}: type-4 row count disagrees with its header."
                raise ValueError(msg)
            if particles is None:
                continue
            coords = particles["Coordinates"]
            formation = particles["GFM_StellarFormationTime"]
            if coords.shape != (nrows, 3) or formation.shape != (nrows,):
                msg = f"{path}: inconsistent type-4 field lengths."
                raise ValueError(msg)
            for start in range(0, nrows, block_size):
                block = slice(start, min(start + block_size, nrows))
                stars = formation[block] > 0
                if not stars.any():
                    continue
                rows = first_row + start + np.flatnonzero(stars)
                _accumulate(
                    shell_mass,
                    coords[block][stars].astype(np.float64),
                    particles["Masses"][block][stars].astype(np.float64),
                    _owners(rows, *intervals),
                    centers,
                    radii,
                    centrals,
                    box,
                )

    cumulative = np.cumsum(shell_mass, axis=1) * mass_unit
    if not np.allclose(
        cumulative[:, :, 0], cumulative[:, :, 1:].sum(axis=2), rtol=1e-10, atol=0
    ):
        msg = "Mass closure failed: Tq differs from Cq + Sq + Uq."
        raise ArithmeticError(msg)
    table = Table()
    for name, values in (
        ("group_id", group_ids),
        ("central_id", centrals),
        ("M200m_Msun", halo_mass[group_ids]),
        ("R200m_ckpc_h", radii),
    ):
        table[name] = np.repeat(values, len(APERTURES))
    table["q"] = np.tile(APERTURES, len(group_ids))
    for column, name in enumerate(COMPONENTS):
        table[f"{name}_Msun"] = cumulative[:, :, column].ravel()
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", type=Path, help="directory populated by download_tng100.py"
    )
    parser.add_argument(
        "--min-mass", type=float, default=1e12, help="inclusive M200m cut in Msun"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new CSV (default: DATA_DIR/stellar_profiles_099.csv)",
    )
    args = parser.parse_args()
    output = args.output or args.data_dir / "stellar_profiles_099.csv"
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output path")
    table = measure_profiles(args.data_dir, args.min_mass)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "profiles.csv"
        table.write(staged, format="ascii.csv")
        output.hardlink_to(
            staged
        )  # Publish the completed CSV without overwriting another run.


if __name__ == "__main__":
    main()
