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
COMPONENTS = ("Tq", "Cq", "Sq", "Uq", "Sq_own", "Sq_external")


def _catalog_field(root, field, selection=()):
    """Read a one-field API export, which may use a root or grouped dataset."""
    path = root / "catalog_099" / f"{field}.hdf5"
    if not path.is_file():
        msg = f"Missing {path}. Rerun the updated download_tng100.py to fetch missing catalog fields."
        raise FileNotFoundError(msg)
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


def _halo_environment(group_ids, mass, radius, pos, vel, centrals, subpos, box):
    """Containment of the actual central and radial infall of distinct FoF pairs at z=0."""
    # Search all valid spheres, including neighbors below the analysis mass cut.
    valid = np.flatnonzero((radius > 0) & (mass > 0))
    inside = np.where(centrals >= 0, 0, -1)
    container = np.full(len(group_ids), -1)
    partner = np.full(len(group_ids), -1)
    ratio = np.zeros(len(group_ids))
    if valid.size:
        tree = cKDTree(pos[valid] % box, boxsize=box)
        max_radius = radius[valid].max()

        def neighbors(point, reach, host_id):
            indices = tree.query_ball_point(point, np.nextafter(reach, np.inf))
            others = valid[np.asarray(indices, dtype=np.intp)]
            others = others[others != host_id]
            delta = pos[others] - point
            delta -= box * np.rint(delta / box)
            return others, delta, np.linalg.norm(delta, axis=1)

        for i, host in enumerate(group_ids):
            if centrals[i] >= 0:
                others, _, distance = neighbors(subpos[centrals[i]], max_radius, host)
                enclosing = others[distance <= radius[others]]
                if enclosing.size:
                    inside[i] = 1
                    # Most massive container; lowest catalog ID breaks a mass tie.
                    container[i] = enclosing[
                        np.lexsort((enclosing, -mass[enclosing]))[0]
                    ]

            others, delta, distance = neighbors(
                pos[host], radius[host] + max_radius, host
            )
            overlap = (distance > 0) & (distance <= radius[host] + radius[others])
            other, delta, d = others[overlap], delta[overlap], distance[overlap]
            # At z=0 H0*d_phys = (100*h)*(d_ckpc/h / (1000*h)) = 0.1*d km/s.
            v_radial = (
                np.einsum("ij,ij->i", vel[other] - vel[host], delta) / d + 0.1 * d
            )
            incoming = other[v_radial < 0]
            if incoming.size:
                mu = np.minimum(mass[incoming], mass[host]) / np.maximum(
                    mass[incoming], mass[host]
                )
                best = np.lexsort((incoming, -mu))[0]
                partner[i], ratio[i] = incoming[best], mu[best]
    return {
        "central_inside_other_r200m": inside,
        "containing_group_id": container,
        "infall_partner_id": partner,
        "infall_mass_ratio": ratio,
        "major_infall_candidate": (ratio >= 0.25).astype(int),
    }


def _accumulate(
    shell_mass,
    positions,
    masses,
    owners,
    centers,
    radii,
    centrals,
    box,
    group_ids,
    subhalo_group,
):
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
        own_satellite = np.zeros_like(other)
        own_satellite[other] = subhalo_group[owner[other]] == group_ids[host]
        external = other & ~own_satellite
        unassigned = owner == -1
        shell_mass[host, :, 0] += np.bincount(
            shell, weights=mass, minlength=len(edges2)
        )
        for column, mask in enumerate(
            (central, other, unassigned, own_satellite, external), start=1
        ):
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
    all_centers = _catalog_field(root, "GroupPos").astype(np.float64) % box
    all_radii = _catalog_field(root, "Group_R_Mean200").astype(np.float64)
    centers = all_centers[group_ids]
    radii = all_radii[group_ids]
    centrals = _catalog_field(root, "GroupFirstSub")[group_ids].astype(np.int32)
    subhalo_group = _catalog_field(root, "SubhaloGrNr")
    environment = _halo_environment(
        group_ids,
        halo_mass,
        all_radii,
        all_centers,
        _catalog_field(root, "GroupVel"),
        centrals,
        _catalog_field(root, "SubhaloPos").astype(np.float64),
        box,
    )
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
                    group_ids,
                    subhalo_group,
                )

    cumulative = np.cumsum(shell_mass, axis=1) * mass_unit
    if not np.allclose(
        cumulative[:, :, 0], cumulative[:, :, 1:4].sum(axis=2), rtol=1e-10, atol=0
    ):
        msg = "Mass closure failed: Tq differs from Cq + Sq + Uq."
        raise ArithmeticError(msg)
    if not np.allclose(
        cumulative[:, :, 2], cumulative[:, :, 4:].sum(axis=2), rtol=1e-10, atol=0
    ):
        msg = "Satellite mass closure failed: Sq differs from Sq_own + Sq_external."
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
    for name, values in environment.items():
        table[name] = np.repeat(values, len(APERTURES))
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
