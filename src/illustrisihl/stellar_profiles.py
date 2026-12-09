"""Measure cumulative stellar masses and counts in TNG50-1, TNG100-1, or TNG300-1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

APERTURES = np.array([0.05, 0.1, 0.2, 0.4, 1.0])
# Original snapshot chunk counts identify the run even in a custom data directory.
DEFAULT_MIN_MASS_BY_CHUNKS = {680: 1e10, 448: 1e11, 600: 1e12}
COMPONENTS = ("Tq", "Cq", "Sq", "Uq", "Sq_own", "Sq_external")


def _catalog_field(catalog_dir, field, selection=()):
    """Read a one-field API export, which may use a root or grouped dataset."""
    path = catalog_dir / f"{field}.hdf5"
    if not path.is_file():
        msg = f"Missing {path}. Rerun the downloader for this simulation."
        raise FileNotFoundError(msg)
    group = "Subhalo" if field.startswith("Subhalo") else "Group"
    with h5py.File(path, "r") as catalog:
        for key in (field, f"{group}/{field}", "data", group):
            if isinstance(catalog.get(key), h5py.Dataset):
                return catalog[key][selection]
        msg = f"Cannot find {field} in {path}; root keys: {list(catalog)}"
        raise KeyError(msg)


def _subhalo_intervals(catalog_dir, starts):
    """Discard empty intervals but preserve the original global subhalo IDs."""
    lengths = _catalog_field(catalog_dir, "SubhaloLenType", np.s_[:, 4]).astype(
        np.int64
    )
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


def _halo_environment(
    group_ids,
    mass,
    radius,
    pos,
    vel,
    centrals,
    subpos,
    box,
    *,
    scale_factor=1.0,
    hubble_per_ckpc_h=0.1,
):
    """Containment of the actual central and radial infall of distinct FoF pairs."""
    # Search all valid spheres, including neighbors below the analysis mass cut.
    valid = np.flatnonzero((radius > 0) & (mass > 0))
    inside = np.where(centrals >= 0, 0, -1)
    container = np.full(len(group_ids), -1)
    container_mass_ratio = np.full(len(group_ids), np.nan)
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
                    if mass[host] > 0:
                        container_mass_ratio[i] = mass[container[i]] / mass[host]

            others, delta, distance = neighbors(
                pos[host], radius[host] + max_radius, host
            )
            overlap = (distance > 0) & (distance <= radius[host] + radius[others])
            other, delta, d = others[overlap], delta[overlap], distance[overlap]
            # GroupVel / a is peculiar velocity in km/s (TNG group catalog units).
            v_radial = (
                np.einsum("ij,ij->i", vel[other] - vel[host], delta)
                / (d * scale_factor)
                + hubble_per_ckpc_h * d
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
        "container_mass_ratio": container_mass_ratio,
        "infall_partner_id": partner,
        "infall_mass_ratio": ratio,
        "major_infall_candidate": (ratio >= 0.25).astype(int),
    }


def _accumulate(
    shell_mass,
    shell_counts,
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
        for column, mask in enumerate(
            (slice(None), central, other, unassigned, own_satellite, external)
        ):
            component_shell = shell[mask]
            shell_mass[host, :, column] += np.bincount(
                component_shell, weights=mass[mask], minlength=len(edges2)
            )
            shell_counts[host, :, column] += np.bincount(
                component_shell, minlength=len(edges2)
            )


def measure_profiles(
    data_dir, min_mass_msun=None, *, block_size=250_000, snapshot=99
) -> Table:
    """Return one row per selected FoF group and aperture at the selected snapshot.

    Each aperture includes particles within q * R200m of GroupPos, using periodic
    distances. Only type-4 particles with positive formation time contribute.
    For each component, <component>_Msun is its current stellar mass in solar
    masses and N_<component> is the integer number of those same particles.
    Tq includes all stars, Cq those bound to the target central subhalo, Sq
    those bound to any other subhalo, and Uq those assigned to no subhalo.
    Sq_own counts the contribution from satellites of the target FoF group.
    Sq_external includes contributions from subhalos of other FoF groups,
    including their centrals. Sq is the sum of Sq_own and Sq_external.

    Environment columns repeat across apertures. central_inside_other_r200m
    is 1 if the target central's SubhaloPos lies within another FoF group's
    R200m around its GroupPos, 0 if outside all such spheres, and -1 if the
    target has no central. containing_group_id identifies the most massive
    enclosing FoF group and container_mass_ratio is its M200m divided by the
    target's M200m (respectively -1 and NaN when no container is found).
    infall_partner_id identifies the overlapping FoF group with decreasing
    physical separation and the largest smaller-to-larger M200m ratio.
    infall_mass_ratio stores that ratio. With no partner, the ID is -1 and
    the ratio is 0. major_infall_candidate is 1 for a ratio of at least 0.25.
    All IDs refer to the original snapshot catalog.
    """
    if not 0 <= snapshot <= 99:
        msg = "snapshot must be between 0 and 99"
        raise ValueError(msg)
    tag = f"{snapshot:03d}"
    root = Path(data_dir)
    catalog_dir = root / f"catalog_{tag}"
    if block_size <= 0 or (
        min_mass_msun is not None
        and (not np.isfinite(min_mass_msun) or min_mass_msun < 0)
    ):
        msg = (
            "Block size must be positive and the mass threshold finite and nonnegative."
        )
        raise ValueError(msg)
    with h5py.File(root / f"stellar_offsets_{tag}.hdf5", "r") as offsets:
        file_starts = offsets["FileStarStart"][:].astype(np.int64)
        intervals = _subhalo_intervals(
            catalog_dir, offsets["SubhaloStarStart"][:].astype(np.int64)
        )
    if file_starts.size == 0 or file_starts[0] != 0 or np.any(np.diff(file_starts) < 0):
        msg = "Invalid snapshot chunk offsets."
        raise ValueError(msg)
    if min_mass_msun is None:
        # Preserve the historical threshold for nonstandard rechunked inputs.
        min_mass_msun = DEFAULT_MIN_MASS_BY_CHUNKS.get(
            file_starts.size, DEFAULT_MIN_MASS_BY_CHUNKS[448]
        )
    snapdir = root / f"snapdir_{tag}"
    with h5py.File(snapdir / f"snap_{tag}.0.hdf5", "r") as first:
        # API field subsets can omit BoxSize. The supported runs have
        # different file counts (from the original offsets) and periodic boxes.
        header = first["Header"].attrs if "Header" in first else {}
        h = float(header.get("HubbleParam", 0.6774))
        box = header.get("BoxSize")
        if box is None:
            box = {680: 35_000.0, 448: 75_000.0, 600: 205_000.0}.get(file_starts.size)
            if box is None:
                msg = "Missing BoxSize and unrecognized snapshot file count"
                raise ValueError(msg)
        box = float(box)
        if "Time" in header:
            a = float(header["Time"])
        elif "Redshift" in header:
            a = 1 / (1 + float(header["Redshift"]))
        elif snapshot == 99:
            a = 1.0
        else:
            metadata = root / f"snapshot_{tag}.json"
            if not metadata.is_file():
                msg = (
                    f"Missing snapshot time. Rerun the downloader with "
                    f"--snapshot {snapshot} to save {metadata.name}."
                )
                raise ValueError(msg)
            a = 1 / (1 + float(json.loads(metadata.read_text())["redshift"]))
        if not np.isfinite(a) or a <= 0:
            msg = f"Invalid scale factor for snapshot {snapshot}: {a}"
            raise ValueError(msg)
        # H(a) times physical separation for one comoving kpc/h (flat TNG cosmology).
        omega_m = float(header.get("Omega0", 0.3089))
        omega_l = float(header.get("OmegaLambda", 0.6911))
        hubble_per_ckpc_h = 0.1 * a * np.sqrt(omega_m / a**3 + omega_l)
    mass_unit = 1e10 / h
    halo_mass = (
        _catalog_field(catalog_dir, "Group_M_Mean200").astype(np.float64) * mass_unit
    )
    group_ids = np.flatnonzero(halo_mass >= min_mass_msun)
    all_centers = _catalog_field(catalog_dir, "GroupPos").astype(np.float64) % box
    all_radii = _catalog_field(catalog_dir, "Group_R_Mean200").astype(np.float64)
    centers = all_centers[group_ids]
    radii = all_radii[group_ids]
    centrals = _catalog_field(catalog_dir, "GroupFirstSub")[group_ids].astype(np.int32)
    subhalo_group = _catalog_field(catalog_dir, "SubhaloGrNr")
    environment = _halo_environment(
        group_ids,
        halo_mass,
        all_radii,
        all_centers,
        _catalog_field(catalog_dir, "GroupVel"),
        centrals,
        _catalog_field(catalog_dir, "SubhaloPos").astype(np.float64),
        box,
        scale_factor=a,
        hubble_per_ckpc_h=hubble_per_ckpc_h,
    )
    shell_mass = np.zeros((len(group_ids), len(APERTURES), len(COMPONENTS)))
    shell_counts = np.zeros(shell_mass.shape, dtype=np.int64)

    for chunk, first_row in enumerate(file_starts):
        path = snapdir / f"snap_{tag}.{chunk}.hdf5"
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
                    shell_counts,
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
    counts = np.cumsum(shell_counts, axis=1)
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
    for column, name in enumerate(COMPONENTS):
        table[f"N_{name}"] = counts[:, :, column].ravel()
    for name, values in environment.items():
        table[name] = np.repeat(values, len(APERTURES))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", type=Path, help="directory populated by the TNG downloader"
    )
    parser.add_argument(
        "--min-mass",
        type=float,
        help="inclusive M200m cut in Msun (default inferred from the simulation)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV to create or replace (default: DATA_DIR/stellar_profiles_NNN.csv)",
    )
    parser.add_argument(
        "--snapshot", type=int, default=99, help="snapshot number, 0-99 (default: 99)"
    )
    args = parser.parse_args()
    if not 0 <= args.snapshot <= 99:
        parser.error("--snapshot must be between 0 and 99")
    output = args.output or args.data_dir / f"stellar_profiles_{args.snapshot:03d}.csv"
    if not output.parent.is_dir():
        parser.error(
            f"output directory does not exist or is not a directory: {output.parent}"
        )
    if output.is_dir():
        parser.error(f"output path is a directory: {output}")
    with TemporaryDirectory(dir=output.parent) as work:
        table = measure_profiles(args.data_dir, args.min_mass, snapshot=args.snapshot)
        staged = Path(work) / "profiles.csv"
        table.write(staged, format="ascii.csv")
        staged.replace(output)


if __name__ == "__main__":
    main()
