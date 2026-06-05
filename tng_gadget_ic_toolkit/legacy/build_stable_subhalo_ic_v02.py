#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_stable_subhalo_ic_v03.py

Robust, minimally invasive Gadget4 IC builder for a TNG/TNG-like dwarf galaxy.

Main goal
---------
Improve mass resolution by splitting only the DM particles while preserving
the original gas and stellar distributions as much as possible.

Why this version exists
-----------------------
If a DM particle is split into 5 children but all 5 children keep exactly the
same coordinate, Gadget's tree builder can crash because several particles sit
in the same smallest representable tree cell. This version prevents that by
placing the children around each parent with a tiny zero-mean pattern.

Recommended use
---------------
From the original, non-split dwarf IC:

    python build_stable_subhalo_ic_v03.py IC_DG001.hdf5 DG001_DMx5_v03.hdf5 \\
        --dm-split-factor 5 \\
        --dm-min-split-radius-kpc 0.002 \\
        --dm-jitter-frac 0.03 \\
        --center-ptype PartType4 \\
        --box-size 300

For a more conservative run:

    python build_stable_subhalo_ic_v03.py IC_DG001.hdf5 DG001_DMx4_v03.hdf5 \\
        --dm-split-factor 4 \\
        --dm-min-split-radius-kpc 0.002 \\
        --dm-jitter-frac 0.03 \\
        --center-ptype PartType4 \\
        --box-size 300

Assumptions
-----------
- PartType0 = gas
- PartType1 = DM
- PartType4 = stars
- Units are already the desired Gadget internal units, typically:
    length = kpc
    velocity = km/s
    mass = 1e10 Msun
- Gas and stars are copied. DM is split.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class ParticleSet:
    coords: np.ndarray
    vels: np.ndarray
    masses: np.ndarray
    ids: np.ndarray
    extras: Dict[str, np.ndarray]
    u: Optional[np.ndarray] = None
    hsml: Optional[np.ndarray] = None
    rho: Optional[np.ndarray] = None
    metal: Optional[np.ndarray] = None


# ----------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------

def read_particle_set(f: h5py.File, ptype: int) -> Optional[ParticleSet]:
    gname = f"PartType{ptype}"
    if gname not in f:
        return None

    g = f[gname]
    coords = np.asarray(g["Coordinates"][:], dtype=np.float64)
    vels = np.asarray(g["Velocities"][:], dtype=np.float64)

    if "Masses" in g:
        masses = np.asarray(g["Masses"][:], dtype=np.float64)
    else:
        mt = f["Header"].attrs.get("MassTable", None)
        if mt is None or float(mt[ptype]) <= 0:
            raise ValueError(f"{gname} has no Masses and no usable Header/MassTable.")
        masses = np.full(len(coords), float(mt[ptype]), dtype=np.float64)

    if "ParticleIDs" in g:
        ids = np.asarray(g["ParticleIDs"][:])
    else:
        ids = np.arange(1, len(coords) + 1, dtype=np.uint64)

    u = np.asarray(g["InternalEnergy"][:], dtype=np.float64) if "InternalEnergy" in g else None
    hsml = np.asarray(g["SmoothingLength"][:], dtype=np.float64) if "SmoothingLength" in g else None
    rho = np.asarray(g["Density"][:], dtype=np.float64) if "Density" in g else None

    metal = None
    if "GFM_Metallicity" in g:
        metal = np.asarray(g["GFM_Metallicity"][:], dtype=np.float64)
    elif "Metallicity" in g:
        metal = np.asarray(g["Metallicity"][:], dtype=np.float64)

    skip = {
        "Coordinates", "Velocities", "Masses", "ParticleIDs",
        "InternalEnergy", "SmoothingLength", "Density",
        "GFM_Metallicity", "Metallicity",
    }

    extras = {}
    for key in g.keys():
        if key in skip:
            continue
        try:
            arr = g[key][:]
            if len(arr) == len(coords):
                extras[key] = np.asarray(arr)
        except Exception:
            pass

    return ParticleSet(coords, vels, masses, ids, extras, u=u, hsml=hsml, rho=rho, metal=metal)


def copy_particle_set(ps: ParticleSet) -> ParticleSet:
    extras = {k: np.asarray(v).copy() for k, v in ps.extras.items()}
    if "OriginalParticleIDs" not in extras:
        extras["OriginalParticleIDs"] = np.asarray(ps.ids).copy()

    return ParticleSet(
        coords=ps.coords.copy(),
        vels=ps.vels.copy(),
        masses=ps.masses.copy(),
        ids=ps.ids.copy(),
        extras=extras,
        u=None if ps.u is None else ps.u.copy(),
        hsml=None if ps.hsml is None else ps.hsml.copy(),
        rho=None if ps.rho is None else ps.rho.copy(),
        metal=None if ps.metal is None else ps.metal.copy(),
    )


def write_particle_set(
    fout: h5py.File,
    ptype: int,
    ps: ParticleSet,
    id_offset: int,
    rewrite_ids: bool = True,
    preserve_density: bool = False,
) -> int:
    g = fout.create_group(f"PartType{ptype}")

    g.create_dataset("Coordinates", data=np.asarray(ps.coords, dtype=np.float64))
    g.create_dataset("Velocities", data=np.asarray(ps.vels, dtype=np.float64))
    g.create_dataset("Masses", data=np.asarray(ps.masses, dtype=np.float64))

    if rewrite_ids:
        ids = np.arange(id_offset + 1, id_offset + 1 + len(ps.coords), dtype=np.uint64)
    else:
        ids = np.asarray(ps.ids, dtype=np.uint64)
    g.create_dataset("ParticleIDs", data=ids)

    if ptype == 0:
        if ps.u is None:
            raise ValueError("Gas PartType0 needs InternalEnergy.")
        g.create_dataset("InternalEnergy", data=np.asarray(ps.u, dtype=np.float64))
        if ps.hsml is not None:
            g.create_dataset("SmoothingLength", data=np.asarray(ps.hsml, dtype=np.float64))
        if preserve_density and ps.rho is not None:
            g.create_dataset("Density", data=np.asarray(ps.rho, dtype=np.float64))
        if ps.metal is not None:
            g.create_dataset("GFM_Metallicity", data=np.asarray(ps.metal, dtype=np.float64))

    for key, value in ps.extras.items():
        if key in g:
            continue
        arr = np.asarray(value)
        if len(arr) == len(ps.coords):
            g.create_dataset(key, data=arr)

    return id_offset + len(ps.coords)


def update_header_counts(f: h5py.File) -> None:
    hdr = f["Header"].attrs

    num = np.zeros(6, dtype=np.uint32)
    high = np.zeros(6, dtype=np.uint32)
    mt = np.zeros(6, dtype=np.float64)

    for ptype in range(6):
        gname = f"PartType{ptype}"
        if gname not in f:
            continue
        n = len(f[gname]["Coordinates"])
        num[ptype] = np.uint32(n)
        masses = np.asarray(f[gname]["Masses"][:], dtype=np.float64)
        if len(masses) > 0 and np.allclose(masses, masses[0], rtol=0, atol=0):
            mt[ptype] = float(masses[0])
        else:
            mt[ptype] = 0.0

    hdr["NumPart_ThisFile"] = num
    hdr["NumPart_Total"] = num
    hdr["NumPart_Total_HighWord"] = high
    hdr["MassTable"] = mt
    hdr["Flag_DoublePrecision"] = 1


# ----------------------------------------------------------------------
# Centering
# ----------------------------------------------------------------------

def mass_weighted_mean(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    mtot = float(np.sum(m))
    if mtot <= 0:
        return np.zeros(x.shape[1], dtype=np.float64)
    return np.sum(x * m[:, None], axis=0) / mtot


def recenter(data: Dict[int, ParticleSet], center_ptype: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    if center_ptype in data and len(data[center_ptype].coords) > 0:
        ref = data[center_ptype]
        center = mass_weighted_mean(ref.coords, ref.masses)
        vbulk = mass_weighted_mean(ref.vels, ref.masses)
    else:
        coords = np.concatenate([ps.coords for ps in data.values()], axis=0)
        vels = np.concatenate([ps.vels for ps in data.values()], axis=0)
        masses = np.concatenate([ps.masses for ps in data.values()], axis=0)
        center = mass_weighted_mean(coords, masses)
        vbulk = mass_weighted_mean(vels, masses)

    for ps in data.values():
        ps.coords -= center[None, :]
        ps.vels -= vbulk[None, :]

    return center, vbulk


# ----------------------------------------------------------------------
# DM splitting
# ----------------------------------------------------------------------

def zero_mean_pattern(n: int) -> np.ndarray:
    """
    Return a deterministic zero-mean pattern with max radius 1.
    """
    if n <= 1:
        pts = np.zeros((1, 3), dtype=np.float64)
    elif n == 2:
        pts = np.array([[1, 0, 0], [-1, 0, 0]], dtype=np.float64)
    elif n == 3:
        pts = np.array([
            [1.0, 0.0, 0.0],
            [-0.5, np.sqrt(3.0) / 2.0, 0.0],
            [-0.5, -np.sqrt(3.0) / 2.0, 0.0],
        ], dtype=np.float64)
    elif n == 4:
        pts = np.array([
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
        ], dtype=np.float64)
    elif n == 5:
        # Triangular bipyramid, good for DMx5.
        pts = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-0.5, np.sqrt(3.0) / 2.0, 0.0],
            [-0.5, -np.sqrt(3.0) / 2.0, 0.0],
        ], dtype=np.float64)
    elif n == 6:
        pts = np.array([
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ], dtype=np.float64)
    else:
        i = np.arange(n, dtype=np.float64)
        golden = (1.0 + np.sqrt(5.0)) / 2.0
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        phi = 2.0 * np.pi * i / golden
        pts = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])

    pts -= np.mean(pts, axis=0, keepdims=True)
    rmax = np.max(np.linalg.norm(pts, axis=1))
    if rmax > 0:
        pts /= rmax
    return pts


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """
    Uniform random 3D rotation using a unit quaternion.
    """
    u1, u2, u3 = rng.random(3)
    q1 = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
    q2 = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2 * np.pi * u3)

    return np.array([
        [1 - 2 * (q3*q3 + q4*q4), 2 * (q2*q3 - q1*q4),     2 * (q2*q4 + q1*q3)],
        [2 * (q2*q3 + q1*q4),     1 - 2 * (q2*q2 + q4*q4), 2 * (q3*q4 - q1*q2)],
        [2 * (q2*q4 - q1*q3),     2 * (q3*q4 + q1*q2),     1 - 2 * (q2*q2 + q3*q3)],
    ], dtype=np.float64)


def local_parent_spacing(coords: np.ndarray, k: int = 2) -> np.ndarray:
    if len(coords) < 2:
        return np.ones(len(coords), dtype=np.float64)

    tree = cKDTree(coords)
    d, _ = tree.query(coords, k=min(k, len(coords)))

    if d.ndim == 1:
        spacing = np.full(len(coords), np.max(d), dtype=np.float64)
    else:
        spacing = d[:, 1]

    good = np.isfinite(spacing) & (spacing > 0)
    fallback = np.median(spacing[good]) if np.any(good) else 1.0
    spacing = np.where(good, spacing, fallback)
    return spacing


def split_dm(
    dm: ParticleSet,
    split_factor: int,
    rng: np.random.Generator,
    jitter_frac: float = 0.03,
    min_split_radius_kpc: float = 0.002,
    max_split_radius_fraction_of_softening: Optional[float] = None,
    softening_dm_kpc: Optional[float] = None,
    rotate_each_parent: bool = True,
) -> ParticleSet:
    if split_factor < 1:
        raise ValueError("split_factor must be >= 1.")
    if split_factor == 1:
        return copy_particle_set(dm)

    n_old = len(dm.coords)
    n_new = n_old * split_factor

    base_pattern = zero_mean_pattern(split_factor)

    spacing = local_parent_spacing(dm.coords)
    radius = np.maximum(jitter_frac * spacing, min_split_radius_kpc)

    if max_split_radius_fraction_of_softening is not None and softening_dm_kpc is not None:
        radius = np.minimum(radius, max_split_radius_fraction_of_softening * softening_dm_kpc)

    coords_new = np.empty((n_new, 3), dtype=np.float64)
    vels_new = np.repeat(dm.vels, split_factor, axis=0)
    masses_new = np.repeat(dm.masses / split_factor, split_factor)
    parent_ids = np.repeat(dm.ids, split_factor)
    parent_index = np.repeat(np.arange(n_old, dtype=np.int64), split_factor)

    for i in range(n_old):
        if rotate_each_parent:
            R = random_rotation_matrix(rng)
            pattern = base_pattern @ R.T
        else:
            pattern = base_pattern

        sl = slice(i * split_factor, (i + 1) * split_factor)
        coords_new[sl] = dm.coords[i][None, :] + radius[i] * pattern

    extras = {k: np.repeat(v, split_factor, axis=0) for k, v in dm.extras.items() if len(v) == n_old}
    extras["ParentParticleIDs"] = np.asarray(parent_ids)
    extras["ParentIndex"] = np.asarray(parent_index, dtype=np.int64)
    extras["SplitRadiusKpc"] = np.repeat(radius, split_factor)

    return ParticleSet(
        coords=coords_new,
        vels=vels_new,
        masses=masses_new,
        ids=np.arange(1, n_new + 1, dtype=np.uint64),
        extras=extras,
    )


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------

def check_degeneracy(coords: np.ndarray, k: int = 5) -> Dict[str, float]:
    if len(coords) < k:
        return {"N": int(len(coords))}
    tree = cKDTree(coords)
    d, _ = tree.query(coords, k=k)
    return {
        "N": int(len(coords)),
        "min_nn_kpc": float(np.min(d[:, 1])),
        "min_4th_kpc": float(np.min(d[:, 4])),
        "n_4th_lt_1e-12": int(np.count_nonzero(d[:, 4] < 1e-12)),
        "n_4th_lt_1e-9": int(np.count_nonzero(d[:, 4] < 1e-9)),
        "n_4th_lt_1e-6": int(np.count_nonzero(d[:, 4] < 1e-6)),
        "n_4th_lt_1e-4": int(np.count_nonzero(d[:, 4] < 1e-4)),
        "n_4th_lt_1e-3": int(np.count_nonzero(d[:, 4] < 1e-3)),
    }


def print_component_report(name: str, ps: ParticleSet) -> Dict[str, float]:
    d = check_degeneracy(ps.coords)
    print(
        f"{name:>8s}: N={len(ps.coords):8d} "
        f"Mtot={np.sum(ps.masses):.6e} "
        f"m_med={np.median(ps.masses):.6e} "
        f"minNN={d.get('min_nn_kpc', np.nan):.3e} "
        f"min4th={d.get('min_4th_kpc', np.nan):.3e}"
    )
    return d


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def build(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)

    input_path = Path(args.input)
    output_path = Path(args.output)

    with h5py.File(input_path, "r") as fin:
        data: Dict[int, ParticleSet] = {}
        for ptype in [0, 1, 4, 5]:
            ps = read_particle_set(fin, ptype)
            if ps is not None:
                data[ptype] = ps

        print("\nInput components")
        input_degen = {}
        for ptype, name in [(0, "gas"), (1, "DM"), (4, "stars")]:
            if ptype in data:
                input_degen[name] = print_component_report(name, data[ptype])

        if not args.no_recenter:
            center, vbulk = recenter(data, center_ptype=args.center_ptype)
            print("\nRecentering")
            print(f"  center removed = {center}")
            print(f"  vbulk removed  = {vbulk}")
        else:
            center = np.zeros(3)
            vbulk = np.zeros(3)

        out: Dict[int, ParticleSet] = {}

        if 0 in data:
            out[0] = copy_particle_set(data[0])
            if args.drop_density:
                out[0].rho = None

        if 1 in data:
            out[1] = split_dm(
                data[1],
                split_factor=args.dm_split_factor,
                rng=rng,
                jitter_frac=args.dm_jitter_frac,
                min_split_radius_kpc=args.dm_min_split_radius_kpc,
                max_split_radius_fraction_of_softening=args.max_split_radius_fraction_of_softening,
                softening_dm_kpc=args.softening_dm_kpc,
                rotate_each_parent=not args.no_random_rotation,
            )

        if 4 in data:
            out[4] = copy_particle_set(data[4])

        if args.keep_bh and 5 in data:
            out[5] = copy_particle_set(data[5])

        print("\nOutput components")
        output_degen = {}
        for ptype, name in [(0, "gas"), (1, "DM"), (4, "stars")]:
            if ptype in out:
                output_degen[name] = print_component_report(name, out[ptype])

        if "DM" in output_degen:
            if output_degen["DM"].get("n_4th_lt_1e-12", 0) > 0:
                raise RuntimeError(
                    "DM still has nearly identical child particles. "
                    "Increase --dm-min-split-radius-kpc."
                )

        with h5py.File(output_path, "w") as fout:
            if "Header" in fin:
                h = fout.create_group("Header")
                for key, value in fin["Header"].attrs.items():
                    h.attrs[key] = value
            else:
                fout.create_group("Header")

            hdr = fout["Header"].attrs
            if args.box_size is not None:
                hdr["BoxSize"] = float(args.box_size)
            hdr["Flag_DoublePrecision"] = 1

            id_offset = 0
            for ptype in [0, 1, 4, 5]:
                if ptype in out:
                    id_offset = write_particle_set(
                        fout,
                        ptype,
                        out[ptype],
                        id_offset=id_offset,
                        rewrite_ids=not args.keep_original_particle_ids,
                        preserve_density=not args.drop_density,
                    )

            update_header_counts(fout)

            meta = fout.create_group("IC_DMSplitInfo")
            meta.attrs["Generator"] = "build_stable_subhalo_ic_v03.py"
            meta.attrs["Seed"] = args.seed
            meta.attrs["DMSplitFactor"] = int(args.dm_split_factor)
            meta.attrs["DMJitterFrac"] = float(args.dm_jitter_frac)
            meta.attrs["DMMinSplitRadiusKpc"] = float(args.dm_min_split_radius_kpc)
            meta.attrs["CenterPType"] = int(args.center_ptype)
            meta.attrs["CenterRemoved"] = center
            meta.attrs["BulkVelocityRemoved"] = vbulk
            meta.attrs["InputDegeneracyJSON"] = json.dumps(input_degen)
            meta.attrs["OutputDegeneracyJSON"] = json.dumps(output_degen)

    print(f"\nWrote: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a robust minimally modified dwarf IC with DM splitting."
    )

    parser.add_argument("input", help="Original non-split HDF5 IC")
    parser.add_argument("output", help="Output HDF5 IC")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-ptype", type=int, default=4)
    parser.add_argument("--no-recenter", action="store_true")
    parser.add_argument("--box-size", type=float, default=None)
    parser.add_argument("--keep-bh", action="store_true")
    parser.add_argument("--drop-density", action="store_true")
    parser.add_argument("--keep-original-particle-ids", action="store_true")

    parser.add_argument("--dm-split-factor", type=int, default=5)
    parser.add_argument("--dm-jitter-frac", type=float, default=0.03)
    parser.add_argument("--dm-min-split-radius-kpc", type=float, default=0.002)
    parser.add_argument("--no-random-rotation", action="store_true")

    parser.add_argument(
        "--softening-dm-kpc",
        type=float,
        default=None,
        help="Optional DM softening for limiting split radius.",
    )
    parser.add_argument(
        "--max-split-radius-fraction-of-softening",
        type=float,
        default=None,
        help="Optional cap: split radius <= this fraction times softening_dm_kpc.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args)


if __name__ == "__main__":
    main()
