#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_stable_subhalo_ic_ZOOM.py

Zoom-style particle-splitting IC builder for an isolated dwarf galaxy extracted
from a TNG/Gadget-like HDF5 file.

Purpose
-------
This script increases the effective particle resolution of a dwarf galaxy by
splitting gas, dark-matter, and stellar particles into smaller-mass children,
while preserving the parent particle's center of mass, bulk momentum, and
thermodynamic state as much as possible.

This is NOT a true cosmological zoom-in IC generator from Lagrangian initial
conditions. It is a controlled particle-splitting / phase-space refinement tool
for an already extracted dwarf galaxy. It is useful for:
  - reducing mass-ratio problems such as mDM >> mstar or mDM >> mgas;
  - reducing discreteness noise;
  - producing a smoother isolated Gadget4 IC before relaxation/orbit runs.

Key safety feature
------------------
Children are NOT placed at identical coordinates. Each parent is replaced by a
small zero-mean 3D child pattern, randomly rotated parent by parent. This avoids
the Gadget tree-builder failure caused by groups of identical coordinates.

Recommended example for Abhner's current dwarf
----------------------------------------------
If the original masses are roughly:
    mgas  ~ 1.05e-5 code units
    mDM   ~ 4.78e-5 code units
    mstar ~ 6.56e-6 code units

A conservative zoom-style refinement is:

    python build_stable_subhalo_ic_ZOOM.py IC_DG001.hdf5 DG001_ZOOM_v01.hdf5 \\
        --split-gas 2 \\
        --split-dm 8 \\
        --split-stars 2 \\
        --min-split-radius-kpc 0.002 \\
        --collisionless-jitter-frac-spacing 0.03 \\
        --gas-jitter-frac-hsml 0.20 \\
        --center-ptype 4 \\
        --box-size 300

A target-mass option is also available. For example:

    python build_stable_subhalo_ic_ZOOM.py IC_DG001.hdf5 DG001_ZOOM_target7e4.hdf5 \\
        --target-mass-msun 7e4 \\
        --mass-unit-msun 1e10 \\
        --max-split-factor 16 \\
        --center-ptype 4 \\
        --box-size 300

Input assumptions
-----------------
- HDF5 Gadget/TNG-like particle groups:
    PartType0 = gas
    PartType1 = dark matter
    PartType4 = stars
    PartType5 = optional BH
- Coordinates are in kpc or your desired Gadget length unit.
- Velocities are in km/s or your desired Gadget velocity unit.
- Masses are in Gadget internal mass units, commonly 1e10 Msun.
- The file is an isolated cutout/IC, not a periodic cosmological snapshot.

Output
------
- Gadget-compatible HDF5 file.
- New sequential ParticleIDs by default.
- ParentParticleIDs, ParentIndex, and SplitRadiusKpc stored for split components.
- Metadata and degeneracy diagnostics stored in group IC_ZOOM_Info.

After creating the IC
---------------------
Always run the dwarf in isolation for ~0.5-1 Gyr and verify that:
  - Mstar, Mgas, MDM remain stable;
  - rhalf_star does not show artificial secular evolution;
  - no component has identical/near-identical coordinates;
  - Gadget no longer fails in tree construction.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
from scipy.spatial import cKDTree


# ============================================================
# Data container
# ============================================================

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


# ============================================================
# I/O
# ============================================================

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
            raise ValueError(f"{gname}: no Masses dataset and no usable Header/MassTable.")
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

    extras: Dict[str, np.ndarray] = {}
    for key in g.keys():
        if key in skip:
            continue
        try:
            arr = np.asarray(g[key][:])
            if len(arr) == len(coords):
                extras[key] = arr
        except Exception:
            pass

    return ParticleSet(
        coords=coords,
        vels=vels,
        masses=masses,
        ids=ids,
        extras=extras,
        u=u,
        hsml=hsml,
        rho=rho,
        metal=metal,
    )


def write_particle_set(
    fout: h5py.File,
    ptype: int,
    ps: ParticleSet,
    id_offset: int,
    rewrite_ids: bool = True,
    write_density: bool = False,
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
            raise ValueError("Gas output requires InternalEnergy.")
        g.create_dataset("InternalEnergy", data=np.asarray(ps.u, dtype=np.float64))

        if ps.hsml is not None:
            g.create_dataset("SmoothingLength", data=np.asarray(ps.hsml, dtype=np.float64))

        if write_density and ps.rho is not None:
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


def copy_header(fin: h5py.File, fout: h5py.File) -> None:
    h = fout.create_group("Header")
    if "Header" not in fin:
        return
    for key, value in fin["Header"].attrs.items():
        h.attrs[key] = value


def update_header_counts(fout: h5py.File) -> None:
    hdr = fout["Header"].attrs

    num = np.zeros(6, dtype=np.uint32)
    high = np.zeros(6, dtype=np.uint32)
    mt = np.zeros(6, dtype=np.float64)

    for ptype in range(6):
        gname = f"PartType{ptype}"
        if gname not in fout:
            continue

        n = len(fout[gname]["Coordinates"])
        num[ptype] = np.uint32(n)

        masses = np.asarray(fout[gname]["Masses"][:], dtype=np.float64)
        if len(masses) > 0 and np.allclose(masses, masses[0], rtol=0, atol=0):
            mt[ptype] = float(masses[0])
        else:
            mt[ptype] = 0.0

    hdr["NumPart_ThisFile"] = num
    hdr["NumPart_Total"] = num
    hdr["NumPart_Total_HighWord"] = high
    hdr["MassTable"] = mt
    hdr["Flag_DoublePrecision"] = 1


# ============================================================
# Basic operations
# ============================================================

def copy_particle_set(ps: ParticleSet, store_original_ids: bool = True) -> ParticleSet:
    extras = {k: np.asarray(v).copy() for k, v in ps.extras.items()}
    if store_original_ids and "OriginalParticleIDs" not in extras:
        extras["OriginalParticleIDs"] = np.asarray(ps.ids).copy()

    return ParticleSet(
        coords=np.asarray(ps.coords).copy(),
        vels=np.asarray(ps.vels).copy(),
        masses=np.asarray(ps.masses).copy(),
        ids=np.asarray(ps.ids).copy(),
        extras=extras,
        u=None if ps.u is None else np.asarray(ps.u).copy(),
        hsml=None if ps.hsml is None else np.asarray(ps.hsml).copy(),
        rho=None if ps.rho is None else np.asarray(ps.rho).copy(),
        metal=None if ps.metal is None else np.asarray(ps.metal).copy(),
    )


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
        ps.coords = ps.coords - center[None, :]
        ps.vels = ps.vels - vbulk[None, :]

    return center, vbulk


# ============================================================
# Geometry patterns
# ============================================================

def zero_mean_pattern(n: int) -> np.ndarray:
    """
    Deterministic zero-mean child pattern normalized to max radius = 1.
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

    elif n == 8:
        pts = np.array([
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [1, -1, -1],
            [-1, 1, 1],
            [-1, 1, -1],
            [-1, -1, 1],
            [-1, -1, -1],
        ], dtype=np.float64)

    else:
        # Fibonacci-sphere fallback.
        i = np.arange(n, dtype=np.float64)
        golden = (1.0 + np.sqrt(5.0)) / 2.0
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        phi = 2.0 * np.pi * i / golden
        pts = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])

    pts = pts - np.mean(pts, axis=0, keepdims=True)
    rmax = np.max(np.linalg.norm(pts, axis=1))
    if rmax > 0:
        pts = pts / rmax

    return pts.astype(np.float64)


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """
    Uniform random 3D rotation matrix using a random unit quaternion.
    """
    u1, u2, u3 = rng.random(3)

    q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)

    return np.array([
        [1 - 2 * (q3*q3 + q4*q4), 2 * (q2*q3 - q1*q4),     2 * (q2*q4 + q1*q3)],
        [2 * (q2*q3 + q1*q4),     1 - 2 * (q2*q2 + q4*q4), 2 * (q3*q4 - q1*q2)],
        [2 * (q2*q4 - q1*q3),     2 * (q3*q4 + q1*q2),     1 - 2 * (q2*q2 + q3*q3)],
    ], dtype=np.float64)


def local_spacing(coords: np.ndarray, k: int = 2) -> np.ndarray:
    """
    Local parent-particle spacing from k-th nearest neighbour.
    k=2 means nearest non-self neighbour.
    """
    n = len(coords)
    if n < 2:
        return np.ones(n, dtype=np.float64)

    kk = min(max(k, 2), n)
    tree = cKDTree(coords)
    d, _ = tree.query(coords, k=kk)

    if d.ndim == 1:
        spacing = np.full(n, np.max(d), dtype=np.float64)
    else:
        spacing = d[:, kk - 1]

    good = np.isfinite(spacing) & (spacing > 0)
    fallback = np.median(spacing[good]) if np.any(good) else 1.0
    spacing = np.where(good, spacing, fallback)

    return spacing


def recompute_hsml(coords: np.ndarray, des_ngb: int = 64) -> np.ndarray:
    if len(coords) < 2:
        return np.zeros(len(coords), dtype=np.float64)

    kk = min(des_ngb + 1, len(coords))
    tree = cKDTree(coords)
    d, _ = tree.query(coords, k=kk)

    if d.ndim == 1:
        return np.full(len(coords), np.max(d), dtype=np.float64)

    return np.asarray(d[:, -1], dtype=np.float64)


# ============================================================
# Splitting
# ============================================================

def compute_split_factor_from_target(
    median_mass: float,
    default_factor: int,
    target_mass_code: Optional[float],
    max_factor: int,
) -> int:
    if target_mass_code is None:
        return max(1, int(default_factor))

    if target_mass_code <= 0:
        raise ValueError("target_mass_code must be positive.")

    factor = int(np.ceil(median_mass / target_mass_code))
    factor = max(1, min(factor, int(max_factor)))
    return factor


def split_component(
    ps: ParticleSet,
    ptype: int,
    factor: int,
    rng: np.random.Generator,
    min_split_radius_kpc: float,
    collisionless_jitter_frac_spacing: float,
    gas_jitter_frac_hsml: float,
    gas_jitter_frac_spacing: float,
    parent_spacing_k: int,
    rotate_each_parent: bool = True,
    velocity_jitter_frac: float = 0.0,
    softening_kpc: Optional[float] = None,
    max_radius_frac_softening: Optional[float] = None,
    des_ngb: int = 64,
) -> ParticleSet:
    """
    Split one particle type.

    For ptype 0, split radius is based primarily on parent hsml.
    For collisionless types, split radius is based on local particle spacing.
    """
    if factor <= 1:
        return copy_particle_set(ps)

    n_old = len(ps.coords)
    n_new = n_old * factor
    pattern0 = zero_mean_pattern(factor)

    spacing = local_spacing(ps.coords, k=parent_spacing_k)

    if ptype == 0:
        if ps.hsml is not None:
            radius = gas_jitter_frac_hsml * np.maximum(ps.hsml, min_split_radius_kpc)
            # Guard against unrealistically tiny hsml.
            radius = np.maximum(radius, min_split_radius_kpc)
        else:
            radius = np.maximum(gas_jitter_frac_spacing * spacing, min_split_radius_kpc)
    else:
        radius = np.maximum(collisionless_jitter_frac_spacing * spacing, min_split_radius_kpc)

    if softening_kpc is not None and max_radius_frac_softening is not None:
        radius = np.minimum(radius, max_radius_frac_softening * softening_kpc)
        radius = np.maximum(radius, min_split_radius_kpc)

    coords_new = np.empty((n_new, 3), dtype=np.float64)

    for i in range(n_old):
        if rotate_each_parent:
            R = random_rotation_matrix(rng)
            pattern = pattern0 @ R.T
        else:
            pattern = pattern0

        sl = slice(i * factor, (i + 1) * factor)
        coords_new[sl] = ps.coords[i][None, :] + radius[i] * pattern

    vels_new = np.repeat(ps.vels, factor, axis=0)

    if velocity_jitter_frac > 0:
        # Conservative optional zero-mean velocity perturbation.
        # Off by default. This should usually remain zero for production ICs.
        sigv = np.std(ps.vels, axis=0)
        dv = rng.normal(size=(n_old, factor, 3)) * sigv[None, None, :]
        dv -= np.mean(dv, axis=1, keepdims=True)
        vels_new += velocity_jitter_frac * dv.reshape(n_new, 3)

    masses_new = np.repeat(ps.masses / factor, factor)
    ids_new = np.arange(1, n_new + 1, dtype=np.uint64)

    extras: Dict[str, np.ndarray] = {}
    for key, value in ps.extras.items():
        if len(value) == n_old:
            extras[key] = np.repeat(value, factor, axis=0)

    extras["ParentParticleIDs"] = np.repeat(ps.ids, factor)
    extras["ParentIndex"] = np.repeat(np.arange(n_old, dtype=np.int64), factor)
    extras["SplitRadiusKpc"] = np.repeat(radius, factor)

    out = ParticleSet(
        coords=coords_new,
        vels=vels_new,
        masses=masses_new,
        ids=ids_new,
        extras=extras,
    )

    if ptype == 0:
        if ps.u is None:
            raise ValueError("Gas splitting requires InternalEnergy.")
        out.u = np.repeat(ps.u, factor)

        if ps.metal is not None:
            out.metal = np.repeat(ps.metal, factor)

        # Density should be recomputed by Gadget. Do not copy parent density.
        out.rho = None

        # Recompute smoothing length after splitting.
        out.hsml = recompute_hsml(out.coords, des_ngb=des_ngb)

    return out


# ============================================================
# Diagnostics
# ============================================================

def component_summary(ps: Optional[ParticleSet]) -> Dict[str, float]:
    if ps is None:
        return {
            "N": 0,
            "Mtot_code": 0.0,
            "m_median_code": np.nan,
            "m_min_code": np.nan,
            "m_max_code": np.nan,
        }

    return {
        "N": int(len(ps.coords)),
        "Mtot_code": float(np.sum(ps.masses)),
        "m_median_code": float(np.median(ps.masses)),
        "m_min_code": float(np.min(ps.masses)),
        "m_max_code": float(np.max(ps.masses)),
    }


def degeneracy_check(coords: np.ndarray, k: int = 5) -> Dict[str, float]:
    if len(coords) < k:
        return {
            "N": int(len(coords)),
            "min_nn_kpc": np.nan,
            "min_4th_kpc": np.nan,
            "n_4th_lt_1e-12": 0,
            "n_4th_lt_1e-9": 0,
            "n_4th_lt_1e-6": 0,
            "n_4th_lt_1e-4": 0,
            "n_4th_lt_1e-3": 0,
        }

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


def nn_spacing_stats(coords: np.ndarray, maxn: int = 50000, seed: int = 123) -> Dict[str, float]:
    if len(coords) < 2:
        return {}

    rng = np.random.default_rng(seed)
    if len(coords) > maxn:
        idx = np.sort(rng.choice(len(coords), size=maxn, replace=False))
        x = coords[idx]
    else:
        x = coords

    tree = cKDTree(x)
    d, _ = tree.query(x, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]

    if len(nn) == 0:
        return {}

    return {
        "N_sample": int(len(nn)),
        "p01_kpc": float(np.percentile(nn, 1)),
        "p10_kpc": float(np.percentile(nn, 10)),
        "p50_kpc": float(np.percentile(nn, 50)),
        "p90_kpc": float(np.percentile(nn, 90)),
        "p99_kpc": float(np.percentile(nn, 99)),
    }


def recommended_softening_from_spacing(
    ps: ParticleSet,
    ptype: int,
    coeff: float,
    floor_kpc: float,
    ceil_frac_p90: float = 0.8,
) -> Optional[float]:
    st = nn_spacing_stats(ps.coords)
    if not st:
        return None
    eps = coeff * st["p50_kpc"]
    eps = max(eps, floor_kpc)
    eps = min(eps, ceil_frac_p90 * st["p90_kpc"])
    return float(eps)


def print_report(title: str, data: Dict[int, ParticleSet]) -> Dict[str, Dict[str, float]]:
    print(f"\n{title}")
    report: Dict[str, Dict[str, float]] = {}

    for ptype, name in [(0, "gas"), (1, "dm"), (4, "stars"), (5, "bh")]:
        if ptype not in data:
            continue

        ps = data[ptype]
        summ = component_summary(ps)
        deg = degeneracy_check(ps.coords)
        st = nn_spacing_stats(ps.coords)

        merged = {}
        merged.update(summ)
        merged.update({f"deg_{k}": v for k, v in deg.items()})
        merged.update({f"nn_{k}": v for k, v in st.items()})

        report[name] = merged

        print(
            f"  {name:>5s}: "
            f"N={summ['N']:9d} "
            f"Mtot={summ['Mtot_code']:.6e} "
            f"mmed={summ['m_median_code']:.6e} "
            f"minNN={deg['min_nn_kpc']:.3e} "
            f"min4th={deg['min_4th_kpc']:.3e} "
            f"N4<1e-12={deg['n_4th_lt_1e-12']}"
        )

    return report


def print_mass_ratio_report(data: Dict[int, ParticleSet]) -> Dict[str, float]:
    out: Dict[str, float] = {}

    gas = data.get(0)
    dm = data.get(1)
    stars = data.get(4)

    print("\nMass ratios")
    if dm is not None and gas is not None:
        r = float(np.median(dm.masses) / np.median(gas.masses))
        out["mDM_over_mgas"] = r
        print(f"  mDM/mgas  = {r:.4f}")

    if dm is not None and stars is not None:
        r = float(np.median(dm.masses) / np.median(stars.masses))
        out["mDM_over_mstar"] = r
        print(f"  mDM/mstar = {r:.4f}")

    if gas is not None and stars is not None:
        r = float(np.median(gas.masses) / np.median(stars.masses))
        out["mgas_over_mstar"] = r
        print(f"  mgas/mstar = {r:.4f}")

    return out


# ============================================================
# Build
# ============================================================

def build(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    with h5py.File(input_path, "r") as fin:
        data: Dict[int, ParticleSet] = {}

        for ptype in [0, 1, 4, 5]:
            ps = read_particle_set(fin, ptype)
            if ps is not None:
                data[ptype] = ps

        input_report = print_report("Input components", data)
        input_ratios = print_mass_ratio_report(data)

        if not args.no_recenter:
            center, vbulk = recenter(data, center_ptype=args.center_ptype)
            print("\nRecentering")
            print(f"  center removed = {center}")
            print(f"  vbulk removed  = {vbulk}")
        else:
            center = np.zeros(3)
            vbulk = np.zeros(3)
            print("\nNo recentering applied.")

        # Target mass in code units.
        target_mass_code = None
        if args.target_mass_code is not None:
            target_mass_code = args.target_mass_code
        elif args.target_mass_msun is not None:
            target_mass_code = args.target_mass_msun / args.mass_unit_msun

        out: Dict[int, ParticleSet] = {}

        # Determine split factors.
        split_factors: Dict[int, int] = {}
        for ptype, default_factor in [
            (0, args.split_gas),
            (1, args.split_dm),
            (4, args.split_stars),
        ]:
            if ptype not in data:
                continue

            med = float(np.median(data[ptype].masses))
            split_factors[ptype] = compute_split_factor_from_target(
                med,
                default_factor=default_factor,
                target_mass_code=target_mass_code,
                max_factor=args.max_split_factor,
            )

        print("\nSplit factors")
        for ptype, name in [(0, "gas"), (1, "dm"), (4, "stars")]:
            if ptype in split_factors:
                print(f"  {name:>5s}: {split_factors[ptype]}")

        # Split/copy components.
        if 0 in data:
            out[0] = split_component(
                data[0],
                ptype=0,
                factor=split_factors.get(0, 1),
                rng=rng,
                min_split_radius_kpc=args.min_split_radius_kpc,
                collisionless_jitter_frac_spacing=args.collisionless_jitter_frac_spacing,
                gas_jitter_frac_hsml=args.gas_jitter_frac_hsml,
                gas_jitter_frac_spacing=args.gas_jitter_frac_spacing,
                parent_spacing_k=args.parent_spacing_k,
                rotate_each_parent=not args.no_random_rotation,
                velocity_jitter_frac=0.0,
                softening_kpc=args.softening_gas_kpc,
                max_radius_frac_softening=args.max_split_radius_frac_softening,
                des_ngb=args.des_ngb,
            )

            if args.recompute_gas_hsml:
                out[0].hsml = recompute_hsml(out[0].coords, des_ngb=args.des_ngb)

            if args.drop_density:
                out[0].rho = None

        if 1 in data:
            out[1] = split_component(
                data[1],
                ptype=1,
                factor=split_factors.get(1, 1),
                rng=rng,
                min_split_radius_kpc=args.min_split_radius_kpc,
                collisionless_jitter_frac_spacing=args.collisionless_jitter_frac_spacing,
                gas_jitter_frac_hsml=args.gas_jitter_frac_hsml,
                gas_jitter_frac_spacing=args.gas_jitter_frac_spacing,
                parent_spacing_k=args.parent_spacing_k,
                rotate_each_parent=not args.no_random_rotation,
                velocity_jitter_frac=args.collisionless_velocity_jitter_frac,
                softening_kpc=args.softening_dm_kpc,
                max_radius_frac_softening=args.max_split_radius_frac_softening,
                des_ngb=args.des_ngb,
            )

        if 4 in data:
            out[4] = split_component(
                data[4],
                ptype=4,
                factor=split_factors.get(4, 1),
                rng=rng,
                min_split_radius_kpc=args.min_split_radius_kpc,
                collisionless_jitter_frac_spacing=args.collisionless_jitter_frac_spacing,
                gas_jitter_frac_hsml=args.gas_jitter_frac_hsml,
                gas_jitter_frac_spacing=args.gas_jitter_frac_spacing,
                parent_spacing_k=args.parent_spacing_k,
                rotate_each_parent=not args.no_random_rotation,
                velocity_jitter_frac=args.collisionless_velocity_jitter_frac,
                softening_kpc=args.softening_star_kpc,
                max_radius_frac_softening=args.max_split_radius_frac_softening,
                des_ngb=args.des_ngb,
            )

        if args.keep_bh and 5 in data:
            out[5] = copy_particle_set(data[5])

        output_report = print_report("Output components", out)
        output_ratios = print_mass_ratio_report(out)

        # Strict safety check for Gadget tree.
        for name, rep in output_report.items():
            if rep.get("deg_n_4th_lt_1e-12", 0) > 0:
                raise RuntimeError(
                    f"{name} still has near-identical coordinates at <1e-12 kpc. "
                    "Increase --min-split-radius-kpc or start from the original non-split IC."
                )

        # Softening suggestions.
        softening_recommendation: Dict[str, float] = {}
        if 0 in out:
            eps = recommended_softening_from_spacing(out[0], 0, coeff=0.20, floor_kpc=0.005)
            if eps is not None:
                softening_recommendation["eps_gas_min_kpc"] = eps

        if 1 in out:
            eps = recommended_softening_from_spacing(out[1], 1, coeff=0.50, floor_kpc=0.010)
            if eps is not None:
                softening_recommendation["eps_dm_kpc"] = eps

        if 4 in out:
            eps = recommended_softening_from_spacing(out[4], 4, coeff=0.30, floor_kpc=0.005)
            if eps is not None:
                softening_recommendation["eps_star_kpc"] = eps

        print("\nSoftening suggestions from output spacing")
        for key, val in softening_recommendation.items():
            print(f"  {key}: {val:.5f} kpc")

        with h5py.File(output_path, "w") as fout:
            copy_header(fin, fout)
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
                        write_density=not args.drop_density,
                    )

            update_header_counts(fout)

            meta = fout.create_group("IC_ZOOM_Info")
            meta.attrs["Generator"] = "build_stable_subhalo_ic_ZOOM.py"
            meta.attrs["Seed"] = int(args.seed)
            meta.attrs["CenterPType"] = int(args.center_ptype)
            meta.attrs["NoRecenter"] = int(args.no_recenter)
            meta.attrs["CenterRemoved"] = center
            meta.attrs["BulkVelocityRemoved"] = vbulk
            meta.attrs["SplitGas"] = int(split_factors.get(0, 1))
            meta.attrs["SplitDM"] = int(split_factors.get(1, 1))
            meta.attrs["SplitStars"] = int(split_factors.get(4, 1))
            meta.attrs["TargetMassCode"] = -1.0 if target_mass_code is None else float(target_mass_code)
            meta.attrs["MinSplitRadiusKpc"] = float(args.min_split_radius_kpc)
            meta.attrs["GasJitterFracHsml"] = float(args.gas_jitter_frac_hsml)
            meta.attrs["CollisionlessJitterFracSpacing"] = float(args.collisionless_jitter_frac_spacing)
            meta.attrs["InputReportJSON"] = json.dumps(input_report)
            meta.attrs["OutputReportJSON"] = json.dumps(output_report)
            meta.attrs["InputMassRatiosJSON"] = json.dumps(input_ratios)
            meta.attrs["OutputMassRatiosJSON"] = json.dumps(output_ratios)
            meta.attrs["SofteningRecommendationJSON"] = json.dumps(softening_recommendation)

    print(f"\nWrote output IC: {output_path}")
    print("\nNext steps:")
    print("  1. Run your coordinate-degeneracy check on the output.")
    print("  2. Run the dwarf in isolation for 0.5-1.0 Gyr.")
    print("  3. Compare Mstar, Mgas, MDM, rhalf_star, and density profiles.")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zoom-style particle splitting for a Gadget/TNG dwarf IC."
    )

    parser.add_argument("input", help="Original non-split HDF5 IC")
    parser.add_argument("output", help="Output HDF5 IC")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-ptype", type=int, default=4)
    parser.add_argument("--no-recenter", action="store_true")
    parser.add_argument("--box-size", type=float, default=None)
    parser.add_argument("--keep-bh", action="store_true")
    parser.add_argument("--drop-density", action="store_true", default=True)
    parser.add_argument("--keep-density", dest="drop_density", action="store_false")
    parser.add_argument("--keep-original-particle-ids", action="store_true")

    # Direct split factors. Defaults are tuned for the user's current dwarf.
    parser.add_argument("--split-gas", type=int, default=2)
    parser.add_argument("--split-dm", type=int, default=8)
    parser.add_argument("--split-stars", type=int, default=2)

    # Optional target mass mode.
    parser.add_argument("--target-mass-code", type=float, default=None)
    parser.add_argument("--target-mass-msun", type=float, default=None)
    parser.add_argument("--mass-unit-msun", type=float, default=1.0e10)
    parser.add_argument("--max-split-factor", type=int, default=16)

    # Geometry.
    parser.add_argument("--min-split-radius-kpc", type=float, default=0.002)
    parser.add_argument("--collisionless-jitter-frac-spacing", type=float, default=0.03)
    parser.add_argument("--gas-jitter-frac-hsml", type=float, default=0.20)
    parser.add_argument("--gas-jitter-frac-spacing", type=float, default=0.05)
    parser.add_argument("--parent-spacing-k", type=int, default=2)
    parser.add_argument("--no-random-rotation", action="store_true")

    # Velocity perturbations: off by default.
    parser.add_argument("--collisionless-velocity-jitter-frac", type=float, default=0.0)

    # Optional caps from softenings.
    parser.add_argument("--softening-gas-kpc", type=float, default=None)
    parser.add_argument("--softening-dm-kpc", type=float, default=None)
    parser.add_argument("--softening-star-kpc", type=float, default=None)
    parser.add_argument("--max-split-radius-frac-softening", type=float, default=None)

    # Gas.
    parser.add_argument("--des-ngb", type=int, default=64)
    parser.add_argument("--recompute-gas-hsml", action="store_true", default=True)
    parser.add_argument("--no-recompute-gas-hsml", dest="recompute_gas_hsml", action="store_false")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args)


if __name__ == "__main__":
    main()
