from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from .geometry import random_rotation_matrix, zero_mean_pattern
from .particles import ParticleSet


def local_spacing(coords: np.ndarray, k: int = 2) -> np.ndarray:
    n = len(coords)
    if n < 2:
        return np.ones(n, dtype=np.float64)
    kk = min(max(k, 2), n)
    d, _ = cKDTree(coords).query(coords, k=kk)
    spacing = d[:, kk - 1] if d.ndim > 1 else np.full(n, np.max(d), dtype=np.float64)
    good = np.isfinite(spacing) & (spacing > 0)
    fallback = float(np.median(spacing[good])) if np.any(good) else 1.0
    return np.where(good, spacing, fallback)


def recompute_hsml(coords: np.ndarray, des_ngb: int = 64) -> np.ndarray:
    n = len(coords)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    kk = min(des_ngb + 1, n)
    d, _ = cKDTree(coords).query(coords, k=kk)
    if d.ndim == 1:
        return np.full(n, np.max(d), dtype=np.float64)
    return np.asarray(d[:, -1], dtype=np.float64)


def compute_split_factor_from_target(median_mass: float, default_factor: int, target_mass: Optional[float], max_factor: int) -> int:
    if target_mass is None:
        return max(1, int(default_factor))
    if target_mass <= 0:
        raise ValueError("target_mass must be positive.")
    return max(1, min(int(np.ceil(median_mass / target_mass)), int(max_factor)))


def compute_downsample_factor_from_target(median_mass: float, target_mass: Optional[float], max_factor: int) -> int:
    if target_mass is None or target_mass <= median_mass:
        return 1
    return max(1, min(int(np.floor(target_mass / median_mass)), int(max_factor)))


def split_component(
    ps: ParticleSet,
    ptype: int,
    factor: int,
    rng: np.random.Generator,
    min_split_radius_kpc: float = 0.002,
    collisionless_jitter_frac_spacing: float = 0.03,
    gas_jitter_frac_hsml: float = 0.20,
    gas_jitter_frac_spacing: float = 0.05,
    parent_spacing_k: int = 2,
    rotate_each_parent: bool = True,
    velocity_jitter_frac: float = 0.0,
    softening_kpc: Optional[float] = None,
    max_radius_frac_softening: Optional[float] = None,
    des_ngb: int = 64,
) -> ParticleSet:
    if factor <= 1:
        return ps.copy()
    n_old = ps.n
    n_new = n_old * factor
    pattern0 = zero_mean_pattern(factor)
    spacing = local_spacing(ps.coords, k=parent_spacing_k)

    if ptype == 0:
        if ps.hsml is not None:
            radius = gas_jitter_frac_hsml * np.maximum(ps.hsml, min_split_radius_kpc)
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
        pattern = pattern0 @ random_rotation_matrix(rng).T if rotate_each_parent else pattern0
        sl = slice(i * factor, (i + 1) * factor)
        coords_new[sl] = ps.coords[i][None, :] + radius[i] * pattern

    vels_new = np.repeat(ps.vels, factor, axis=0)
    if velocity_jitter_frac > 0:
        sigv = np.std(ps.vels, axis=0)
        dv = rng.normal(size=(n_old, factor, 3)) * sigv[None, None, :]
        dv -= np.mean(dv, axis=1, keepdims=True)
        vels_new += velocity_jitter_frac * dv.reshape(n_new, 3)

    extras: Dict[str, np.ndarray] = {key: np.repeat(value, factor, axis=0) for key, value in ps.extras.items() if len(value) == n_old}
    extras["ParentParticleIDs"] = np.repeat(ps.ids, factor)
    extras["ParentIndex"] = np.repeat(np.arange(n_old, dtype=np.int64), factor)
    extras["SplitRadiusKpc"] = np.repeat(radius, factor)

    out = ParticleSet(
        coords=coords_new,
        vels=vels_new,
        masses=np.repeat(ps.masses / factor, factor),
        ids=np.arange(1, n_new + 1, dtype=np.uint64),
        extras=extras,
    )
    if ptype == 0:
        if ps.u is None:
            raise ValueError("Gas splitting requires InternalEnergy.")
        out.u = np.repeat(ps.u, factor)
        out.metal = None if ps.metal is None else np.repeat(ps.metal, factor)
        out.rho = None
        out.hsml = recompute_hsml(out.coords, des_ngb=des_ngb)
    return out


def downsample_component(ps: ParticleSet, factor: int, rng: np.random.Generator) -> ParticleSet:
    """Keep roughly 1/factor particles and rescale kept masses to preserve total mass.

    This is useful for controlled low-resolution tests. It is not equivalent to building
    lower-resolution cosmological ICs, because it does not regenerate the phase-space DF.
    """
    if factor <= 1 or ps.n <= 1:
        return ps.copy()
    n_keep = max(1, ps.n // int(factor))
    idx = np.sort(rng.choice(ps.n, size=n_keep, replace=False))
    scale = float(np.sum(ps.masses) / np.sum(ps.masses[idx]))
    extras = {k: np.asarray(v)[idx].copy() for k, v in ps.extras.items() if len(v) == ps.n}
    extras["DownsampleFactor"] = np.full(n_keep, int(factor), dtype=np.int32)
    out = ParticleSet(
        coords=ps.coords[idx].copy(),
        vels=ps.vels[idx].copy(),
        masses=(ps.masses[idx] * scale).copy(),
        ids=np.arange(1, n_keep + 1, dtype=np.uint64),
        extras=extras,
        u=None if ps.u is None else ps.u[idx].copy(),
        hsml=None if ps.hsml is None else ps.hsml[idx].copy(),
        rho=None if ps.rho is None else ps.rho[idx].copy(),
        metal=None if ps.metal is None else ps.metal[idx].copy(),
    )
    return out


def refine_data(
    data: Dict[int, ParticleSet],
    split_factors: Dict[int, int],
    downsample_factors: Optional[Dict[int, int]] = None,
    seed: int = 42,
    **split_kwargs,
) -> Dict[int, ParticleSet]:
    rng = np.random.default_rng(seed)
    downsample_factors = downsample_factors or {}
    out: Dict[int, ParticleSet] = {}
    for ptype, ps in data.items():
        sf = int(split_factors.get(ptype, 1))
        df = int(downsample_factors.get(ptype, 1))
        if sf > 1 and df > 1:
            raise ValueError(f"PartType{ptype}: cannot split and downsample at the same time.")
        if sf > 1:
            out[ptype] = split_component(ps, ptype=ptype, factor=sf, rng=rng, **split_kwargs)
        elif df > 1:
            out[ptype] = downsample_component(ps, factor=df, rng=rng)
        else:
            out[ptype] = ps.copy()
    return out
