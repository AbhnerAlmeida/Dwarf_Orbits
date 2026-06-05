from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .particles import ParticleSet


def mass_weighted_mean(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    mtot = float(np.sum(m))
    if mtot <= 0:
        return np.zeros(x.shape[1], dtype=np.float64)
    return np.sum(x * m[:, None], axis=0) / mtot


def compute_com(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return mass_weighted_mean(pos, mass)


def compute_vcom(vel: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return mass_weighted_mean(vel, mass)


def recenter(data: Dict[int, ParticleSet], center_ptype: Optional[int] = 4) -> tuple[np.ndarray, np.ndarray]:
    if center_ptype is not None and center_ptype in data and data[center_ptype].n > 0:
        ref = data[center_ptype]
        center = mass_weighted_mean(ref.coords, ref.masses)
        vbulk = mass_weighted_mean(ref.vels, ref.masses)
    else:
        coords = np.concatenate([ps.coords for ps in data.values() if ps.n > 0], axis=0)
        vels = np.concatenate([ps.vels for ps in data.values() if ps.n > 0], axis=0)
        masses = np.concatenate([ps.masses for ps in data.values() if ps.n > 0], axis=0)
        center = mass_weighted_mean(coords, masses)
        vbulk = mass_weighted_mean(vels, masses)
    for ps in data.values():
        ps.coords = ps.coords - center[None, :]
        ps.vels = ps.vels - vbulk[None, :]
    return center, vbulk


def nearest_image_delta(delta: np.ndarray, box_size: float) -> np.ndarray:
    return delta - np.round(delta / box_size) * box_size


def unwrap_tng_relative_to_subhalo(coords_ckpc_h: np.ndarray, subpos_ckpc_h: np.ndarray, box_ckpc_h: float, a: float, h: float) -> np.ndarray:
    """Return positions relative to the subhalo in physical kpc."""
    delta_ckpc_h = nearest_image_delta(np.asarray(coords_ckpc_h) - np.asarray(subpos_ckpc_h)[None, :], box_ckpc_h)
    return (a / h) * delta_ckpc_h


def choose_isolated_box(data: Dict[int, ParticleSet], pad_frac: float = 0.10, pad_min_kpc: float = 2.0) -> tuple[float, float]:
    valid = [ps.coords for ps in data.values() if ps.n > 0]
    if not valid:
        raise ValueError("No particles available for box-size estimate.")
    coords = np.vstack(valid)
    r = np.linalg.norm(coords, axis=1)
    rmax = float(np.max(r))
    half = rmax * (1.0 + pad_frac) + pad_min_kpc
    return 2.0 * half, rmax


def compute_angular_momentum(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, com: np.ndarray, vcom: np.ndarray) -> np.ndarray:
    rrel = pos - com[None, :]
    vrel = vel - vcom[None, :]
    return np.sum(np.cross(rrel, mass[:, None] * vrel), axis=0)


def rotation_matrix_to_z(angmom: np.ndarray) -> np.ndarray:
    L = np.asarray(angmom, dtype=np.float64)
    norm = float(np.linalg.norm(L))
    if norm == 0:
        raise ValueError("Angular momentum is zero; cannot define rotation.")
    jx, jy, jz = L / norm
    costheta = np.clip(jz, -1.0, 1.0)
    theta = np.arccos(costheta)
    sintheta = np.sin(theta)
    if np.isclose(sintheta, 0.0, atol=1e-14):
        if costheta > 0:
            return np.eye(3)
        return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    sinphi = jy / sintheta
    cosphi = jx / sintheta
    return np.array([
        [costheta * cosphi, costheta * sinphi, -sintheta],
        [-sinphi, cosphi, 0.0],
        [sintheta * cosphi, sintheta * sinphi, costheta],
    ], dtype=np.float64)


def select_reference_particles(data: Dict[int, ParticleSet], ref_ptypes: Iterable[int], rmax: Optional[float] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_all = []
    vel_all = []
    mass_all = []
    for ptype in ref_ptypes:
        if ptype not in data:
            continue
        ps = data[ptype]
        pos_all.append(ps.coords)
        vel_all.append(ps.vels)
        mass_all.append(ps.masses)
    if not pos_all:
        raise ValueError("No particles found for the selected reference particle types.")
    pos = np.concatenate(pos_all, axis=0)
    vel = np.concatenate(vel_all, axis=0)
    mass = np.concatenate(mass_all, axis=0)
    if rmax is not None:
        com0 = compute_com(pos, mass)
        rr = np.linalg.norm(pos - com0[None, :], axis=1)
        mask = rr <= rmax
        if np.count_nonzero(mask) == 0:
            raise ValueError(f"No reference particles remain within rmax={rmax}.")
        pos, vel, mass = pos[mask], vel[mask], mass[mask]
    return pos, vel, mass


def align_angular_momentum_to_z(data: Dict[int, ParticleSet], ref_ptypes: Iterable[int] = (4,), rmax: Optional[float] = None, decimals: Optional[int] = 10) -> dict:
    pos_ref, vel_ref, mass_ref = select_reference_particles(data, ref_ptypes, rmax=rmax)
    com = compute_com(pos_ref, mass_ref)
    vcom = compute_vcom(vel_ref, mass_ref)
    L = compute_angular_momentum(pos_ref, vel_ref, mass_ref, com, vcom)
    matrix = rotation_matrix_to_z(L)
    for ps in data.values():
        coords = (matrix @ (ps.coords - com[None, :]).T).T
        vels = (matrix @ (ps.vels - vcom[None, :]).T).T
        if decimals is not None:
            coords = np.around(coords, decimals=decimals)
            vels = np.around(vels, decimals=decimals)
        ps.coords = coords
        ps.vels = vels
    return {"COM_Original": com, "VCOM_Original": vcom, "L_Original": L, "L_Original_Norm": float(np.linalg.norm(L)), "RotationMatrix": matrix}


def zero_mean_pattern(n: int) -> np.ndarray:
    if n <= 1:
        pts = np.zeros((1, 3), dtype=np.float64)
    elif n == 2:
        pts = np.array([[1, 0, 0], [-1, 0, 0]], dtype=np.float64)
    elif n == 3:
        pts = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0, 0.0], [-0.5, -np.sqrt(3.0) / 2.0, 0.0]], dtype=np.float64)
    elif n == 4:
        pts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    elif n == 5:
        pts = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0, 0.0], [-0.5, -np.sqrt(3.0) / 2.0, 0.0]], dtype=np.float64)
    elif n == 6:
        pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    elif n == 8:
        pts = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]], dtype=np.float64)
    else:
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
    u1, u2, u3 = rng.random(3)
    q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)
    return np.array([
        [1 - 2 * (q3*q3 + q4*q4), 2 * (q2*q3 - q1*q4), 2 * (q2*q4 + q1*q3)],
        [2 * (q2*q3 + q1*q4), 1 - 2 * (q2*q2 + q4*q4), 2 * (q3*q4 - q1*q2)],
        [2 * (q2*q4 - q1*q3), 2 * (q3*q4 + q1*q2), 1 - 2 * (q2*q2 + q3*q3)],
    ], dtype=np.float64)
