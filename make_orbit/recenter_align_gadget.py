#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 10:01:48 2026

@author: abhner
"""

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np


def get_mass_array(f, ptype):
    """
    Return mass array for a given particle type.
    Uses Masses dataset if present, otherwise Header/MassTable[ptype].
    """
    gname = f"PartType{ptype}"
    if gname not in f:
        return None

    grp = f[gname]
    n = grp["Coordinates"].shape[0]

    if "Masses" in grp:
        return np.asarray(grp["Masses"][:], dtype=np.float64)

    mass_table = f["Header"].attrs.get("MassTable", None)
    if mass_table is None:
        raise ValueError(f"No Masses dataset and no Header/MassTable for {gname}.")

    m0 = float(mass_table[ptype])
    if m0 <= 0:
        raise ValueError(f"MassTable[{ptype}] <= 0 and no Masses dataset in {gname}.")

    return np.full(n, m0, dtype=np.float64)


def compute_com(pos, mass):
    return np.sum(pos * mass[:, None], axis=0) / np.sum(mass)


def compute_vcom(vel, mass):
    return np.sum(vel * mass[:, None], axis=0) / np.sum(mass)


def compute_angular_momentum(pos, vel, mass, com, vcom):
    rrel = pos - com[None, :]
    vrel = vel - vcom[None, :]
    L = np.sum(np.cross(rrel, mass[:, None] * vrel), axis=0)
    return L


def CartesianToRotated(pos, vel, angmom, decimals=10):
    """Cartesian components in frame where 
       the 3rd axis is aligned with the angular momentum vector 
       
    arguments:
        pos: positions ([N,3] array)
        vel: velocities ([N,3] array)
        angmom: angular momentum ([N,3] array)
        
    source:
        Abhner Pinto de Almeida
    """
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    angmom = np.asarray(angmom, dtype=np.float64)

    J = np.linalg.norm(angmom)
    if J == 0:
        raise ValueError("Angular momentum is zero; cannot define rotation.")

    jx, jy, jz = angmom / J

    costheta = np.clip(jz, -1.0, 1.0)
    theta = np.arccos(costheta)
    sintheta = np.sin(theta)

    if np.isclose(sintheta, 0.0, atol=1e-14):
        if costheta > 0:
            matrix = np.eye(3)
        else:
            # 180-degree rotation around x-axis
            matrix = np.array([
                [1.0,  0.0,  0.0],
                [0.0, -1.0,  0.0],
                [0.0,  0.0, -1.0]
            ], dtype=np.float64)
    else:
        sinphi = jy / sintheta
        cosphi = jx / sintheta

        matrix = np.array([
            [costheta*cosphi,  costheta*sinphi, -sintheta],
            [-sinphi,          cosphi,           0.0],
            [sintheta*cosphi,  sintheta*sinphi,  costheta]
        ], dtype=np.float64)

    POS = (matrix @ pos.T).T
    VEL = (matrix @ vel.T).T

    if decimals is not None:
        POS = np.around(POS, decimals=decimals)
        VEL = np.around(VEL, decimals=decimals)

    return POS, VEL, matrix


def load_reference_particles(f, ref_ptypes, rmax=None):
    """
    Load particles used to define COM, VCOM, and L.
    """
    pos_all = []
    vel_all = []
    mass_all = []

    for pt in ref_ptypes:
        gname = f"PartType{pt}"
        if gname not in f:
            continue

        grp = f[gname]
        if "Coordinates" not in grp or "Velocities" not in grp:
            continue

        pos = np.asarray(grp["Coordinates"][:], dtype=np.float64)
        vel = np.asarray(grp["Velocities"][:], dtype=np.float64)
        mass = get_mass_array(f, pt)

        if len(pos) == 0:
            continue

        pos_all.append(pos)
        vel_all.append(vel)
        mass_all.append(mass)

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
        pos = pos[mask]
        vel = vel[mask]
        mass = mass[mask]

    return pos, vel, mass


def transform_gadget_file(input_file, output_file, ref_ptypes=(4,), rmax=None, decimals=10):
    """
    Create a transformed copy of a Gadget4 HDF5 file:
    - origin at COM
    - velocities in COM rest frame
    - angular momentum aligned with z-axis
    """
    input_file = Path(input_file)
    output_file = Path(output_file)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    shutil.copy2(input_file, output_file)

    with h5py.File(output_file, "r+") as f:
        pos_ref, vel_ref, mass_ref = load_reference_particles(f, ref_ptypes, rmax=rmax)

        com = compute_com(pos_ref, mass_ref)
        vcom = compute_vcom(vel_ref, mass_ref)
        L = compute_angular_momentum(pos_ref, vel_ref, mass_ref, com, vcom)

        if np.linalg.norm(L) == 0:
            raise ValueError("Computed angular momentum is zero; cannot align with z-axis.")

        for pt in range(6):
            gname = f"PartType{pt}"
            if gname not in f:
                continue

            grp = f[gname]
            if "Coordinates" not in grp or "Velocities" not in grp:
                continue

            coords = np.asarray(grp["Coordinates"][:], dtype=np.float64)
            vels = np.asarray(grp["Velocities"][:], dtype=np.float64)

            coords_shifted = coords - com[None, :]
            vels_shifted = vels - vcom[None, :]

            coords_rot, vels_rot, matrix = CartesianToRotated(
                coords_shifted, vels_shifted, L, decimals=decimals
            )

            grp["Coordinates"][:] = coords_rot
            grp["Velocities"][:] = vels_rot

        # Save metadata
        hdr = f["Header"].attrs
        hdr["COM_Original"] = com
        hdr["VCOM_Original"] = vcom
        hdr["L_Original"] = L
        hdr["L_Original_Norm"] = np.linalg.norm(L)
        hdr["AlignmentTypes"] = np.array(ref_ptypes, dtype=np.int32)
        if rmax is not None:
            hdr["AlignmentRmax"] = float(rmax)
        hdr["RotationMatrix"] = matrix

    return com, vcom, L, matrix


def main():
    parser = argparse.ArgumentParser(
        description="Recenter a Gadget4 HDF5 galaxy file and align angular momentum with z-axis."
    )
    parser.add_argument("input", help="Input Gadget4 HDF5 file")
    parser.add_argument("output", help="Output transformed Gadget4 HDF5 file")
    parser.add_argument(
        "--types",
        nargs="+",
        type=int,
        default=[4],
        help="Particle types used to define COM and angular momentum (default: 4)"
    )
    parser.add_argument(
        "--rmax",
        type=float,
        default=None,
        help="Optional radial cut for the reference particles"
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=10,
        help="Round transformed coordinates/velocities to this many decimals"
    )

    args = parser.parse_args()

    com, vcom, L, matrix = transform_gadget_file(
        args.input,
        args.output,
        ref_ptypes=tuple(args.types),
        rmax=args.rmax,
        decimals=args.decimals
    )

    print("\nTransformation complete.")
    print(f"Input file : {args.input}")
    print(f"Output file: {args.output}")
    print(f"Reference particle types: {args.types}")
    if args.rmax is not None:
        print(f"rmax used: {args.rmax}")

    print("\nOriginal COM:")
    print(com)

    print("\nOriginal bulk velocity:")
    print(vcom)

    print("\nOriginal angular momentum:")
    print(L)

    print("\nRotation matrix:")
    print(matrix)


if __name__ == "__main__":
    main()