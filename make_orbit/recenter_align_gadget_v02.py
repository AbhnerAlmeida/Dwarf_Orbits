#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
recenter_align_gadget_v02.py

Recenter a Gadget/Gadget-4 HDF5 IC/snapshot and align a chosen angular
momentum vector with the +z axis.

Typical DG001 usage
-------------------
Use all components to define the centre and bulk velocity, but use the stellar
component to define the disk orientation:

python recenter_align_gadget_v02.py \
    DG001.hdf5 \
    DG001_recentered_aligned.hdf5 \
    --center-types 0 1 4 \
    --align-types 4 \
    --mass-unit-to-msun 1e10

To reproduce the older behaviour, where the same particle types define COM,
VCOM and angular momentum:

python recenter_align_gadget_v02.py \
    DG001.hdf5 \
    DG001_recentered_aligned.hdf5 \
    --types 4

What the script does
--------------------
1. Copies the input file to the requested output file.
2. Computes COM and VCOM from --center-types.
3. Computes angular momentum from --align-types, measured around the COM/VCOM.
4. Subtracts COM and VCOM from every particle type present.
5. Rotates all Coordinates and Velocities so that L_align points along +z.
6. Writes the transformed Coordinates/Velocities back to the output HDF5 file.
7. Adds metadata to Header attributes and prints detailed diagnostics.

Units
-----
The file is transformed in native Gadget code units. The mass-unit option is
only used for the printed diagnostics in Msun.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np


PTYPE_NAMES = {
    0: "gas",
    1: "dm",
    2: "type2",
    3: "type3",
    4: "stars",
    5: "bh/type5",
}


def as_tuple_int(values: Optional[Sequence[int]], default: Tuple[int, ...]) -> Tuple[int, ...]:
    if values is None or len(values) == 0:
        return default
    return tuple(int(v) for v in values)


def get_mass_array(f: h5py.File, ptype: int) -> Optional[np.ndarray]:
    """Return particle masses in code units for a given PartType."""
    gname = f"PartType{ptype}"
    if gname not in f:
        return None

    grp = f[gname]
    if "Coordinates" not in grp:
        return None
    n = int(grp["Coordinates"].shape[0])

    if "Masses" in grp:
        return np.asarray(grp["Masses"][:], dtype=np.float64)

    if "Header" not in f or "MassTable" not in f["Header"].attrs:
        raise ValueError(f"No Masses dataset and no Header/MassTable for {gname}.")

    mass_table = np.asarray(f["Header"].attrs["MassTable"], dtype=np.float64)
    m0 = float(mass_table[ptype])
    if m0 <= 0:
        raise ValueError(f"MassTable[{ptype}] <= 0 and no Masses dataset in {gname}.")

    return np.full(n, m0, dtype=np.float64)


def component_exists(f: h5py.File, ptype: int) -> bool:
    gname = f"PartType{ptype}"
    return gname in f and "Coordinates" in f[gname] and "Velocities" in f[gname]


def read_component(f: h5py.File, ptype: int) -> Optional[Dict[str, np.ndarray]]:
    """Read one particle component from an open HDF5 file."""
    if not component_exists(f, ptype):
        return None

    g = f[f"PartType{ptype}"]
    pos = np.asarray(g["Coordinates"][:], dtype=np.float64)
    vel = np.asarray(g["Velocities"][:], dtype=np.float64)
    mass = get_mass_array(f, ptype)
    if mass is None:
        return None

    ids = np.asarray(g["ParticleIDs"][:], dtype=np.int64) if "ParticleIDs" in g else np.arange(1, len(pos) + 1)

    return {"pos": pos, "vel": vel, "mass": mass, "ids": ids}


def load_particles(
    f: h5py.File,
    ptypes: Sequence[int],
    rmax: Optional[float] = None,
    rmax_center: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and concatenate selected particle types."""
    pos_all: List[np.ndarray] = []
    vel_all: List[np.ndarray] = []
    mass_all: List[np.ndarray] = []

    for pt in ptypes:
        comp = read_component(f, pt)
        if comp is None or len(comp["mass"]) == 0:
            continue
        pos_all.append(comp["pos"])
        vel_all.append(comp["vel"])
        mass_all.append(comp["mass"])

    if not pos_all:
        raise ValueError(f"No particles found for selected particle types: {ptypes}")

    pos = np.concatenate(pos_all, axis=0)
    vel = np.concatenate(vel_all, axis=0)
    mass = np.concatenate(mass_all, axis=0)

    if rmax is not None:
        c = compute_com(pos, mass) if rmax_center is None else np.asarray(rmax_center, dtype=np.float64)
        rr = np.linalg.norm(pos - c[None, :], axis=1)
        mask = rr <= float(rmax)
        if np.count_nonzero(mask) == 0:
            raise ValueError(f"No selected particles remain within rmax={rmax}.")
        pos = pos[mask]
        vel = vel[mask]
        mass = mass[mask]

    return pos, vel, mass


def compute_com(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    mtot = float(np.sum(mass))
    if mtot <= 0:
        raise ValueError("Cannot compute COM: total mass <= 0.")
    return np.sum(pos * mass[:, None], axis=0) / mtot


def compute_vcom(vel: np.ndarray, mass: np.ndarray) -> np.ndarray:
    mtot = float(np.sum(mass))
    if mtot <= 0:
        raise ValueError("Cannot compute VCOM: total mass <= 0.")
    return np.sum(vel * mass[:, None], axis=0) / mtot


def compute_angular_momentum(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    com: np.ndarray,
    vcom: np.ndarray,
) -> np.ndarray:
    rrel = pos - com[None, :]
    vrel = vel - vcom[None, :]
    return np.sum(np.cross(rrel, mass[:, None] * vrel), axis=0)


def rotation_matrix_align_vector_to_z(vec: np.ndarray) -> np.ndarray:
    """
    Return matrix R such that R @ vec is parallel to +z.

    This follows the same spherical-coordinate construction as the user's
    original CartesianToRotated function, with explicit numerical checks.
    """
    vec = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Cannot define rotation: angular momentum vector is zero or invalid.")

    jx, jy, jz = vec / norm
    costheta = float(np.clip(jz, -1.0, 1.0))
    theta = float(np.arccos(costheta))
    sintheta = float(np.sin(theta))

    if np.isclose(sintheta, 0.0, atol=1e-14):
        if costheta > 0:
            R = np.eye(3, dtype=np.float64)
        else:
            R = np.array(
                [[1.0, 0.0, 0.0],
                 [0.0, -1.0, 0.0],
                 [0.0, 0.0, -1.0]],
                dtype=np.float64,
            )
    else:
        sinphi = jy / sintheta
        cosphi = jx / sintheta
        R = np.array(
            [[costheta * cosphi, costheta * sinphi, -sintheta],
             [-sinphi, cosphi, 0.0],
             [sintheta * cosphi, sintheta * sinphi, costheta]],
            dtype=np.float64,
        )

    return R


def apply_rotation(pos: np.ndarray, vel: np.ndarray, R: np.ndarray, decimals: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    pos_rot = (R @ pos.T).T
    vel_rot = (R @ vel.T).T
    if decimals is not None and decimals >= 0:
        pos_rot = np.around(pos_rot, decimals=decimals)
        vel_rot = np.around(vel_rot, decimals=decimals)
    return pos_rot, vel_rot


def component_summary(f: h5py.File, mass_unit_to_msun: float) -> Dict[int, Dict[str, object]]:
    """Return N and masses for every component present."""
    summary: Dict[int, Dict[str, object]] = {}
    for pt in range(6):
        comp = read_component(f, pt)
        if comp is None:
            continue
        m_code = comp["mass"]
        summary[pt] = {
            "name": PTYPE_NAMES.get(pt, f"PartType{pt}"),
            "N": int(len(m_code)),
            "M_code": float(np.sum(m_code)),
            "M_msun": float(np.sum(m_code) * mass_unit_to_msun),
            "m_min_code": float(np.min(m_code)) if len(m_code) else np.nan,
            "m_med_code": float(np.median(m_code)) if len(m_code) else np.nan,
            "m_max_code": float(np.max(m_code)) if len(m_code) else np.nan,
        }
    return summary


def diagnostics_for_types(
    f: h5py.File,
    ptypes: Sequence[int],
    label: str,
    com: Optional[np.ndarray] = None,
    vcom: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    pos, vel, mass = load_particles(f, ptypes)
    c = compute_com(pos, mass) if com is None else np.asarray(com, dtype=np.float64)
    v = compute_vcom(vel, mass) if vcom is None else np.asarray(vcom, dtype=np.float64)
    L = compute_angular_momentum(pos, vel, mass, c, v)
    return {
        "label": label,
        "ptypes": tuple(ptypes),
        "N": np.array([len(mass)], dtype=int),
        "M_code": np.array([float(np.sum(mass))]),
        "COM": c,
        "VCOM": v,
        "L": L,
        "Lnorm": np.array([float(np.linalg.norm(L))]),
    }


def angle_to_z_degrees(vec: np.ndarray) -> float:
    norm = float(np.linalg.norm(vec))
    if norm == 0 or not np.isfinite(norm):
        return np.nan
    cosang = float(np.clip(vec[2] / norm, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))


def print_vector(label: str, v: np.ndarray, unit: str = "") -> None:
    suffix = f" {unit}" if unit else ""
    print(f"{label:32s}: [{v[0]: .10e}, {v[1]: .10e}, {v[2]: .10e}]{suffix}")


def print_mass_summary(summary: Dict[int, Dict[str, object]]) -> None:
    print("\nMASS SUMMARY")
    print("-" * 86)
    print(f"{'ptype':>5s} {'name':>10s} {'N':>12s} {'M [code]':>18s} {'M [Msun]':>18s} {'m_med [code]':>16s}")
    print("-" * 86)
    mtot_code = 0.0
    mtot_msun = 0.0
    ntot = 0
    for pt in sorted(summary):
        s = summary[pt]
        mtot_code += float(s["M_code"])
        mtot_msun += float(s["M_msun"])
        ntot += int(s["N"])
        print(
            f"{pt:5d} {str(s['name']):>10s} {int(s['N']):12d} "
            f"{float(s['M_code']):18.8e} {float(s['M_msun']):18.8e} {float(s['m_med_code']):16.8e}"
        )
    print("-" * 86)
    print(f"{'TOTAL':>16s} {ntot:12d} {mtot_code:18.8e} {mtot_msun:18.8e}")
    print("-" * 86)


def validate_rotation(R: np.ndarray, L_before: np.ndarray, L_after: np.ndarray) -> Dict[str, float]:
    I = np.eye(3)
    orth_error = float(np.max(np.abs(R @ R.T - I)))
    det = float(np.linalg.det(R))
    R_L = R @ L_before
    angle_after = angle_to_z_degrees(L_after)
    angle_matrix = angle_to_z_degrees(R_L)
    xy_frac_after = float(np.linalg.norm(L_after[:2]) / max(np.linalg.norm(L_after), 1e-300))
    return {
        "orthogonality_max_abs_error": orth_error,
        "determinant": det,
        "angle_RL_to_z_deg": angle_matrix,
        "angle_L_after_to_z_deg": angle_after,
        "xy_fraction_L_after": xy_frac_after,
    }


def write_header_metadata(
    f: h5py.File,
    com: np.ndarray,
    vcom: np.ndarray,
    L_align_original: np.ndarray,
    R: np.ndarray,
    center_types: Sequence[int],
    align_types: Sequence[int],
    center_rmax: Optional[float],
    align_rmax: Optional[float],
) -> None:
    hdr = f["Header"].attrs
    hdr["COM_Original"] = np.asarray(com, dtype=np.float64)
    hdr["VCOM_Original"] = np.asarray(vcom, dtype=np.float64)
    hdr["L_Align_Original"] = np.asarray(L_align_original, dtype=np.float64)
    hdr["L_Align_Original_Norm"] = float(np.linalg.norm(L_align_original))
    hdr["CenterTypes"] = np.asarray(center_types, dtype=np.int32)
    hdr["AlignTypes"] = np.asarray(align_types, dtype=np.int32)
    if center_rmax is not None:
        hdr["CenterRmax"] = float(center_rmax)
    if align_rmax is not None:
        hdr["AlignRmax"] = float(align_rmax)
    hdr["RotationMatrix"] = np.asarray(R, dtype=np.float64)
    hdr["RecenterAlignScript"] = "recenter_align_gadget_v02.py"


def transform_gadget_file(
    input_file: Path,
    output_file: Path,
    center_types: Tuple[int, ...] = (0, 1, 4),
    align_types: Tuple[int, ...] = (4,),
    center_rmax: Optional[float] = None,
    align_rmax: Optional[float] = None,
    decimals: Optional[int] = 10,
    mass_unit_to_msun: float = 1.0e10,
    overwrite: bool = False,
) -> Dict[str, object]:
    input_file = Path(input_file)
    output_file = Path(output_file)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if output_file.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {output_file}. Use --overwrite to replace it.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_file, output_file)

    with h5py.File(output_file, "r+") as f:
        print("\nINPUT COMPONENTS")
        print_mass_summary(component_summary(f, mass_unit_to_msun))

        pos_center, vel_center, mass_center = load_particles(f, center_types, rmax=center_rmax)
        com = compute_com(pos_center, mass_center)
        vcom = compute_vcom(vel_center, mass_center)

        pos_align, vel_align, mass_align = load_particles(
            f, align_types, rmax=align_rmax, rmax_center=com
        )
        L_align_original = compute_angular_momentum(pos_align, vel_align, mass_align, com, vcom)
        L_norm = float(np.linalg.norm(L_align_original))
        if L_norm == 0 or not np.isfinite(L_norm):
            raise ValueError("Computed alignment angular momentum is zero or invalid; cannot align with z-axis.")

        R = rotation_matrix_align_vector_to_z(L_align_original)

        print("\nREFERENCE BEFORE TRANSFORM")
        print(f"Center types                 : {center_types}")
        print(f"Align types                  : {align_types}")
        if center_rmax is not None:
            print(f"Center rmax                  : {center_rmax:g}")
        if align_rmax is not None:
            print(f"Align rmax                   : {align_rmax:g}")
        print_vector("Original COM", com)
        print_vector("Original VCOM", vcom)
        print_vector("Original L_align", L_align_original)
        print(f"Original |L_align|           : {L_norm:.10e}")
        print(f"Original angle(L_align,z)    : {angle_to_z_degrees(L_align_original):.10e} deg")

        # Transform every particle component present.
        transformed_types: List[int] = []
        for pt in range(6):
            if not component_exists(f, pt):
                continue
            grp = f[f"PartType{pt}"]
            coords = np.asarray(grp["Coordinates"][:], dtype=np.float64)
            vels = np.asarray(grp["Velocities"][:], dtype=np.float64)
            coords_shifted = coords - com[None, :]
            vels_shifted = vels - vcom[None, :]
            coords_rot, vels_rot = apply_rotation(coords_shifted, vels_shifted, R, decimals=decimals)
            grp["Coordinates"][:] = coords_rot
            grp["Velocities"][:] = vels_rot
            transformed_types.append(pt)

        write_header_metadata(
            f, com, vcom, L_align_original, R,
            center_types, align_types, center_rmax, align_rmax,
        )

        # Post-transform diagnostics.
        post_center = diagnostics_for_types(f, center_types, "center_types")
        post_align = diagnostics_for_types(f, align_types, "align_types")
        L_align_after = post_align["L"]
        rot_checks = validate_rotation(R, L_align_original, L_align_after)

        print("\nPOST-TRANSFORM CHECK")
        print(f"Transformed PartTypes        : {transformed_types}")
        print_vector("COM(center-types)", post_center["COM"])
        print_vector("VCOM(center-types)", post_center["VCOM"])
        print_vector("L(align-types)", L_align_after)
        print(f"|L(align-types)|             : {float(post_align['Lnorm'][0]):.10e}")
        print(f"angle[L(align), z]           : {rot_checks['angle_L_after_to_z_deg']:.10e} deg")
        print(f"|Lxy|/|L| after              : {rot_checks['xy_fraction_L_after']:.10e}")
        print(f"det(R)                       : {rot_checks['determinant']:.10e}")
        print(f"max|R R^T - I|               : {rot_checks['orthogonality_max_abs_error']:.10e}")

        print("\nROTATION MATRIX")
        print(R)

        print("\nOUTPUT COMPONENTS")
        print_mass_summary(component_summary(f, mass_unit_to_msun))

    return {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "center_types": center_types,
        "align_types": align_types,
        "com_original": com,
        "vcom_original": vcom,
        "L_align_original": L_align_original,
        "rotation_matrix": R,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Recenter a Gadget/Gadget-4 HDF5 file and align angular momentum with the +z axis."
    )
    p.add_argument("input", help="Input Gadget/Gadget-4 HDF5 file.")
    p.add_argument("output", help="Output transformed HDF5 file.")

    p.add_argument(
        "--types",
        nargs="+",
        type=int,
        default=None,
        help="Backward-compatible shortcut: use these types for both centering and alignment."
    )
    p.add_argument(
        "--center-types",
        nargs="+",
        type=int,
        default=None,
        help="Particle types used to define COM and VCOM. Recommended for DG001: 0 1 4."
    )
    p.add_argument(
        "--align-types",
        nargs="+",
        type=int,
        default=None,
        help="Particle types used to define angular momentum. Recommended for DG001: 4."
    )
    p.add_argument(
        "--rmax",
        type=float,
        default=None,
        help="Backward-compatible shortcut: radial cut used for both center and align particles."
    )
    p.add_argument(
        "--center-rmax",
        type=float,
        default=None,
        help="Optional radial cut for particles used to define COM/VCOM."
    )
    p.add_argument(
        "--align-rmax",
        type=float,
        default=None,
        help="Optional radial cut for particles used to define angular momentum, measured around COM."
    )
    p.add_argument(
        "--decimals",
        type=int,
        default=10,
        help="Round transformed coordinates/velocities to this many decimals. Use -1 to disable rounding."
    )
    p.add_argument(
        "--mass-unit-to-msun",
        type=float,
        default=1.0e10,
        help="Mass unit conversion used only in printed diagnostics. Default: 1e10 Msun."
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists."
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.types is not None:
        default_types = tuple(args.types)
        center_types = as_tuple_int(args.center_types, default_types)
        align_types = as_tuple_int(args.align_types, default_types)
    else:
        center_types = as_tuple_int(args.center_types, (0, 1, 4))
        align_types = as_tuple_int(args.align_types, (4,))

    center_rmax = args.center_rmax if args.center_rmax is not None else args.rmax
    align_rmax = args.align_rmax if args.align_rmax is not None else args.rmax
    decimals = None if args.decimals is not None and args.decimals < 0 else args.decimals

    print("\n============================================================")
    print("Gadget recenter + angular-momentum alignment")
    print("============================================================")
    print(f"Input file                   : {args.input}")
    print(f"Output file                  : {args.output}")

    transform_gadget_file(
        input_file=Path(args.input),
        output_file=Path(args.output),
        center_types=center_types,
        align_types=align_types,
        center_rmax=center_rmax,
        align_rmax=align_rmax,
        decimals=decimals,
        mass_unit_to_msun=args.mass_unit_to_msun,
        overwrite=args.overwrite,
    )

    print("\nTransformation complete.")
    print("Expected good checks:")
    print("  COM(center-types)  ~ [0, 0, 0]")
    print("  VCOM(center-types) ~ [0, 0, 0]")
    print("  L(align-types)     ~ [0, 0, positive]")
    print("  angle[L,z]         ~ 0 deg")
    print("============================================================\n")


if __name__ == "__main__":
    main()
