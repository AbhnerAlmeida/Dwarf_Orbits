from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .geometry import choose_isolated_box, unwrap_tng_relative_to_subhalo
from .io import write_gadget
from .particles import ParticleSet


def _read_block(snapshot_like, ptype: int, name: str, default=None, alt_names=None):
    gname = f"PartType{ptype}"
    if gname not in snapshot_like:
        return default
    group = snapshot_like[gname]
    candidates = [name] + list(alt_names or [])
    for nm in candidates:
        if nm in group:
            return np.asarray(group[nm][:])
    if name == "Masses" and "Header" in snapshot_like:
        mt = snapshot_like["Header"].attrs.get("MassTable", None)
        if mt is not None and float(mt[ptype]) > 0:
            return np.full(len(group["Coordinates"]), float(mt[ptype]), dtype=np.float64)
    return default


def _maybe_slice(arr, sl):
    if arr is None or sl is None:
        return arr
    return arr[sl]


def extract_tng_subhalo_ic(
    subhalo_id: int,
    snap: int,
    output_file: str | Path,
    tng_module_dir: Optional[str | Path] = None,
    snaps_time_csv: Optional[str | Path] = None,
    sim: str = "TNG50",
    h: float = 0.6774,
    box_ckpc_h: float = 35000.0,
    mass_unit_msun: float = 1.0e10,
    center_to_com: bool = True,
    apply_subhalo_slices: bool = False,
    box_pad_frac: float = 0.10,
    box_pad_min_kpc: float = 2.0,
    output_float_dtype: str = "float64",
) -> dict:
    """Extract a TNG subhalo to an isolated Gadget-style HDF5 IC.

    Coordinates are unwrapped around the subhalo in comoving ckpc/h and only then
    converted to physical kpc. Masses are converted from TNG 1e10 Msun/h to the
    selected code mass unit, which defaults to 1e10 Msun.
    """
    if tng_module_dir is not None:
        sys.path.insert(0, str(tng_module_dir))
    TNG = importlib.import_module("TNGFunctions")

    if snaps_time_csv is not None:
        df_time = pd.read_csv(snaps_time_csv)
        z = float(df_time.loc[df_time.Snap == snap, "z"].values[0])
    else:
        # z is only needed for a; when absent, assume z=0 only if snap is already physical.
        z = 0.0
    a = 1.0 / (1.0 + z)

    snapdata = TNG.extractParticles(subhalo_id, [snap])[0]
    hist = TNG.DownloadSubhalo(subhalo_id, SIM=sim, snapnum=99)
    idx = int(99 - snap)
    subpos_ckpc_h = np.asarray(hist["SubhaloPos"][idx], dtype=np.float64)
    subvel = np.asarray(hist["SubhaloVel"][idx], dtype=np.float64)
    sublen = np.asarray(hist["SubhaloLenType"][idx], dtype=np.int64)
    suboff = np.zeros_like(sublen)
    suboff[1:] = np.cumsum(sublen[:-1])

    slices = {}
    if apply_subhalo_slices:
        for pt in range(6):
            slices[pt] = slice(int(suboff[pt]), int(suboff[pt] + sublen[pt]))
    else:
        slices = {pt: None for pt in range(6)}

    data: Dict[int, ParticleSet] = {}
    for ptype in (0, 1, 4):
        P = _maybe_slice(_read_block(snapdata, ptype, "Coordinates"), slices[ptype])
        V = _maybe_slice(_read_block(snapdata, ptype, "Velocities"), slices[ptype])
        M = _maybe_slice(_read_block(snapdata, ptype, "Masses"), slices[ptype])
        if P is None or V is None or M is None or len(P) == 0:
            continue
        coords = unwrap_tng_relative_to_subhalo(P, subpos_ckpc_h, box_ckpc_h, a=a, h=h)
        vels = np.asarray(V, dtype=np.float64) * np.sqrt(a) - subvel[None, :]
        masses = (np.asarray(M, dtype=np.float64) / h) * (1.0e10 / mass_unit_msun)
        ids = np.arange(1, len(coords) + 1, dtype=np.uint64)
        extras = {}
        u = hsml = rho = metal = None
        if ptype == 0:
            u = _maybe_slice(_read_block(snapdata, 0, "InternalEnergy"), slices[0])
            hsml = _maybe_slice(_read_block(snapdata, 0, "SmoothingLength", default=None), slices[0])
            if hsml is not None:
                hsml = (a / h) * np.asarray(hsml, dtype=np.float64)
            rho = _maybe_slice(_read_block(snapdata, 0, "Density", default=None), slices[0])
            metal = _maybe_slice(_read_block(snapdata, 0, "GFM_Metallicity", default=None, alt_names=["Metallicity"]), slices[0])
            for key in ["ElectronAbundance", "StarFormationRate", "NeutralHydrogenAbundance", "MagneticField"]:
                arr = _maybe_slice(_read_block(snapdata, 0, key, default=None), slices[0])
                if arr is not None:
                    extras[key] = arr
        data[ptype] = ParticleSet(coords=coords, vels=vels, masses=masses, ids=ids, extras=extras, u=u, hsml=hsml, rho=rho, metal=metal)

    if center_to_com:
        all_p = np.vstack([ps.coords for ps in data.values()])
        all_m = np.concatenate([ps.masses for ps in data.values()])
        com = np.sum(all_p * all_m[:, None], axis=0) / np.sum(all_m)
        for ps in data.values():
            ps.coords = ps.coords - com[None, :]
    else:
        com = np.zeros(3)

    box_size, rmax = choose_isolated_box(data, pad_frac=box_pad_frac, pad_min_kpc=box_pad_min_kpc)
    metadata = {
        "Generator": "tng_gadget_ic.extract_tng_subhalo_ic",
        "SubhaloID": int(subhalo_id),
        "Snap": int(snap),
        "RedshiftOriginal": float(z),
        "ScaleFactorOriginal": float(a),
        "h": float(h),
        "BoxCKpcOverH": float(box_ckpc_h),
        "SubhaloPos_ckpc_h": subpos_ckpc_h,
        "SubhaloVel_km_s": subvel,
        "COMShift_kpc": com,
        "Rmax_kpc": float(rmax),
        "MassUnitMsun": float(mass_unit_msun),
        "ApplySubhaloSlices": int(apply_subhalo_slices),
    }
    header = {"Time": np.array([0.0]), "Redshift": np.array([0.0]), "Omega0": np.array([0.0]), "OmegaLambda": np.array([0.0]), "HubbleParam": np.array([0.0])}
    write_gadget(output_file, data, header_attrs=header, box_size=box_size, metadata_group="TNG_IC_ExtractionInfo", metadata=metadata, rewrite_ids=True, write_density=True, float_dtype=output_float_dtype)
    return {"box_size": box_size, "rmax": rmax, "N": {pt: ps.n for pt, ps in data.items()}, "metadata": metadata}
