from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import h5py
import numpy as np

from .particles import ParticleSet

SPECIAL_DATASETS = {
    "Coordinates", "Velocities", "Masses", "ParticleIDs",
    "InternalEnergy", "SmoothingLength", "Density",
    "GFM_Metallicity", "Metallicity",
}


def read_particle_set(f: h5py.File, ptype: int) -> Optional[ParticleSet]:
    gname = f"PartType{ptype}"
    if gname not in f:
        return None
    g = f[gname]
    if "Coordinates" not in g or "Velocities" not in g:
        raise ValueError(f"{gname} is missing Coordinates or Velocities.")

    coords = np.asarray(g["Coordinates"][:], dtype=np.float64)
    vels = np.asarray(g["Velocities"][:], dtype=np.float64)
    n = len(coords)

    if "Masses" in g:
        masses = np.asarray(g["Masses"][:], dtype=np.float64)
    else:
        mt = f["Header"].attrs.get("MassTable", None) if "Header" in f else None
        if mt is None or float(mt[ptype]) <= 0:
            raise ValueError(f"{gname} has neither Masses nor a usable Header/MassTable entry.")
        masses = np.full(n, float(mt[ptype]), dtype=np.float64)

    ids = np.asarray(g["ParticleIDs"][:], dtype=np.uint64) if "ParticleIDs" in g else np.arange(1, n + 1, dtype=np.uint64)
    u = np.asarray(g["InternalEnergy"][:], dtype=np.float64) if "InternalEnergy" in g else None
    hsml = np.asarray(g["SmoothingLength"][:], dtype=np.float64) if "SmoothingLength" in g else None
    rho = np.asarray(g["Density"][:], dtype=np.float64) if "Density" in g else None

    metal = None
    if "GFM_Metallicity" in g:
        metal = np.asarray(g["GFM_Metallicity"][:], dtype=np.float64)
    elif "Metallicity" in g:
        metal = np.asarray(g["Metallicity"][:], dtype=np.float64)

    extras: Dict[str, np.ndarray] = {}
    for key in g.keys():
        if key in SPECIAL_DATASETS:
            continue
        try:
            arr = np.asarray(g[key][:])
        except Exception:
            continue
        if len(arr) == n:
            extras[key] = arr

    return ParticleSet(coords=coords, vels=vels, masses=masses, ids=ids, extras=extras, u=u, hsml=hsml, rho=rho, metal=metal)


def read_gadget(path: str | Path, ptypes: Iterable[int] = (0, 1, 4, 5)) -> tuple[Dict[int, ParticleSet], Dict[str, Any]]:
    path = Path(path)
    data: Dict[int, ParticleSet] = {}
    header: Dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        if "Header" in f:
            header = {key: value for key, value in f["Header"].attrs.items()}
        for ptype in ptypes:
            ps = read_particle_set(f, ptype)
            if ps is not None:
                data[ptype] = ps
    return data, header


def _write_dataset(group: h5py.Group, name: str, arr: np.ndarray, dtype: Optional[np.dtype] = None) -> None:
    arr = np.asarray(arr if dtype is None else arr.astype(dtype))
    group.create_dataset(name, data=arr)


def write_particle_set(
    fout: h5py.File,
    ptype: int,
    ps: ParticleSet,
    id_offset: int,
    rewrite_ids: bool = True,
    write_density: bool = False,
    float_dtype: str = "float64",
) -> int:
    g = fout.create_group(f"PartType{ptype}")
    dtype = np.float64 if float_dtype == "float64" else np.float32

    _write_dataset(g, "Coordinates", ps.coords, dtype)
    _write_dataset(g, "Velocities", ps.vels, dtype)
    _write_dataset(g, "Masses", ps.masses, dtype)

    if rewrite_ids:
        ids = np.arange(id_offset + 1, id_offset + 1 + ps.n, dtype=np.uint64)
    else:
        ids = np.asarray(ps.ids, dtype=np.uint64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{g.name} contains repeated ParticleIDs; write with rewrite_ids=True.")
    g.create_dataset("ParticleIDs", data=ids)

    if ptype == 0:
        if ps.u is None:
            raise ValueError("Gas PartType0 requires InternalEnergy for Gadget ICs.")
        _write_dataset(g, "InternalEnergy", ps.u, dtype)
        if ps.hsml is not None:
            _write_dataset(g, "SmoothingLength", ps.hsml, dtype)
        if write_density and ps.rho is not None:
            _write_dataset(g, "Density", ps.rho, dtype)
        if ps.metal is not None:
            _write_dataset(g, "GFM_Metallicity", ps.metal, dtype)

    for key, value in ps.extras.items():
        if key in g:
            continue
        arr = np.asarray(value)
        if len(arr) == ps.n:
            g.create_dataset(key, data=arr)

    return id_offset + ps.n


def _safe_header_value(value: Any) -> Any:
    if isinstance(value, (str, bytes, int, float, np.ndarray, np.number)):
        return value
    try:
        return np.asarray(value)
    except Exception:
        return str(value)


def update_header_counts(fout: h5py.File) -> None:
    hdr = fout["Header"].attrs
    num = np.zeros(6, dtype=np.uint32)
    high = np.zeros(6, dtype=np.uint32)
    mass_table = np.zeros(6, dtype=np.float64)
    for ptype in range(6):
        gname = f"PartType{ptype}"
        if gname not in fout:
            continue
        n = int(len(fout[gname]["Coordinates"]))
        num[ptype] = np.uint32(n & 0xFFFFFFFF)
        high[ptype] = np.uint32(n >> 32)
        masses = np.asarray(fout[gname]["Masses"][:], dtype=np.float64)
        if len(masses) and np.allclose(masses, masses[0], rtol=0, atol=0):
            mass_table[ptype] = float(masses[0])
        else:
            mass_table[ptype] = 0.0
    hdr["NumPart_ThisFile"] = num
    hdr["NumPart_Total"] = num
    hdr["NumPart_Total_HighWord"] = high
    hdr["MassTable"] = mass_table
    hdr["Flag_DoublePrecision"] = 1
    hdr.setdefault("NumFilesPerSnapshot", np.uint32(1))


def write_gadget(
    path: str | Path,
    data: Mapping[int, ParticleSet],
    header_attrs: Optional[Mapping[str, Any]] = None,
    box_size: Optional[float] = None,
    metadata_group: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    rewrite_ids: bool = True,
    write_density: bool = False,
    float_dtype: str = "float64",
    ptype_order: Iterable[int] = (0, 1, 2, 3, 4, 5),
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as fout:
        hdr = fout.create_group("Header")
        if header_attrs:
            for key, value in header_attrs.items():
                hdr.attrs[key] = _safe_header_value(value)
        if box_size is not None:
            hdr.attrs["BoxSize"] = float(box_size)
        hdr.attrs.setdefault("Time", np.array([0.0]))
        hdr.attrs.setdefault("Redshift", np.array([0.0]))
        hdr.attrs.setdefault("Omega0", np.array([0.0]))
        hdr.attrs.setdefault("OmegaLambda", np.array([0.0]))
        hdr.attrs.setdefault("HubbleParam", np.array([0.0]))
        hdr.attrs.setdefault("Flag_Entropy_ICs", np.array([0], dtype=np.int32))

        id_offset = 0
        for ptype in ptype_order:
            if ptype in data:
                id_offset = write_particle_set(
                    fout,
                    ptype,
                    data[ptype],
                    id_offset=id_offset,
                    rewrite_ids=rewrite_ids,
                    write_density=write_density,
                    float_dtype=float_dtype,
                )
        update_header_counts(fout)

        if metadata_group and metadata:
            meta = fout.create_group(metadata_group)
            for key, value in metadata.items():
                if isinstance(value, (dict, list, tuple)):
                    meta.attrs[key] = json.dumps(value)
                else:
                    meta.attrs[key] = _safe_header_value(value)


def get_mass_array(f: h5py.File, ptype: int) -> Optional[np.ndarray]:
    ps = read_particle_set(f, ptype)
    return None if ps is None else ps.masses
