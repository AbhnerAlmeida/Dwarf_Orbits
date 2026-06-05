#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_ic_resolution.py

Quick checker for Gadget/TNG-like HDF5 ICs and simple CGM .ini files.

It reports, for each particle type:
  - N particles
  - total mass
  - median/min/max particle mass = mass resolution
  - optional comparison with a target particle mass

Works with:
  1) Gadget HDF5 files: PartType0, PartType1, ..., Header/MassTable
  2) Simple INI config files with sections [dark_matter] and [gas],
     using M_dm, N_dm, M_gas, N_gas in units of 1e10 Msun by default.

Example:
  python check_ic_resolution.py IC_DG001_zoom.hdf5 --mass-unit-msun 1e10

  python check_ic_resolution.py CGM_config.ini --mass-unit-msun 1e10

  python check_ic_resolution.py IC_DG001_zoom.hdf5 CGM.hdf5 --mass-unit-msun 1e10 --json report.json
"""

from __future__ import annotations

import argparse
import configparser
import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None


PTYPE_NAMES = {
    0: "gas",
    1: "dm",
    2: "disk",
    3: "bulge",
    4: "stars",
    5: "bh",
}


def _as_float_array(x):
    return np.asarray(x, dtype=np.float64)


def mass_array_from_hdf5(f, ptype: int) -> Optional[np.ndarray]:
    gname = f"PartType{ptype}"
    if gname not in f:
        return None

    g = f[gname]
    if "Coordinates" not in g:
        return None

    n = int(g["Coordinates"].shape[0])
    if n == 0:
        return np.array([], dtype=np.float64)

    if "Masses" in g:
        return _as_float_array(g["Masses"][:])

    if "Header" not in f:
        raise ValueError(f"{gname}: no Masses dataset and no Header group.")

    mt = f["Header"].attrs.get("MassTable", None)
    if mt is None:
        raise ValueError(f"{gname}: no Masses dataset and no Header/MassTable.")

    m0 = float(mt[ptype])
    if m0 <= 0:
        raise ValueError(f"{gname}: MassTable[{ptype}] <= 0 and no Masses dataset.")

    return np.full(n, m0, dtype=np.float64)


def summarize_masses(masses_code: np.ndarray, mass_unit_msun: float) -> Dict[str, Any]:
    if masses_code is None or len(masses_code) == 0:
        return {
            "N": 0,
            "Mtot_code": 0.0,
            "Mtot_Msun": 0.0,
            "m_median_code": None,
            "m_median_Msun": None,
            "m_min_code": None,
            "m_min_Msun": None,
            "m_max_code": None,
            "m_max_Msun": None,
        }

    mtot_code = float(np.sum(masses_code))
    med_code = float(np.median(masses_code))
    min_code = float(np.min(masses_code))
    max_code = float(np.max(masses_code))

    return {
        "N": int(len(masses_code)),
        "Mtot_code": mtot_code,
        "Mtot_Msun": mtot_code * mass_unit_msun,
        "m_median_code": med_code,
        "m_median_Msun": med_code * mass_unit_msun,
        "m_min_code": min_code,
        "m_min_Msun": min_code * mass_unit_msun,
        "m_max_code": max_code,
        "m_max_Msun": max_code * mass_unit_msun,
    }


def summarize_hdf5(path: Path, mass_unit_msun: float) -> Dict[str, Any]:
    if h5py is None:
        raise ImportError("h5py is required to read HDF5 files. Install with: pip install h5py")

    out: Dict[str, Any] = {
        "file": str(path),
        "kind": "hdf5",
        "mass_unit_msun": mass_unit_msun,
        "components": {},
        "mass_ratios": {},
    }

    with h5py.File(path, "r") as f:
        if "Header" in f:
            hdr = f["Header"].attrs
            for key in ["BoxSize", "Time", "Redshift"]:
                if key in hdr:
                    try:
                        val = hdr[key]
                        out[key] = float(np.asarray(val).ravel()[0])
                    except Exception:
                        pass

        for ptype in range(6):
            masses = mass_array_from_hdf5(f, ptype)
            if masses is None:
                continue
            name = PTYPE_NAMES.get(ptype, f"ptype{ptype}")
            out["components"][name] = summarize_masses(masses, mass_unit_msun)

    comps = out["components"]
    def med(name):
        c = comps.get(name)
        return None if not c else c.get("m_median_Msun")

    pairs = [
        ("dm", "gas"),
        ("dm", "stars"),
        ("gas", "stars"),
    ]
    for a, b in pairs:
        ma, mb = med(a), med(b)
        if ma is not None and mb not in (None, 0):
            out["mass_ratios"][f"m_{a}_over_m_{b}"] = ma / mb

    return out


def summarize_ini(path: Path, mass_unit_msun: float) -> Dict[str, Any]:
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
    cfg.optionxform = str
    cfg.read(path)

    out: Dict[str, Any] = {
        "file": str(path),
        "kind": "ini",
        "mass_unit_msun": mass_unit_msun,
        "components": {},
        "mass_ratios": {},
    }

    # Assumes masses are in code units, usually 1e10 Msun.
    if "gas" in cfg:
        M_gas = float(cfg["gas"].get("M_gas", 0.0))
        N_gas = int(float(cfg["gas"].get("N_gas", 0)))
        if N_gas > 0:
            masses = np.full(N_gas, M_gas / N_gas, dtype=np.float64)
        else:
            masses = np.array([], dtype=np.float64)
        out["components"]["gas"] = summarize_masses(masses, mass_unit_msun)

    if "dark_matter" in cfg:
        M_dm = float(cfg["dark_matter"].get("M_dm", 0.0))
        N_dm = int(float(cfg["dark_matter"].get("N_dm", 0)))
        if N_dm > 0:
            masses = np.full(N_dm, M_dm / N_dm, dtype=np.float64)
        else:
            masses = np.array([], dtype=np.float64)
        out["components"]["dm"] = summarize_masses(masses, mass_unit_msun)

    comps = out["components"]
    if "dm" in comps and "gas" in comps:
        mg = comps["gas"]["m_median_Msun"]
        md = comps["dm"]["m_median_Msun"]
        if mg not in (None, 0):
            out["mass_ratios"]["m_dm_over_m_gas"] = md / mg

    if "global" in cfg and "truncation_radius" in cfg["global"]:
        out["truncation_radius_kpc"] = float(cfg["global"]["truncation_radius"])

    return out


def summarize_file(path: Path, mass_unit_msun: float) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in [".hdf5", ".h5"]:
        return summarize_hdf5(path, mass_unit_msun)
    if suffix in [".ini", ".cfg", ".conf", ".txt"]:
        return summarize_ini(path, mass_unit_msun)

    # Fallback: try HDF5 first, then INI.
    try:
        return summarize_hdf5(path, mass_unit_msun)
    except Exception:
        return summarize_ini(path, mass_unit_msun)


def fmt_float(x, sci=False, ndig=4):
    if x is None:
        return "-"
    if sci:
        return f"{x:.{ndig}e}"
    return f"{x:.{ndig}g}"


def print_report(rep: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(f"File: {rep['file']}")
    print(f"Kind: {rep['kind']}")
    print(f"Mass unit: {rep['mass_unit_msun']:.6e} Msun")
    if "BoxSize" in rep:
        print(f"BoxSize: {rep['BoxSize']:.6g}")
    if "truncation_radius_kpc" in rep:
        print(f"Truncation radius: {rep['truncation_radius_kpc']:.6g} kpc")

    print("\nComponents")
    header = (
        f"{'type':>8s} {'N':>12s} "
        f"{'Mtot [Msun]':>16s} {'m_med [Msun]':>16s} "
        f"{'m_min [Msun]':>16s} {'m_max [Msun]':>16s}"
    )
    print(header)
    print("-" * len(header))

    order = ["gas", "dm", "disk", "bulge", "stars", "bh"]
    for name in order:
        if name not in rep["components"]:
            continue
        c = rep["components"][name]
        print(
            f"{name:>8s} {c['N']:12d} "
            f"{fmt_float(c['Mtot_Msun'], sci=True):>16s} "
            f"{fmt_float(c['m_median_Msun'], sci=True):>16s} "
            f"{fmt_float(c['m_min_Msun'], sci=True):>16s} "
            f"{fmt_float(c['m_max_Msun'], sci=True):>16s}"
        )

    if rep.get("mass_ratios"):
        print("\nMass-resolution ratios")
        for k, v in rep["mass_ratios"].items():
            print(f"  {k}: {v:.4f}")


def print_comparison(reps: list[Dict[str, Any]]) -> None:
    if len(reps) < 2:
        return

    print("\n" + "=" * 88)
    print("Cross-file particle mass comparison")
    rows = []
    for rep in reps:
        label = Path(rep["file"]).name
        for cname, c in rep["components"].items():
            if c["m_median_Msun"] is not None:
                rows.append((label, cname, c["m_median_Msun"]))

    if not rows:
        return

    print(f"{'file':>28s} {'type':>8s} {'m_med [Msun]':>16s}")
    print("-" * 56)
    for label, cname, m in rows:
        print(f"{label:>28s} {cname:>8s} {m:16.4e}")


def main():
    parser = argparse.ArgumentParser(
        description="Check N, total mass, and mass resolution for Gadget HDF5 ICs or CGM INI configs."
    )
    parser.add_argument("files", nargs="+", help="Input HDF5 IC(s) or INI config(s).")
    parser.add_argument(
        "--mass-unit-msun",
        type=float,
        default=1.0e10,
        help="Mass unit used by the file/config. Default: 1e10 Msun.",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Optional output JSON path.",
    )
    args = parser.parse_args()

    reps = []
    for fname in args.files:
        path = Path(fname)
        if not path.exists():
            raise FileNotFoundError(path)
        rep = summarize_file(path, args.mass_unit_msun)
        reps.append(rep)
        print_report(rep)

    print_comparison(reps)

    if args.json is not None:
        outpath = Path(args.json)
        payload = reps[0] if len(reps) == 1 else reps
        outpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report: {outpath}")


if __name__ == "__main__":
    main()
