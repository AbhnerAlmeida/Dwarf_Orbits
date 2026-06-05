from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from .particles import ParticleSet, PTYPE_NAMES
from .io import read_gadget


def component_summary(ps: Optional[ParticleSet]) -> Dict[str, float]:
    if ps is None or ps.n == 0:
        return {"N": 0, "Mtot": 0.0, "m_median": np.nan, "m_min": np.nan, "m_max": np.nan, "rmax_kpc": np.nan, "rhalf_mass_kpc": np.nan}
    r = np.linalg.norm(ps.coords, axis=1)
    order = np.argsort(r)
    m_sorted = ps.masses[order]
    cum = np.cumsum(m_sorted)
    rhalf = float(r[order][np.searchsorted(cum, 0.5 * cum[-1])]) if cum[-1] > 0 else np.nan
    return {
        "N": int(ps.n),
        "Mtot": float(np.sum(ps.masses)),
        "m_median": float(np.median(ps.masses)),
        "m_min": float(np.min(ps.masses)),
        "m_max": float(np.max(ps.masses)),
        "rmax_kpc": float(np.max(r)),
        "rhalf_mass_kpc": rhalf,
    }


def degeneracy_check(coords: np.ndarray, k: int = 5) -> Dict[str, float]:
    n = len(coords)
    threshold_keys = {1e-12: "n_4th_lt_1e-12", 1e-9: "n_4th_lt_1e-9", 1e-6: "n_4th_lt_1e-6", 1e-4: "n_4th_lt_1e-4", 1e-3: "n_4th_lt_1e-3"}
    out = {"N": int(n), "min_nn_kpc": np.nan, "min_4th_kpc": np.nan}
    out.update({key: 0 for key in threshold_keys.values()})
    if n < 2:
        return out
    kk = min(k, n)
    d, _ = cKDTree(coords).query(coords, k=kk)
    if d.ndim == 1:
        nn = d[1:] if len(d) > 1 else np.array([np.nan])
        out["min_nn_kpc"] = float(np.nanmin(nn))
        return out
    out["min_nn_kpc"] = float(np.min(d[:, 1]))
    if kk >= 5:
        fourth = d[:, 4]
        out["min_4th_kpc"] = float(np.min(fourth))
        for thr, key in threshold_keys.items():
            out[key] = int(np.count_nonzero(fourth < thr))
    return out


def nn_spacing_stats(coords: np.ndarray, maxn: int = 50000, seed: int = 123) -> Dict[str, float]:
    if len(coords) < 2:
        return {}
    rng = np.random.default_rng(seed)
    x = coords
    if len(coords) > maxn:
        idx = np.sort(rng.choice(len(coords), size=maxn, replace=False))
        x = coords[idx]
    d, _ = cKDTree(x).query(x, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    if len(nn) == 0:
        return {}
    return {"N_sample": int(len(nn)), "p01_kpc": float(np.percentile(nn, 1)), "p10_kpc": float(np.percentile(nn, 10)), "p50_kpc": float(np.percentile(nn, 50)), "p90_kpc": float(np.percentile(nn, 90)), "p99_kpc": float(np.percentile(nn, 99))}


def recommend_softening_from_spacing(ps: ParticleSet, coeff: float, floor_kpc: float, ceil_frac_p90: float = 0.8) -> Optional[float]:
    st = nn_spacing_stats(ps.coords)
    if not st:
        return None
    eps = coeff * st["p50_kpc"]
    eps = max(eps, floor_kpc)
    eps = min(eps, ceil_frac_p90 * st["p90_kpc"])
    return float(eps)


def file_report(data: Dict[int, ParticleSet]) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    for ptype, ps in data.items():
        name = PTYPE_NAMES.get(ptype, f"ptype{ptype}")
        item = component_summary(ps)
        item.update({f"deg_{k}": v for k, v in degeneracy_check(ps.coords).items()})
        item.update({f"nn_{k}": v for k, v in nn_spacing_stats(ps.coords).items()})
        report[name] = item
    if 0 in data:
        eps = recommend_softening_from_spacing(data[0], coeff=0.20, floor_kpc=0.005)
        if eps is not None:
            report.setdefault("softening", {})["eps_gas_min_kpc"] = eps
    if 1 in data:
        eps = recommend_softening_from_spacing(data[1], coeff=0.50, floor_kpc=0.010)
        if eps is not None:
            report.setdefault("softening", {})["eps_dm_kpc"] = eps
    if 4 in data:
        eps = recommend_softening_from_spacing(data[4], coeff=0.30, floor_kpc=0.005)
        if eps is not None:
            report.setdefault("softening", {})["eps_star_kpc"] = eps
    if 1 in data and 0 in data:
        report.setdefault("mass_ratios", {})["mDM_over_mgas"] = float(np.median(data[1].masses) / np.median(data[0].masses))
    if 1 in data and 4 in data:
        report.setdefault("mass_ratios", {})["mDM_over_mstar"] = float(np.median(data[1].masses) / np.median(data[4].masses))
    if 0 in data and 4 in data:
        report.setdefault("mass_ratios", {})["mgas_over_mstar"] = float(np.median(data[0].masses) / np.median(data[4].masses))
    return report


def write_report(path: str | Path, output_json: str | Path) -> Dict[str, Dict[str, float]]:
    data, _ = read_gadget(path)
    report = file_report(data)
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
