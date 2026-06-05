from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

from .diagnostics import file_report
from .io import read_gadget
from .particles import ParticleSet, PTYPE_NAMES


def projection_axes(axis: str) -> tuple[int, int, str, str]:
    axis = axis.lower()
    if axis == "x":
        return 1, 2, "y", "z"
    if axis == "y":
        return 0, 2, "x", "z"
    return 0, 1, "x", "y"


def hist2d_density(ps: ParticleSet, axis: str = "z", width: float = 25.0, npix: int = 512, weight: str = "mass") -> tuple[np.ndarray, tuple[float, float, float, float]]:
    ix, iy, _, _ = projection_axes(axis)
    x = ps.coords[:, ix]
    y = ps.coords[:, iy]
    if weight == "mass":
        weights = ps.masses
    elif weight == "counts":
        weights = None
    elif weight in ps.extras:
        weights = ps.extras[weight]
    else:
        weights = ps.masses
    extent = (-width, width, -width, width)
    H, _, _ = np.histogram2d(x, y, bins=npix, range=[[extent[0], extent[1]], [extent[2], extent[3]]], weights=weights)
    return H.T, extent


def make_density_map(
    input_file: str | Path,
    output_png: str | Path,
    ptype: int = 4,
    axis: str = "z",
    width: float = 25.0,
    npix: int = 512,
    weight: str = "mass",
    logscale: bool = True,
    title: Optional[str] = None,
) -> Path:
    data, _ = read_gadget(input_file)
    if ptype not in data:
        raise ValueError(f"PartType{ptype} is not present in {input_file}.")
    ps = data[ptype]
    H, extent = hist2d_density(ps, axis=axis, width=width, npix=npix, weight=weight)
    show = np.where(H > 0, H, np.nan) if logscale else H
    fig, ax = plt.subplots(figsize=(6.4, 5.8), dpi=160)
    if logscale:
        vmin = max(float(np.nanmin(show)), 1e-12) if np.isfinite(show).any() else 1e-12
        vmax = float(np.nanmax(show)) if np.isfinite(show).any() else 1.0
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = Normalize(vmin=float(np.nanmin(show)), vmax=float(np.nanmax(show)))
    im = ax.imshow(show, origin="lower", extent=extent, norm=norm)
    _, _, xlabel, ylabel = projection_axes(axis)
    ax.set_xlabel(f"{xlabel} [kpc]")
    ax.set_ylabel(f"{ylabel} [kpc]")
    ax.set_title(title or f"{PTYPE_NAMES.get(ptype, f'PartType{ptype}')} density map")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("projected mass" if weight == "mass" else weight)
    fig.tight_layout()
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)
    return output_png


def plot_ic_summary(
    input_file: str | Path,
    output_png: str | Path,
    axis: str = "z",
    width: float = 25.0,
    npix: int = 384,
    components: tuple[int, ...] = (0, 1, 4),
) -> Path:
    data, _ = read_gadget(input_file)
    report = file_report(data)
    ncols = len([p for p in components if p in data])
    if ncols == 0:
        raise ValueError("No requested components are present.")
    fig = plt.figure(figsize=(5.4 * ncols, 7.0), dpi=150)
    gs = fig.add_gridspec(2, ncols, height_ratios=[4.0, 1.7])

    col = 0
    for ptype in components:
        if ptype not in data:
            continue
        ax = fig.add_subplot(gs[0, col])
        ps = data[ptype]
        H, extent = hist2d_density(ps, axis=axis, width=width, npix=npix, weight="mass")
        show = np.where(H > 0, H, np.nan)
        if np.isfinite(show).any():
            norm = LogNorm(vmin=max(float(np.nanmin(show)), 1e-12), vmax=float(np.nanmax(show)))
        else:
            norm = Normalize()
        im = ax.imshow(show, origin="lower", extent=extent, norm=norm)
        _, _, xlabel, ylabel = projection_axes(axis)
        ax.set_xlabel(f"{xlabel} [kpc]")
        ax.set_ylabel(f"{ylabel} [kpc]")
        ax.set_title(PTYPE_NAMES.get(ptype, f"PartType{ptype}"))
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.046)

        ax_txt = fig.add_subplot(gs[1, col])
        ax_txt.axis("off")
        comp = report.get(PTYPE_NAMES.get(ptype, ""), {})
        lines = [
            f"N = {comp.get('N', 0):,}",
            f"Mtot = {comp.get('Mtot', np.nan):.4e}",
            f"m_med = {comp.get('m_median', np.nan):.4e}",
            f"m_min/m_max = {comp.get('m_min', np.nan):.3e} / {comp.get('m_max', np.nan):.3e}",
            f"r_half = {comp.get('rhalf_mass_kpc', np.nan):.3f} kpc",
            f"r_max = {comp.get('rmax_kpc', np.nan):.3f} kpc",
            f"min NN = {comp.get('deg_min_nn_kpc', np.nan):.3e} kpc",
            f"N(4th<1e-12) = {comp.get('deg_n_4th_lt_1e-12', 0)}",
        ]
        ax_txt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9)
        col += 1

    fig.suptitle(str(Path(input_file).name), y=0.995)
    fig.tight_layout()
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)
    return output_png
