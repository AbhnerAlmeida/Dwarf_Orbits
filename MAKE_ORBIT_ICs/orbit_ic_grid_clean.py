#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orbit_ic_grid_clean.py

Clean orbital-IC table generator for dwarf-satellite orbit experiments.

Purpose
-------
Generate a compact table of initial orbital conditions for a satellite placed at
fixed (x0, y0, z0=0) in a Hernquist host potential.

The default grid is:

    f_E = v_total / v_escape(r0)
    f_T = v_tangential / v_total

For every grid point, the script computes:
    - Cartesian initial velocity (vx0, vy0, vz0)
    - radial/tangential velocity
    - specific orbital energy eps
    - specific angular momentum j
    - true circularity eta = j / j_circ(eps)
    - local proxy j / [r0 V_circ(r0)]
    - first pericentre and first post-pericentre apocentre from a test integration

Important
---------
In velocity_fraction_grid mode, the label L_mid fixes f_T, not eta and not j.
The output table therefore includes eta so you can check what circularity each
orbit actually has.

Units
-----
Distance: kpc
Mass:     Msun
Velocity: km/s
Energy:   (km/s)^2
Angular momentum: kpc km/s
Time:     Gyr
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
import math

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


# =============================================================================
# Constants and unit conversions
# =============================================================================

G_KPC_KMS2_MSUN = 4.30091e-6
KMS_TO_KPCGYR = 1.022712165045695
KPCGYR_TO_KMS = 1.0 / KMS_TO_KPCGYR
G_INT = G_KPC_KMS2_MSUN * KMS_TO_KPCGYR**2  # kpc^3 / (Msun Gyr^2)


def kms_to_kpcgyr(v_kms: float) -> float:
    return float(v_kms) * KMS_TO_KPCGYR


def kpcgyr_to_kms(v_kpcgyr: float) -> float:
    return float(v_kpcgyr) * KPCGYR_TO_KMS


# =============================================================================
# Hernquist host potential
# =============================================================================


def phi_hernquist_kms2(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    """Hernquist potential Phi(r) in (km/s)^2."""
    r = max(float(r_kpc), 0.0)
    return -G_KPC_KMS2_MSUN * M_msun / (r + a_kpc)


def phi_hernquist_int(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    """Hernquist potential Phi(r) in kpc^2/Gyr^2."""
    return phi_hernquist_kms2(r_kpc, M_msun, a_kpc) * KMS_TO_KPCGYR**2


def rho_hernquist_msun_kpc3(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    r = float(r_kpc)
    if r <= 0:
        return np.inf
    return M_msun * a_kpc / (2.0 * math.pi * r * (r + a_kpc) ** 3)


def vcirc_hernquist_kms(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    """Circular speed in km/s."""
    r = float(r_kpc)
    if r <= 0:
        return 0.0
    return math.sqrt(G_KPC_KMS2_MSUN * M_msun * r / (r + a_kpc) ** 2)


def vcirc_hernquist_int(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    return kms_to_kpcgyr(vcirc_hernquist_kms(r_kpc, M_msun, a_kpc))


def vesc_hernquist_kms(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    """Escape speed in km/s."""
    phi = phi_hernquist_kms2(r_kpc, M_msun, a_kpc)
    return math.sqrt(max(0.0, -2.0 * phi))


def eps_circ_hernquist_kms2(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    vc = vcirc_hernquist_kms(r_kpc, M_msun, a_kpc)
    return 0.5 * vc * vc + phi_hernquist_kms2(r_kpc, M_msun, a_kpc)


def h_circ_hernquist_kpckms(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    return float(r_kpc) * vcirc_hernquist_kms(r_kpc, M_msun, a_kpc)


def rcirc_from_eps_hernquist_kpc(
    eps_kms2: float,
    M_msun: float,
    a_kpc: float,
    r_min: float = 1.0e-4,
    r_max: float = 1.0e6,
    max_iter: int = 300,
) -> float:
    """Radius of the circular orbit with the same specific energy."""
    if not np.isfinite(eps_kms2) or eps_kms2 >= 0:
        return np.nan

    def f(r: float) -> float:
        return eps_circ_hernquist_kms2(r, M_msun, a_kpc) - eps_kms2

    lo = float(r_min)
    hi = float(r_max)
    flo = f(lo)
    fhi = f(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        return np.nan

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if not np.isfinite(fm):
            return np.nan
        if abs(fm) < 1.0e-10:
            return mid
        if flo * fm <= 0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return 0.5 * (lo + hi)


def h_circ_from_eps_hernquist_kpckms(eps_kms2: float, M_msun: float, a_kpc: float) -> float:
    rc = rcirc_from_eps_hernquist_kpc(eps_kms2, M_msun, a_kpc)
    if not np.isfinite(rc):
        return np.nan
    return h_circ_hernquist_kpckms(rc, M_msun, a_kpc)


def acceleration_gravity_int(x: float, y: float, M_msun: float, a_kpc: float) -> Tuple[float, float]:
    """Hernquist gravitational acceleration in kpc/Gyr^2."""
    r2 = x * x + y * y
    r = math.sqrt(r2)
    if r <= 0:
        return 0.0, 0.0
    fac = -G_INT * M_msun / (r * (r + a_kpc) ** 2)
    return fac * x, fac * y


# =============================================================================
# Optional Chandrasekhar dynamical friction for the orbit integration
# =============================================================================


def chandra_F(X: float) -> float:
    if X <= 0:
        return 0.0
    return math.erf(X) - (2.0 * X / math.sqrt(math.pi)) * math.exp(-X * X)


def sigma_local_int(r_kpc: float, M_msun: float, a_kpc: float) -> float:
    return vcirc_hernquist_int(r_kpc, M_msun, a_kpc) / math.sqrt(2.0)


def acceleration_df_int(
    x: float,
    y: float,
    vx: float,
    vy: float,
    M_host_msun: float,
    a_host_kpc: float,
    M_sat_msun: float,
    lnLambda: float,
    sigma_mode: str = "local",
    sigma_const_kms: Optional[float] = None,
) -> Tuple[float, float]:
    """Chandrasekhar dynamical-friction acceleration in kpc/Gyr^2."""
    if M_sat_msun <= 0 or lnLambda <= 0:
        return 0.0, 0.0

    v2 = vx * vx + vy * vy
    v = math.sqrt(v2)
    if v <= 0:
        return 0.0, 0.0

    r = math.sqrt(x * x + y * y)
    rho = rho_hernquist_msun_kpc3(r, M_host_msun, a_host_kpc)

    if sigma_mode == "local":
        sigma = sigma_local_int(r, M_host_msun, a_host_kpc)
    elif sigma_mode == "constant":
        if sigma_const_kms is None or sigma_const_kms <= 0:
            raise ValueError("sigma_mode='constant' requires sigma_const_kms > 0.")
        sigma = kms_to_kpcgyr(sigma_const_kms)
    else:
        raise ValueError("sigma_mode must be 'local' or 'constant'.")

    if sigma <= 0 or not np.isfinite(rho):
        return 0.0, 0.0

    X = v / (math.sqrt(2.0) * sigma)
    FX = chandra_F(X)
    coef = -4.0 * math.pi * G_INT * G_INT * M_sat_msun * rho * lnLambda * FX / (v ** 3)
    return coef * vx, coef * vy


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class OrbitGridConfig:
    """Configuration for the clean orbit-IC table."""

    velocity_mode: str = "velocity_fraction_grid"

    # Host model
    M_host_msun: float = 1.0e12
    a_host_kpc: float = 30.0

    # Satellite mass grid
    satellite_masses_msun: Mapping[str, float] = field(default_factory=lambda: {"massive": 3.9e10})

    # Fixed initial position
    x0_kpc: float = 150.0
    y0_kpc: float = 80.0

    # f_E = vtotal / vesc(r0)
    velocity_energy_fractions: Mapping[str, float] = field(
        default_factory=lambda: {
            "E_low_more_bound": 0.45,
            "E_mid": 0.60,
            "E_high_less_bound": 0.75,
        }
    )

    # f_T = vt / vtotal
    tangential_velocity_fractions: Mapping[str, float] = field(
        default_factory=lambda: {
            "L_low_radial": 0.20,
            "L_mid": 0.50,
            "L_high": 0.80,
        }
    )

    radial_sign: float = -1.0
    tangential_sign: float = +1.0

    # Integration settings
    dt_gyr: float = 0.003
    integrate_tmax_gyr: float = 8.0
    apo_max_gyr: float = 6.0

    # Dynamical friction. If True, it affects only the orbit integration/events,
    # not the initial eps/j/eta construction.
    use_df: bool = True
    lnLambda: float = 3.0
    sigma_mode: str = "local"
    sigma_const_kms: Optional[float] = None

    require_initial_infall: bool = True

    def validate(self) -> None:
        if self.velocity_mode != "velocity_fraction_grid":
            raise ValueError("This clean version currently supports velocity_mode='velocity_fraction_grid'.")
        if self.dt_gyr <= 0:
            raise ValueError("dt_gyr must be > 0.")
        if self.integrate_tmax_gyr <= 0:
            raise ValueError("integrate_tmax_gyr must be > 0.")
        if self.apo_max_gyr <= 0:
            raise ValueError("apo_max_gyr must be > 0.")
        if math.hypot(self.x0_kpc, self.y0_kpc) <= 0:
            raise ValueError("Initial radius must be > 0.")
        for name, value in self.velocity_energy_fractions.items():
            if not (0.0 < value < 1.0):
                raise ValueError(f"velocity_energy_fractions['{name}'] must satisfy 0 < f_E < 1.")
        for name, value in self.tangential_velocity_fractions.items():
            if not (0.0 <= value < 1.0):
                raise ValueError(f"tangential_velocity_fractions['{name}'] must satisfy 0 <= f_T < 1.")
        for name, value in self.satellite_masses_msun.items():
            if value <= 0:
                raise ValueError(f"satellite_masses_msun['{name}'] must be > 0.")


# =============================================================================
# Grid construction
# =============================================================================


def _velocity_components_from_fractions(
    x0: float,
    y0: float,
    f_E: float,
    f_T: float,
    M_host_msun: float,
    a_host_kpc: float,
    radial_sign: float = -1.0,
    tangential_sign: float = +1.0,
) -> Dict[str, float]:
    """Return orbital quantities for one fixed-position velocity-fraction IC."""
    r0 = math.hypot(x0, y0)
    vesc = vesc_hernquist_kms(r0, M_host_msun, a_host_kpc)
    vcirc0 = vcirc_hernquist_kms(r0, M_host_msun, a_host_kpc)

    vtotal = f_E * vesc
    vt_abs = f_T * vtotal
    vr_abs = math.sqrt(max(0.0, vtotal * vtotal - vt_abs * vt_abs))

    vr = math.copysign(vr_abs, radial_sign)
    vt = math.copysign(vt_abs, tangential_sign)

    erx, ery = x0 / r0, y0 / r0
    etx, ety = -y0 / r0, x0 / r0

    vx = vr * erx + vt * etx
    vy = vr * ery + vt * ety

    eps = 0.5 * (vx * vx + vy * vy) + phi_hernquist_kms2(r0, M_host_msun, a_host_kpc)
    jz = x0 * vy - y0 * vx
    j = abs(jz)

    rcirc = rcirc_from_eps_hernquist_kpc(eps, M_host_msun, a_host_kpc)
    jcirc = h_circ_from_eps_hernquist_kpckms(eps, M_host_msun, a_host_kpc)
    eta = j / jcirc if np.isfinite(jcirc) and jcirc > 0 else np.nan

    return {
        "x0_kpc": float(x0),
        "y0_kpc": float(y0),
        "z0_kpc": 0.0,
        "r0_kpc": float(r0),
        "vx0_kms": float(vx),
        "vy0_kms": float(vy),
        "vz0_kms": 0.0,
        "vr0_kms": float(vr),
        "vt0_kms": float(abs(vt)),
        "vtotal_kms": float(vtotal),
        "vesc_kms": float(vesc),
        "vcirc_at_r0_kms": float(vcirc0),
        "vtotal_over_vesc": float(vtotal / vesc) if vesc > 0 else np.nan,
        "vtotal_over_vcirc": float(vtotal / vcirc0) if vcirc0 > 0 else np.nan,
        "local_tangential_fraction": float(abs(vt) / vtotal) if vtotal > 0 else np.nan,
        "flight_angle_from_radial_deg": float(np.degrees(np.arctan2(abs(vt), abs(vr)))) if abs(vr) > 0 else 90.0,
        "eps_specific_kms2": float(eps),
        "jz_specific_kpc_kms": float(jz),
        "j_specific_kpc_kms": float(j),
        "rcirc_equiv_kpc": float(rcirc) if np.isfinite(rcirc) else np.nan,
        "jcirc_eps_kpc_kms": float(jcirc) if np.isfinite(jcirc) else np.nan,
        "eta_j_over_jcircE": float(eta) if np.isfinite(eta) else np.nan,
        "local_circularity_proxy_j_over_RVc": float(j / (r0 * vcirc0)) if r0 > 0 and vcirc0 > 0 else np.nan,
    }


# =============================================================================
# Orbit integration and event detection
# =============================================================================


def radial_velocity_int(x: float, y: float, vx: float, vy: float) -> float:
    r = math.hypot(x, y)
    if r <= 0:
        return np.nan
    return (x * vx + y * vy) / r


def derivs_int(state: np.ndarray, cfg: OrbitGridConfig, M_sat_msun: float) -> np.ndarray:
    x, y, vx, vy = state
    axg, ayg = acceleration_gravity_int(x, y, cfg.M_host_msun, cfg.a_host_kpc)
    if cfg.use_df:
        axd, ayd = acceleration_df_int(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            M_host_msun=cfg.M_host_msun,
            a_host_kpc=cfg.a_host_kpc,
            M_sat_msun=M_sat_msun,
            lnLambda=cfg.lnLambda,
            sigma_mode=cfg.sigma_mode,
            sigma_const_kms=cfg.sigma_const_kms,
        )
    else:
        axd, ayd = 0.0, 0.0
    return np.array([vx, vy, axg + axd, ayg + ayd], dtype=float)


def rk4_step_int(state: np.ndarray, dt_gyr: float, cfg: OrbitGridConfig, M_sat_msun: float) -> np.ndarray:
    k1 = derivs_int(state, cfg, M_sat_msun)
    k2 = derivs_int(state + 0.5 * dt_gyr * k1, cfg, M_sat_msun)
    k3 = derivs_int(state + 0.5 * dt_gyr * k2, cfg, M_sat_msun)
    k4 = derivs_int(state + dt_gyr * k3, cfg, M_sat_msun)
    return state + (dt_gyr / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _interp_turn(t0: float, r0: float, vr0: float, t1: float, r1: float, vr1: float) -> Tuple[float, float]:
    dv = vr1 - vr0
    f = 0.5 if dv == 0 else -vr0 / dv
    f = max(0.0, min(1.0, f))
    return t0 + f * (t1 - t0), r0 + f * (r1 - r0)


def integrate_orbit(
    x0_kpc: float,
    y0_kpc: float,
    vx0_kms: float,
    vy0_kms: float,
    M_sat_msun: float,
    cfg: OrbitGridConfig,
    store_trajectory: bool = False,
) -> Dict[str, object]:
    """Integrate one orbit and detect first pericentre and apocentre."""
    state = np.array(
        [x0_kpc, y0_kpc, kms_to_kpcgyr(vx0_kms), kms_to_kpcgyr(vy0_kms)],
        dtype=float,
    )

    t = 0.0
    x, y, vx, vy = state
    r_prev = math.hypot(x, y)
    vr_prev = radial_velocity_int(x, y, vx, vy)
    events: List[Dict[str, float]] = []
    trajectory: List[Dict[str, float]] = []

    if store_trajectory:
        trajectory.append({
            "t_gyr": t,
            "x_kpc": x,
            "y_kpc": y,
            "r_kpc": r_prev,
            "vx_kms": kpcgyr_to_kms(vx),
            "vy_kms": kpcgyr_to_kms(vy),
            "vr_kms": kpcgyr_to_kms(vr_prev),
        })

    nsteps = int(math.ceil(cfg.integrate_tmax_gyr / cfg.dt_gyr))
    for _ in range(nsteps):
        state_new = rk4_step_int(state, cfg.dt_gyr, cfg, M_sat_msun)
        t_new = t + cfg.dt_gyr
        x1, y1, vx1, vy1 = state_new
        r_new = math.hypot(x1, y1)
        vr_new = radial_velocity_int(x1, y1, vx1, vy1)

        if np.isfinite(vr_prev) and np.isfinite(vr_new):
            if vr_prev < 0.0 and vr_new >= 0.0:
                te, re = _interp_turn(t, r_prev, vr_prev, t_new, r_new, vr_new)
                events.append({"type": "peri", "t_gyr": te, "r_kpc": re})
            elif vr_prev > 0.0 and vr_new <= 0.0:
                te, re = _interp_turn(t, r_prev, vr_prev, t_new, r_new, vr_new)
                events.append({"type": "apo", "t_gyr": te, "r_kpc": re})

        state = state_new
        t = t_new
        r_prev = r_new
        vr_prev = vr_new

        if store_trajectory:
            trajectory.append({
                "t_gyr": t,
                "x_kpc": x1,
                "y_kpc": y1,
                "r_kpc": r_new,
                "vx_kms": kpcgyr_to_kms(vx1),
                "vy_kms": kpcgyr_to_kms(vy1),
                "vr_kms": kpcgyr_to_kms(vr_new),
            })

        # Stop after first post-pericentre apocentre if found.
        peris = [ev for ev in events if ev["type"] == "peri"]
        if peris:
            apos_after = [ev for ev in events if ev["type"] == "apo" and ev["t_gyr"] > peris[0]["t_gyr"]]
            if apos_after:
                break

    out: Dict[str, object] = {"events": events, "final_state": state, "t_final_gyr": t}
    if store_trajectory:
        out["trajectory"] = pd.DataFrame(trajectory)
    return out


def summarize_events(events: List[Dict[str, float]], apo_max_gyr: float) -> Dict[str, object]:
    peris = [ev for ev in events if ev["type"] == "peri"]
    apos = [ev for ev in events if ev["type"] == "apo"]
    apos_after_p1 = [ev for ev in apos if peris and ev["t_gyr"] > peris[0]["t_gyr"]]

    rperi = peris[0]["r_kpc"] if peris else np.nan
    tperi = peris[0]["t_gyr"] if peris else np.nan
    rapo = apos_after_p1[0]["r_kpc"] if apos_after_p1 else np.nan
    tapo = apos_after_p1[0]["t_gyr"] if apos_after_p1 else np.nan

    if not np.isfinite(tperi):
        status = "no_pericentre"
    elif not np.isfinite(tapo):
        status = "no_apocentre_after_pericentre"
    elif tapo <= apo_max_gyr:
        status = "selected"
    else:
        status = "late_apocentre"

    return {
        "status": status,
        "rperi1_kpc": rperi,
        "t_peri1_gyr": tperi,
        "rapo1_after_p1_kpc": rapo,
        "t_apo1_after_p1_gyr": tapo,
        "dt_peri_to_apo_gyr": tapo - tperi if np.isfinite(tapo) and np.isfinite(tperi) else np.nan,
        "rapo_over_rperi": rapo / rperi if np.isfinite(rapo) and np.isfinite(rperi) and rperi > 0 else np.nan,
        "apo1_within_limit": int(np.isfinite(tapo) and tapo <= apo_max_gyr),
    }


# =============================================================================
# Public API
# =============================================================================


def run_orbit_grid(cfg: OrbitGridConfig, verbose: bool = True) -> pd.DataFrame:
    """Build the velocity-fraction grid and return the full table."""
    cfg.validate()

    rows: List[Dict[str, object]] = []
    n_total = (
        len(cfg.satellite_masses_msun)
        * len(cfg.velocity_energy_fractions)
        * len(cfg.tangential_velocity_fractions)
    )
    counter = 0

    for mass_label, M_sat in cfg.satellite_masses_msun.items():
        for energy_label, f_E in cfg.velocity_energy_fractions.items():
            for L_label, f_T in cfg.tangential_velocity_fractions.items():
                counter += 1
                if verbose:
                    print(f"[{counter:02d}/{n_total:02d}] {mass_label} | {energy_label} | {L_label}")

                q = _velocity_components_from_fractions(
                    x0=cfg.x0_kpc,
                    y0=cfg.y0_kpc,
                    f_E=f_E,
                    f_T=f_T,
                    M_host_msun=cfg.M_host_msun,
                    a_host_kpc=cfg.a_host_kpc,
                    radial_sign=cfg.radial_sign,
                    tangential_sign=cfg.tangential_sign,
                )

                row: Dict[str, object] = {
                    "grid_index": counter,
                    "mass_label": mass_label,
                    "energy_label": energy_label,
                    "L_label": L_label,
                    "M_host_msun": float(cfg.M_host_msun),
                    "a_host_kpc": float(cfg.a_host_kpc),
                    "M_sat_msun": float(M_sat),
                    "use_df": bool(cfg.use_df),
                    "lnLambda": float(cfg.lnLambda),
                    "f_energy_vtot_over_vesc": float(f_E),
                    "f_tangential_vt_over_vtot": float(f_T),
                }
                row.update(q)

                if cfg.require_initial_infall and not (row["vr0_kms"] < 0):
                    row.update({"status": "not_initially_infalling"})
                else:
                    integ = integrate_orbit(
                        x0_kpc=float(row["x0_kpc"]),
                        y0_kpc=float(row["y0_kpc"]),
                        vx0_kms=float(row["vx0_kms"]),
                        vy0_kms=float(row["vy0_kms"]),
                        M_sat_msun=float(M_sat),
                        cfg=cfg,
                        store_trajectory=False,
                    )
                    row.update(summarize_events(integ["events"], cfg.apo_max_gyr))

                rows.append(row)

    return pd.DataFrame(rows)


def orbit_info_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return the clean comparison table with the most useful columns."""
    cols = [
        "grid_index",
        "mass_label",
        "M_sat_msun",
        "energy_label",
        "L_label",
        "status",
        "f_energy_vtot_over_vesc",
        "f_tangential_vt_over_vtot",
        "x0_kpc",
        "y0_kpc",
        "r0_kpc",
        "vx0_kms",
        "vy0_kms",
        "vr0_kms",
        "vt0_kms",
        "vtotal_kms",
        "vesc_kms",
        "vcirc_at_r0_kms",
        "eps_specific_kms2",
        "j_specific_kpc_kms",
        "jcirc_eps_kpc_kms",
        "eta_j_over_jcircE",
        "local_circularity_proxy_j_over_RVc",
        "flight_angle_from_radial_deg",
        "rcirc_equiv_kpc",
        "rperi1_kpc",
        "t_peri1_gyr",
        "rapo1_after_p1_kpc",
        "t_apo1_after_p1_gyr",
        "rapo_over_rperi",
        "apo1_within_limit",
    ]
    return df[[c for c in cols if c in df.columns]].copy()


def save_orbit_tables(df: pd.DataFrame, output_dir: str | Path = "orbit_ic_clean_outputs") -> Dict[str, Path]:
    """Save full and compact tables to CSV."""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    full_path = outdir / "orbit_grid_full.csv"
    compact_path = outdir / "orbit_grid_compact.csv"
    df.to_csv(full_path, index=False)
    orbit_info_table(df).to_csv(compact_path, index=False)
    return {"full": full_path, "compact": compact_path}


def plot_orbit_from_row(row: pd.Series | Dict[str, object], cfg: OrbitGridConfig):
    """Plot x-y orbit, R(t), and v_rad(t) for one row."""
    if plt is None:
        raise ImportError("matplotlib is not available.")
    if isinstance(row, pd.Series):
        row = row.to_dict()

    res = integrate_orbit(
        x0_kpc=float(row["x0_kpc"]),
        y0_kpc=float(row["y0_kpc"]),
        vx0_kms=float(row["vx0_kms"]),
        vy0_kms=float(row["vy0_kms"]),
        M_sat_msun=float(row["M_sat_msun"]),
        cfg=cfg,
        store_trajectory=True,
    )
    tr = res["trajectory"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(tr["x_kpc"], tr["y_kpc"])
    axes[0].scatter([0], [0], marker="x", s=80)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x [kpc]")
    axes[0].set_ylabel("y [kpc]")
    axes[0].set_title("Orbit")

    axes[1].plot(tr["t_gyr"], tr["r_kpc"])
    axes[1].set_xlabel("t [Gyr]")
    axes[1].set_ylabel("R [kpc]")
    axes[1].set_title("Radius")

    axes[2].plot(tr["t_gyr"], tr["vr_kms"])
    axes[2].axhline(0, linestyle="--", linewidth=1)
    axes[2].set_xlabel("t [Gyr]")
    axes[2].set_ylabel(r"$v_{rad}$ [km/s]")
    axes[2].set_title("Radial velocity")

    for ev in res["events"]:
        for ax in axes[1:]:
            ax.axvline(ev["t_gyr"], linestyle=":", linewidth=1)
        axes[1].annotate(ev["type"], (ev["t_gyr"], ev["r_kpc"]), fontsize=8)

    fig.tight_layout()
    return fig, axes, res



def plot_radius_grid_r_over_r200(
    df: pd.DataFrame,
    cfg: OrbitGridConfig,
    mass_label: Optional[str] = None,
    r200_kpc: float = 210.0,
    energy_order: Optional[List[str]] = None,
    L_order: Optional[List[str]] = None,
    tmax_gyr: Optional[float] = None,
    show_events: bool = True,
    annotate: bool = True,
    sharey: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
):
    """Plot a grid of orbital radius histories R/R200(t).

    Rows correspond to energy labels and columns correspond to angular-momentum
    / tangential-fraction labels. This is the compact plot for seeing the
    "shape" of each orbit in the grid.

    Parameters
    ----------
    df:
        Output table from run_orbit_grid. It can be either the full dataframe or
        the compact table from orbit_info_table, as long as it contains the IC
        columns x0/y0/vx0/vy0 and M_sat_msun.
    cfg:
        OrbitGridConfig used to build the grid.
    mass_label:
        Which mass label to plot. If None and the dataframe has only one mass,
        that mass is used automatically.
    r200_kpc:
        Radius used to normalize R(t). For your MW-like host, 210 kpc is a
        reasonable default if you want consistency with the Gadget analysis.
    energy_order, L_order:
        Optional explicit ordering for rows and columns. By default, the order in
        cfg.velocity_energy_fractions and cfg.tangential_velocity_fractions is
        used.
    tmax_gyr:
        Optional maximum time shown on the x-axis. The integration itself uses
        cfg.integrate_tmax_gyr.
    show_events:
        Draw vertical markers for pericentre/apocentre events.
    annotate:
        Include eta, pericentre, apocentre and status in each panel title.
    sharey:
        Share y-axis between panels.
    figsize:
        Optional matplotlib figure size.

    Returns
    -------
    fig, axes, trajectories
        trajectories is a dictionary keyed by (energy_label, L_label), containing
        the integrated trajectory DataFrame for each panel.
    """
    if plt is None:
        raise ImportError("matplotlib is not available.")

    if r200_kpc <= 0:
        raise ValueError("r200_kpc must be > 0.")

    plot_df = df.copy()

    if "M_sat_msun" not in plot_df.columns:
        raise ValueError(
            "The dataframe must include M_sat_msun. Use the full df from "
            "run_orbit_grid(), or regenerate orbit_info_table() with the updated script."
        )

    if mass_label is None:
        labels = list(pd.unique(plot_df["mass_label"])) if "mass_label" in plot_df.columns else []
        if len(labels) == 1:
            mass_label = labels[0]
        elif len(labels) > 1:
            raise ValueError(f"mass_label is required because multiple masses exist: {labels}")

    if mass_label is not None and "mass_label" in plot_df.columns:
        plot_df = plot_df[plot_df["mass_label"] == mass_label].copy()

    if plot_df.empty:
        raise ValueError("No rows available for the requested mass_label.")

    if energy_order is None:
        energy_order = list(cfg.velocity_energy_fractions.keys())
    if L_order is None:
        L_order = list(cfg.tangential_velocity_fractions.keys())

    nrow = len(energy_order)
    ncol = len(L_order)
    if nrow == 0 or ncol == 0:
        raise ValueError("energy_order and L_order must be non-empty.")

    if figsize is None:
        figsize = (4.3 * ncol, 3.2 * nrow)

    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, sharex=True, sharey=sharey)
    axes = np.asarray(axes).reshape(nrow, ncol)
    trajectories: Dict[Tuple[str, str], pd.DataFrame] = {}

    for i, e_label in enumerate(energy_order):
        for j, l_label in enumerate(L_order):
            ax = axes[i, j]
            sub = plot_df[(plot_df["energy_label"] == e_label) & (plot_df["L_label"] == l_label)]

            if sub.empty:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{e_label}\n{l_label}", fontsize=9)
                continue

            row = sub.iloc[0].to_dict()
            if any(key not in row or pd.isna(row[key]) for key in ["x0_kpc", "y0_kpc", "vx0_kms", "vy0_kms", "M_sat_msun"]):
                ax.text(0.5, 0.5, "invalid IC", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{e_label}\n{l_label}", fontsize=9)
                continue

            res = integrate_orbit(
                x0_kpc=float(row["x0_kpc"]),
                y0_kpc=float(row["y0_kpc"]),
                vx0_kms=float(row["vx0_kms"]),
                vy0_kms=float(row["vy0_kms"]),
                M_sat_msun=float(row["M_sat_msun"]),
                cfg=cfg,
                store_trajectory=True,
            )
            tr = res["trajectory"].copy()
            tr["R_over_R200"] = tr["r_kpc"] / float(r200_kpc)
            trajectories[(e_label, l_label)] = tr

            m = np.ones(len(tr), dtype=bool)
            if tmax_gyr is not None:
                m = tr["t_gyr"].values <= float(tmax_gyr)

            ax.plot(tr.loc[m, "t_gyr"], tr.loc[m, "R_over_R200"], linewidth=1.8)

            if show_events:
                for ev in res["events"]:
                    if tmax_gyr is None or ev["t_gyr"] <= tmax_gyr:
                        ax.axvline(ev["t_gyr"], linestyle=":", linewidth=1)
                        ax.annotate(
                            ev["type"],
                            xy=(ev["t_gyr"], ev["r_kpc"] / float(r200_kpc)),
                            xytext=(3, 3),
                            textcoords="offset points",
                            fontsize=7,
                        )

            if annotate:
                eta = row.get("eta_j_over_jcircE", np.nan)
                rp = row.get("rperi1_kpc", np.nan)
                ra = row.get("rapo1_after_p1_kpc", np.nan)
                status = row.get("status", "")
                title = (
                    f"{e_label}\n{l_label}\n"
                    f"eta={eta:.2f}, rp/R200={rp/r200_kpc:.2f}, ra/R200={ra/r200_kpc:.2f}\n"
                    f"{status}"
                )
            else:
                title = f"{e_label}\n{l_label}"
            ax.set_title(title, fontsize=8.5)

            if i == nrow - 1:
                ax.set_xlabel("t [Gyr]")
            if j == 0:
                ax.set_ylabel(r"$R/R_{200}$")
            ax.grid(alpha=0.25)

    suptitle = "Orbit grid: R/R200(t)"
    if mass_label is not None:
        suptitle += f" | mass_label={mass_label}"
    suptitle += f" | R200={r200_kpc:.1f} kpc"
    fig.suptitle(suptitle, y=1.01)
    fig.tight_layout()
    return fig, axes, trajectories

def default_cfg_for_abhner() -> OrbitGridConfig:
    """Return the clean cfg supplied in the conversation."""
    return OrbitGridConfig(
        velocity_mode="velocity_fraction_grid",
        M_host_msun=1.0e12,
        a_host_kpc=30.0,
        satellite_masses_msun={"massive": 3.9e10},
        x0_kpc=150.0,
        y0_kpc=80.0,
        velocity_energy_fractions={
            "E_low_more_bound": 0.45,
            "E_mid": 0.60,
            "E_high_less_bound": 0.75,
        },
        tangential_velocity_fractions={
            "L_low_radial": 0.20,
            "L_mid": 0.50,
            "L_high": 0.80,
        },
        radial_sign=-1.0,
        tangential_sign=+1.0,
        dt_gyr=0.003,
        integrate_tmax_gyr=8.0,
        apo_max_gyr=6.0,
        use_df=True,
    )


if __name__ == "__main__":
    cfg = default_cfg_for_abhner()
    df = run_orbit_grid(cfg, verbose=True)
    table = orbit_info_table(df)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    paths = save_orbit_tables(df)
    print("\nSaved:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
