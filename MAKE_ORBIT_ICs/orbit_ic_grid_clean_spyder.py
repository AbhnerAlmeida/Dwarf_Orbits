#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orbit_ic_grid_clean_spyder.py

Spyder-clean workflow to generate and inspect the orbit-IC table.
Put this file in the same directory as orbit_ic_grid_clean.py and run cell by cell.
"""

# %% Imports
from orbit_ic_grid_clean import (
    OrbitGridConfig,
    run_orbit_grid,
    orbit_info_table,
    save_orbit_tables,
    plot_orbit_from_row,
)

# %% Configuration
cfg = OrbitGridConfig(
    velocity_mode="velocity_fraction_grid",

    # Host MW-like in a Hernquist potential
    M_host_msun=1.0e12,
    a_host_kpc=30.0,

    # Dwarf mass
    satellite_masses_msun={
        "massive": 3.9e10,
    },

    # Fixed initial position
    x0_kpc=150.0,
    y0_kpc=80.0,

    # f_E = vtotal / vesc(r0)
    # smaller => more bound; larger => less bound / higher energy
    velocity_energy_fractions={
        "E_low_more_bound": 0.45,
        "E_mid": 0.60,
        "E_high_less_bound": 0.75,
    },

    # f_T = vt / vtotal
    # smaller => more radial; larger => more tangential at the initial point
    tangential_velocity_fractions={
        "L_low_radial": 0.20,
        "L_mid": 0.50,
        "L_high": 0.80,
    },

    # Initial infall and prograde orbit in the xy plane
    radial_sign=-1.0,
    tangential_sign=+1.0,

    # Test integration
    dt_gyr=0.003,
    integrate_tmax_gyr=8.0,
    apo_max_gyr=6.0,

    # If True, dynamical friction affects only the test integration/events.
    # It does not change the initial eps, j, or eta construction.
    use_df=True,
)

cfg

# %% Run the grid
df = run_orbit_grid(cfg, verbose=True)
table = orbit_info_table(df)

# %% Print compact table
print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# %% Save CSV outputs
paths = save_orbit_tables(df, output_dir="orbit_ic_clean_outputs")
paths

# %% Minimal comparison: does L_mid keep f_T, eta, or j fixed?
compare_cols = [
    "energy_label",
    "L_label",
    "f_energy_vtot_over_vesc",
    "f_tangential_vt_over_vtot",
    "eps_specific_kms2",
    "j_specific_kpc_kms",
    "jcirc_eps_kpc_kms",
    "eta_j_over_jcircE",
    "local_circularity_proxy_j_over_RVc",
    "rperi1_kpc",
    "rapo1_after_p1_kpc",
    "status",
]
compare_cols = [c for c in compare_cols if c in table.columns]
print(table[compare_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# %% Optional: plot one orbit
# Example: E_mid + L_mid
row = table[(table["energy_label"] == "E_mid") & (table["L_label"] == "L_mid")].iloc[0]
fig, axes, orbit = plot_orbit_from_row(row, cfg)
