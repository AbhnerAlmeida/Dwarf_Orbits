#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
workflow_gadget_dwarfs_clean.py

Clean Spyder/Jupyter-style driver for the Gadget4 dwarf + CGM project.
Run section by section in Spyder, or copy each block into a notebook.

The heavy analysis functions live in:
  - orbit_satellite_analysis_v02.py        # satellite orbital evolution
  - initial_orbit_diagnostics_clean.py     # initial orbit checks, import-safe
  - dwarf_relaxation_diagnostics.py        # isolated dwarf relaxation
  - analyze_cgm_relaxation.py              # gas-only CGM relaxation
  - plot_functions_gadget.py               # publication-style comparison plots
"""

# %% Imports
from pathlib import Path

from orbit_satellite_analysis_v02 import (
    AnalysisConfig,
    HostHaloConfig,
    analyze_all,
    compare_labels,
    inspect_snapshot_structure,
)

from plot_functions_gadget import (
    plot_standard_gadget_suite,
    plot_main_comparison_panel,
    plot_mass_budget,
    plot_retained_fraction,
    plot_ram_pressure_panel,
    plot_star_formation_panel,
)

from initial_orbit_diagnostics_clean import (
    InitialOrbitConfig,
    Units as OrbitUnits,
    Host as OrbitHost,
    analyze_initial_orbits,
)

from analyze_cgm_relaxation import (
    Units as CGMUnits,
    CGMConfig,
    find_snapshots as find_cgm_snapshots,
    analyze_cgm_sequence,
)

# %% Global settings
ROOT_ORBIT = "./../SIMULATIONS/ORBIT/HigherRes"
LABELS = ["E_mid_L_radial", "E_mid_L_mid", "E_mid_L_high"]
OUT_ORBIT = "orbit_analysis_outputs"

MASS_UNIT_TO_MSUN = 1.0e10
LENGTH_UNIT_TO_KPC = 1.0
VELOCITY_UNIT_TO_KMS = 1.0
TIME_UNIT_TO_GYR = 0.977792221

HOST = HostHaloConfig(
    host_center_kpc=(0.0, 0.0, 0.0),
    host_velocity_kms=(0.0, 0.0, 0.0),
    m200_msun=1.0e12,
    r200_kpc=210.0,
    concentration=10.0,
)

# %% Optional: inspect one snapshot before running the full analysis
# inspect_snapshot_structure("./../SIMULATIONS/ORBIT/HigherRes/E_mid_L_mid/output/snapshot_000.hdf5")

# %% 1. Initial-orbit diagnostics
init_cfg = InitialOrbitConfig(
    root=ROOT_ORBIT,
    labels=LABELS,
    output_dir="orbit_initial_diagnostics",
    units=OrbitUnits(
        length_unit_to_kpc=LENGTH_UNIT_TO_KPC,
        velocity_unit_to_kms=VELOCITY_UNIT_TO_KMS,
        mass_unit_to_msun=MASS_UNIT_TO_MSUN,
        time_unit_to_gyr=TIME_UNIT_TO_GYR,
    ),
    host=OrbitHost(
        center_kpc=(0.0, 0.0, 0.0),
        velocity_kms=(0.0, 0.0, 0.0),
        m200_msun=1.0e12,
        r200_kpc=210.0,
        concentration=10.0,
    ),
    center_methods="all",
    preferred_center_mode="inner_stars_dm",
    dm_selection_mode="all",
)

# all_initial_centers, preferred_initial = analyze_initial_orbits(init_cfg)

# %% 2. Full satellite-orbit analysis
cfg = AnalysisConfig(
    root=ROOT_ORBIT,
    labels=LABELS,
    output_dir=OUT_ORBIT,

    length_unit_to_kpc=LENGTH_UNIT_TO_KPC,
    velocity_unit_to_kms=VELOCITY_UNIT_TO_KMS,
    mass_unit_to_msun=MASS_UNIT_TO_MSUN,
    time_unit_to_gyr=TIME_UNIT_TO_GYR,

    host=HOST,

    # Initial satellite gas selection. Keep None unless you know a better
    # physical radius; the code then uses max(default, factor*rhalf_star).
    initial_satellite_gas_radius_kpc=None,
    default_initial_gas_radius_kpc=30.0,

    # In your current setup, PartType1 normally represents the satellite DM only.
    dm_selection_mode="all",

    fixed_aperture_radii_kpc=(1.0, 3.0),

    compute_star_formation=True,
    sfr_unit_to_msun_per_yr=1.0,
    star_forming_sfr_threshold_msun_per_yr=0.0,
    young_star_age_myr=100.0,
    stellar_birth_time_mode="code_time",

    pericentre_reference="first",
    include_all_stars_as_satellite=True,

    make_maps=True,
    make_gifs=True,
    gif_fps=5,
    gif_stride=1,
    verbose=True,
)

# results = analyze_all(cfg)
# compare_labels(results, cfg.output_dir)

# %% 3. Clean comparison plots
# plot_dir = Path(cfg.output_dir) / "gadget_plots"
# phase_xlim = (-1.5, 3.0)
# plot_standard_gadget_suite(results, outdir=plot_dir, phase_xlim=phase_xlim)
# plot_main_comparison_panel(results, outdir=plot_dir, filename="phase_main_comparison_panel", xmode="phase", smooth=True)
# plot_mass_budget(results, outdir=plot_dir, aperture="rhalf", filename="phase_mass_budget_inside_rhalf", xmode="phase", smooth=True, xlim=phase_xlim)
# plot_mass_budget(results, outdir=plot_dir, aperture="1kpc", filename="phase_mass_budget_inside_1kpc", xmode="phase", smooth=True, xlim=phase_xlim)
# plot_retained_fraction(results, outdir=plot_dir, xmode="phase", smooth=True, xlim=phase_xlim)
# plot_ram_pressure_panel(results, outdir=plot_dir, xmode="phase", smooth=True, xlim=phase_xlim)
# plot_star_formation_panel(results, outdir=plot_dir, xmode="phase", smooth=True, xlim=phase_xlim)

# %% 4. Gas-only CGM relaxation analysis
CGM_SNAPSHOT_DIR = "./../SIMULATIONS/RELAX/MW_CGM/output"
CGM_OUT = Path("cgm_relaxation_diagnostics/MW_CGM")

cgm_units = CGMUnits(
    length_unit_to_kpc=LENGTH_UNIT_TO_KPC,
    velocity_unit_to_kms=VELOCITY_UNIT_TO_KMS,
    mass_unit_to_msun=MASS_UNIT_TO_MSUN,
    time_unit_to_gyr=TIME_UNIT_TO_GYR,
)

cgm_cfg = CGMConfig(
    gas_ptype=0,
    center_mode="fixed",        # recommended for analytic MW CGM at origin
    center_kpc=(0.0, 0.0, 0.0),
    apertures_kpc=(10, 30, 50, 100, 150, 200),
    profile_rmin_kpc=0.5,
    profile_rmax_kpc=250.0,
    make_maps=True,
    make_gif=False,
    map_width_kpc=300.0,
)

# cgm_snaps = find_cgm_snapshots(Path(CGM_SNAPSHOT_DIR))
# cgm_df = analyze_cgm_sequence(cgm_snaps, CGM_OUT, cgm_units, cgm_cfg)
