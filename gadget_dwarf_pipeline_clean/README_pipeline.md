# Gadget4 dwarf + CGM analysis pipeline — cleaned organization

This folder reorganizes the scripts into a practical workflow for Spyder and Jupyter.

## Recommended structure

Use these as the production files:

1. `orbit_satellite_analysis_v02.py`  
   Main satellite-orbit pipeline. It tracks the dwarf stellar core, follows initial satellite gas/DM IDs, computes orbital quantities, tidal-radius masses, fixed-aperture masses, ram pressure, SFR/young-star diagnostics, pericentre/apocentre tables, maps and GIFs.

2. `plot_functions_gadget.py`  
   Plotting layer. Use it after `analyze_all(cfg)` or after loading saved `satellite_evolution.csv` files. It should not contain heavy analysis logic.

3. `initial_orbit_diagnostics_clean.py`  
   Clean replacement for `init_orbit.py`. It is import-safe and does not execute the analysis automatically when imported. Use it to check initial positions, velocities, angular momenta, orbital energies and predicted turning points for several centre definitions.

4. `dwarf_relaxation_diagnostics.py`  
   Isolated dwarf relaxation diagnostics. Use when the IC has a stellar component. It checks centre drift, mass conservation, sizes, velocity dispersions, approximate virial/energy diagnostics, gas quantities, density profiles, maps and GIFs.

5. `analyze_cgm_relaxation.py`  
   New gas-only CGM relaxation script. Use when the IC is only PartType0 gas representing the Milky-Way CGM. It does not assume stars exist.

6. `workflow_gadget_dwarfs_clean.py`  
   A clean Spyder/Jupyter driver. It keeps all user-specific paths and parameter choices in one place. Run section by section.

## Files not recommended as production modules

- `testing_analysis.py`: useful as a history of exploratory checks, but it has a syntax error and mixes many tests in one file. The useful parts were moved conceptually into `workflow_gadget_dwarfs_clean.py` and `initial_orbit_diagnostics_clean.py`.
- Original `init_orbit.py`: useful scientifically, but not clean as a module because it executes analysis at import time. Use `initial_orbit_diagnostics_clean.py` instead.
- `orbit_satellite_analysis.py`: older version. Prefer `orbit_satellite_analysis_v02.py`, because v02 adds fixed apertures, SFR, young-star diagnostics and orbital phase columns.

## Minimal orbital workflow

```python
from orbit_satellite_analysis_v02 import AnalysisConfig, HostHaloConfig, analyze_all, compare_labels

cfg = AnalysisConfig(
    root="./../SIMULATIONS/ORBIT/HigherRes",
    labels=["E_mid_L_radial", "E_mid_L_mid", "E_mid_L_high"],
    output_dir="orbit_analysis_outputs",
    mass_unit_to_msun=1e10,
    length_unit_to_kpc=1.0,
    velocity_unit_to_kms=1.0,
    time_unit_to_gyr=0.977792221,
    host=HostHaloConfig(m200_msun=1e12, r200_kpc=210.0, concentration=10.0),
    dm_selection_mode="all",
    fixed_aperture_radii_kpc=(1.0, 3.0),
    compute_star_formation=True,
    include_all_stars_as_satellite=True,
    pericentre_reference="first",
    make_maps=True,
    make_gifs=True,
)

results = analyze_all(cfg)
compare_labels(results, cfg.output_dir)
```

## Minimal initial orbit workflow

```python
from initial_orbit_diagnostics_clean import InitialOrbitConfig, analyze_initial_orbits

cfg = InitialOrbitConfig(
    root="./../SIMULATIONS/ORBIT/HigherRes",
    labels=["E_mid_L_radial", "E_mid_L_mid", "E_mid_L_high"],
    output_dir="orbit_initial_diagnostics",
    center_methods="all",
    preferred_center_mode="inner_stars_dm",
    dm_selection_mode="all",
)

all_centers, preferred = analyze_initial_orbits(cfg)
```

## Minimal CGM gas-only relaxation workflow

```python
from pathlib import Path
from analyze_cgm_relaxation import Units, CGMConfig, find_snapshots, analyze_cgm_sequence

snaps = find_snapshots(Path("./../SIMULATIONS/RELAX/MW_CGM/output"))

df = analyze_cgm_sequence(
    snaps,
    outdir=Path("cgm_relaxation_diagnostics/MW_CGM"),
    units=Units(mass_unit_to_msun=1e10),
    cfg=CGMConfig(
        center_mode="fixed",
        center_kpc=(0.0, 0.0, 0.0),
        profile_rmax_kpc=250.0,
        make_maps=True,
    ),
)
```

## Interpretation notes

For dwarf relaxation, the most important sanity checks are: small centre drift compared to the initial stellar half-mass radius, stable masses, stable half-mass radii, no large secular trend in velocity dispersion, and virial diagnostics not drifting catastrophically. For gas-rich systems, the virial-ratio estimate is approximate because internal energy, hydrodynamics, cooling and softening complicate the interpretation.

For CGM gas-only relaxation, the most important checks are: mass conservation, absence of strong net inflow/outflow in the median radial velocity profile, small bulk COM drift, stable radial density profile, and no strong expansion/collapse of the gas half-mass/r90 radii.

For orbit runs, the preferred centre should usually be `inner_stars_dm` or a stellar-core-based definition, because full COM definitions can be biased by stripped material and tidal tails. The initial orbit diagnostics are useful for confirming that the three labels really differ mainly in angular momentum/tangential velocity and not because of an unintended offset in centre or bulk velocity.
