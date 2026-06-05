#!/usr/bin/env bash
set -euo pipefail

# 1) Extrair um subhalo da TNG50 para um IC isolado Gadget/HDF5.
python scripts/extract_tng_subhalo_ic.py \
  --subhalo-id 422770 \
  --snap 51 \
  --output outputs/IC_DG001.hdf5 \
  --tng-module-dir "$HOME/PROJECTS/2026/DwarfGalaxies_TNG50_FAPESP/analyzes" \
  --snaps-time-csv "$HOME/TNG_Analyzes/SubhaloHistory/SNAPS_TIME.csv" \
  --sim TNG50 \
  --h 0.6774 \
  --box-ckpc-h 35000.0 \
  --mass-unit-msun 1.0e10

# 2a) Mesmo número de partículas, apenas recenter/limpar header.
python scripts/build_ic.py outputs/IC_DG001.hdf5 outputs/IC_DG001_clean.hdf5 \
  --center-ptype 4

# 2b) Mais partículas: divisão conservadora tipo zoom operacional.
python scripts/build_ic.py outputs/IC_DG001.hdf5 outputs/IC_DG001_zoom.hdf5 \
  --split-gas 2 \
  --split-dm 8 \
  --split-stars 2 \
  --min-split-radius-kpc 0.002 \
  --collisionless-jitter-frac-spacing 0.03 \
  --gas-jitter-frac-hsml 0.20 \
  --center-ptype 4

# 2c) Menos partículas: teste de baixa resolução, preservando massa total estatisticamente.
python scripts/build_ic.py outputs/IC_DG001.hdf5 outputs/IC_DG001_lowres.hdf5 \
  --downsample-gas 2 \
  --downsample-dm 2 \
  --downsample-stars 2 \
  --center-ptype 4

# 3) Diagnósticos e mapa de densidade com informações de N, massas, rhalf, NN etc.
python scripts/diagnose_ic.py outputs/IC_DG001_zoom.hdf5 outputs/IC_DG001_zoom_report.json
python scripts/plot_ic_summary.py outputs/IC_DG001_zoom.hdf5 outputs/IC_DG001_zoom_summary.png --width 30 --axis z

# 4) Opcional: alinhar momento angular estelar com z.
python scripts/align_ic.py outputs/IC_DG001_zoom.hdf5 outputs/IC_DG001_zoom_aligned.hdf5 --types 4 --rmax 10
