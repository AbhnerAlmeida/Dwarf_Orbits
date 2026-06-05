#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep  1 11:37:18 2025

@author: abhner
"""

import pandas as pd
import numpy as np
import h5py as h5
import os

import sys
sys.path.append(os.getenv("HOME")+"/PROJECTS/2026/DwarfGalaxies_TNG50_FAPESP/analyzes")

import TNGFunctions as TNG

dfTime = pd.read_csv(os.getenv("HOME")+'/TNG_Analyzes/SubhaloHistory/SNAPS_TIME.csv')

#%%

IDs = [422770]
snaps =  [51]

#%%
dfs = {}
for i, (id_val, snap_val) in enumerate(zip(IDs, snaps), start=1):
    name = f"DG00{i}"
    data = TNG.extractParticles(id_val, [snap_val])[0]
    dfs[name] = data
    
#%%
# ---------- RECOMMEND SOFTENINGS FROM PARTICLE SPACING ----------
def _nearest_neighbor_stats(P, maxn=50000, seed=123):
    """Return robust NN-distance stats (kpc) for a point set."""
    if P is None or len(P) < 2:
        return None
    # subsample for speed
    rng = np.random.default_rng(seed)
    idx = np.arange(len(P)) if len(P) <= maxn else np.sort(rng.choice(len(P), size=maxn, replace=False))
    Q = P[idx]

    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(Q).query(Q, k=2)  # self + nearest
        nn = d[:, 1]
    except Exception:
        # brute-force fallback (slow if large)
        diff = Q[:, None, :] - Q[None, :, :]
        d2 = np.einsum('ijk,ijk->ij', diff, diff)
        np.fill_diagonal(d2, np.inf)
        nn = np.sqrt(np.min(d2, axis=1))

    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return None

    return {
        "min": float(np.min(nn)),
        "p1":  float(np.percentile(nn, 1)),
        "p25": float(np.percentile(nn, 25)),
        "p50": float(np.median(nn)),
        "p75": float(np.percentile(nn, 75)),
        "p95": float(np.percentile(nn, 95)),
        "max": float(np.max(nn)),
        "N":   int(len(nn)),
    }

def _cap(x, lo=None, hi=None):
    if lo is not None: x = max(x, lo)
    if hi is not None: x = min(x, hi)
    return x

def recommend_softenings(P0=None, P1=None, P4=None,
                         floor_gas=0.01, floor_dm=0.02, floor_star=0.01,
                         ceil_frac_of_p95=0.6,
                         coeff_gas=0.20, coeff_dm=0.50, coeff_star=0.30):
    """
    Recommend gravitational softenings (kpc) using NN-spacing:
      eps ≈ coeff * median(NN), with sensible floors/ceils.
    Defaults are conservative: DM > stars > gas.
    If you use adaptive softening for gas, treat eps_gas as a MINIMUM.
    """
    stats0 = _nearest_neighbor_stats(P0)
    stats1 = _nearest_neighbor_stats(P1)
    stats4 = _nearest_neighbor_stats(P4)

    rec = {}

    if stats1:  # DM
        base = coeff_dm * stats1["p50"]
        hi   = ceil_frac_of_p95 * stats1["p95"]
        rec["eps_dm"] = _cap(base, lo=floor_dm, hi=hi)
    if stats4:  # stars
        base = coeff_star * stats4["p50"]
        hi   = ceil_frac_of_p95 * stats4["p95"]
        rec["eps_star"] = _cap(base, lo=floor_star, hi=hi)
    if stats0:  # gas
        base = coeff_gas * stats0["p50"]
        hi   = ceil_frac_of_p95 * stats0["p95"]
        rec["eps_gas_min"] = _cap(base, lo=floor_gas, hi=hi)

    return rec, {"gas": stats0, "dm": stats1, "star": stats4}


#%%
for i, (sub_id, snap_val) in enumerate(zip(IDs, snaps), start=1):
    # ---------- CONFIG ----------
    h = 0.6774                   # TNG50 cosmology (put the correct value for your run)
    z = dfTime.loc[dfTime.Snap == snap_val, 'z'].values[0]
    a = 1.0/(1.0+z)              # scale factor at this snapshot (fill z)
    box_kpc_h = 35000.0          # TNG50-1 box ~ 51.7 Mpc/h => 51700 kpc/h; adjust to your box
        
    df_Subhalo = TNG.DownloadSubhalo(sub_id, SIM = 'TNG50', snapnum = 99)
    
    DFname = f"DG00{i}"
    out_ic = "./IC_"+DFname+".hdf5"
    print('ID: ', sub_id)
    print('snap: ', snap_val)

    # Choose your isolated box (physical kpc) and code units
    iso_box_kpc = 300.0         # 300 kpc cube
    UnitLength_in_kpc = 1.0     # if you set code units to kpc, masses to Msun, velocities to km/s
    UnitMass_in_Msun = 1.0
    UnitVel_in_kms = 1.0
    
    # ---------- LOAD SUBHALO PROPS ----------
    subpos = df_Subhalo['SubhaloPos'][int(99 - snap_val)]      # kpc
    subvel = df_Subhalo['SubhaloVel'][int(99 - snap_val)]     # km/s (peculiar)
    sublen = df_Subhalo['SubhaloLenType'][int(99 - snap_val)]  # counts per type
    suboff = np.zeros_like(sublen)                       # start indices per type
    suboff[1:] = np.cumsum(sublen[:-1])  
    
    # Helper to convert comoving kpc/h -> physical kpc
    def to_phys_kpc(x_com_kpc_h):
        return (a * x_com_kpc_h) / h
    
    
    # ---------- GATHER PARTICLES FROM SNAPSHOT FILES ----------
    def read_block(ptype, name, default=None, alt_names=None):
        """
        Lê um campo de PartType{ptype}.
        - Se não existir, tenta nomes alternativos.
        - Se ainda não existir, retorna `default`.
        - Para Masses, tenta usar Header/MassTable.
        """
        print('PartType: ', ptype, ' field:', name)
    
        group_name = f"PartType{ptype}"
    
        if group_name not in dfs[DFname]:
            return default
    
        group = dfs[DFname][group_name]
    
        # lista de nomes a tentar
        candidate_names = [name]
        if alt_names is not None:
            candidate_names.extend(alt_names)
    
        for nm in candidate_names:
            if nm in group:
                return group[nm][:]
    
        # caso especial: massas no Header
        if name == 'Masses':
            mt = dfs[DFname]['Header'].attrs.get('MassTable', None)
            if mt is not None:
                mconst = mt[ptype]
                if mconst > 0:
                    n = len(group['Coordinates'])
                    return np.full(n, mconst, dtype=np.float64)

        return default
    
    # Get all positions/velocities/masses (global)
    P0 = read_block(0, 'Coordinates')  # gas
    V0 = read_block(0, 'Velocities') * np.sqrt(a) #km/s
    M0   = read_block(0, 'Masses')
    U0   = read_block(0, 'InternalEnergy')  # specific energy (km/s)^2
    
    Rho0 = read_block(0, 'Density')
    Xe0  = read_block(0, 'ElectronAbundance')
    SFR0 = read_block(0, 'StarFormationRate', default=None)
    Z0   = read_block(0, 'GFM_Metallicity', default=None, alt_names=['Metallicity'])
    HI0  = read_block(0, 'NeutralHydrogenAbundance', default=None)
    B0   = read_block(0, 'MagneticField', default=None)
    
    P1 = read_block(1, 'Coordinates')  # DM
    V1 = read_block(1, 'Velocities') * np.sqrt(a) #km/s
    M1   = read_block(1, 'Masses')       # may be empty if MassTable used
    
    P4 = read_block(4, 'Coordinates')  # stars
    V4 = read_block(4, 'Velocities') * np.sqrt(a) #km/s
    M4   = read_block(4, 'Masses')
    
    
    # Slices for our subhalo
    off, ln = suboff, sublen
    sl0 = slice(off[0], off[0]+ln[0])  # gas
    sl1 = slice(off[1], off[1]+ln[1])  # DM
    sl4 = slice(off[4], off[4]+ln[4])  # stars
    
    # ---------- TO PHYSICAL, REMOVE BULK VELOCITY ----------
    P0 = to_phys_kpc(P0); P1 = to_phys_kpc(P1); P4 = to_phys_kpc(P4)
    V0 = V0 - subvel; V1 = V1 - subvel; V4 = V4 - subvel  # km/s, now galaxy ~ at rest
    
    
    
    # ---------- PERIODIC UNWRAP AROUND SUBHALO ----------
    box = box_kpc_h
    def nearest_image_shift(d):
        # shift into [-box/2, +box/2]
        d = d - np.round(d / box) * box
        return d
    
    for P in (P0, P1, P4):
        P[:] = nearest_image_shift(P - subpos)   # centre on subhalo pos (kpc/h, comoving)
        
    # ---------- CENTER OF MASS ROUTINE ----------
    def shift_to_com(Ps, Ms):
        """
        Shift particle coordinates so that the mass-weighted center of mass is at (0,0,0).
        Ps: list of arrays of positions [P0, P1, P4] (kpc)
        Ms: list of arrays of masses   [M0, M1, M4] (Msun)
        Returns shifted coordinates.
        """
        # Concatenate all particles
        P_all = np.vstack([p for p in Ps if p is not None and len(p) > 0])
        M_all = np.concatenate([m for m in Ms if m is not None and len(m) > 0])
        
        # Compute center of mass
        Mtot = np.sum(M_all)
        com = np.sum(P_all * M_all[:, None], axis=0) / Mtot
        
        # Shift each particle type
        shifted_Ps = []
        for p in Ps:
            if p is not None and len(p) > 0:
                shifted_Ps.append(p - com)
            else:
                shifted_Ps.append(p)
        
        return shifted_Ps, com
    
    # Apply the CoM shift
    (P0, P1, P4), com = shift_to_com([P0, P1, P4], [M0, M1, M4])
    
    # ---------- PICK AN ISOLATED BOX THAT FITS EVERYTHING ----------
    def choose_iso_box_kpc(Ps, pad_frac=0.10, pad_min_kpc=2.0):
        """
        Returns a box length (kpc) that encloses all particles with margin.
        Ps: list of position arrays (some can be None)
        pad_frac: fractional padding on the half-size (e.g. 0.10 = 10%)
        pad_min_kpc: minimum absolute padding in kpc added to half-size
        """
        # Stack all positions that exist
        valid = [p for p in Ps if p is not None and len(p) > 0]
        if not valid:
            raise ValueError("No particle arrays provided to choose_iso_box_kpc().")
        P_all = np.vstack(valid)  # shape (N, 3)
    
        # Distances from origin (after CoM shift)
        r = np.sqrt(np.sum(P_all**2, axis=1))
        rmax = float(r.max())
    
        # Half-size with padding
        half = rmax * (1.0 + pad_frac) + pad_min_kpc
    
        # Return full box length (cube)
        L = 2.0 * half
        return L, rmax
    
    iso_box_kpc, rmax = choose_iso_box_kpc([P0, P1, P4], pad_frac=0.1, pad_min_kpc=2.0)
    
    soft, nn_stats = recommend_softenings(P0=P0, P1=P1, P4=P4)
    print("\nRecommended softenings (kpc):")
    for k, v in soft.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nNearest-neighbor stats (kpc):")
    for comp, st in nn_stats.items():
        if st:
            print(f"  {comp:>4s}: N={st['N']}, p50={st['p50']:.4f}, p95={st['p95']:.4f}, min={st['min']:.4f}")
    
    
        
    # ---------- CONVERT MASSES FROM 1e10 Msun/h TO Msun ----------
    M0 = M0 / h
    M1 = M1 / h
    M4 = M4 / h
        
    # ---------- PACK & WRITE HDF5 IC ----------
    N0, N1, N4 = len(P0), len(P1), len(P4)
    print('Writing...')

    with h5.File(out_ic, 'w') as f:
        head = f.create_group('Header')
        NumPart = np.array([N0, N1, 0, 0, N4, 0], dtype=np.uint32)
        for k,v in [
            ('NumPart_ThisFile', NumPart),
            ('NumPart_Total', NumPart.astype(np.uint32)),
            ('NumPart_Total_HighWord', np.zeros(6, dtype=np.uint32)),
            ('MassTable', np.zeros(6)),      # variable masses
            ('Time', np.array([0.0])),       # your convention (0 or 1 ok for isolated)
            ('Redshift', np.array([0.0])),
            ('BoxSize', np.array([iso_box_kpc])),
            ('Flag_Entropy_ICs', np.array([0])),
            ('NumFilesPerSnapshot', np.array([1], dtype=np.uint32)),
            ('Omega0', np.array([0.0])), ('OmegaLambda', np.array([0.0])), ('HubbleParam', np.array([0.0])),
        ]:
            head.attrs[k] = v
    
        def w(group, name, arr):
            group.create_dataset(name, data=arr, dtype=arr.dtype)
    
        if N0 > 0:
            g0 = f.create_group('PartType0')
            w(g0, 'Coordinates', P0.astype(np.float32))
            w(g0, 'Velocities', V0.astype(np.float32))
            w(g0, 'Masses', M0.astype(np.float32))
            w(g0, 'InternalEnergy', U0.astype(np.float32))
            w(g0, 'ParticleIDs', np.arange(0, N0, dtype=np.uint64))
        
            if Rho0 is not None:
                w(g0, 'Density', Rho0.astype(np.float32))
            if Xe0 is not None:
                w(g0, 'ElectronAbundance', Xe0.astype(np.float32))
            if SFR0 is not None:
                w(g0, 'StarFormationRate', SFR0.astype(np.float32))
            if Z0 is not None:
                w(g0, 'Metallicity', Z0.astype(np.float32))
    
        if N1>0:
            g1 = f.create_group('PartType1')
            w(g1,'Coordinates', P1.astype(np.float32))
            w(g1,'Velocities',  V1.astype(np.float32))
            w(g1,'Masses',      M1.astype(np.float32))
            w(g1,'ParticleIDs', np.arange(N0, N1+N0, dtype=np.uint64))
    
        if N4>0:
            g4 = f.create_group('PartType4')
            w(g4,'Coordinates', P4.astype(np.float32))
            w(g4,'Velocities',  V4.astype(np.float32))
            w(g4,'Masses',      M4.astype(np.float32))
            w(g4,'ParticleIDs', np.arange(N1+N0, N1+N0+N4, dtype=np.uint64))
            
