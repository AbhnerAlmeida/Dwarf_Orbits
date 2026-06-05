#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tng_gadget_ic.builders import build_from_existing_ic


def parse_args():
    p = argparse.ArgumentParser(description="Build same/lower/higher-resolution Gadget4 ICs from an existing isolated HDF5 IC.")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--center-ptype", type=int, default=4)
    p.add_argument("--no-recenter", action="store_true")
    p.add_argument("--box-size", type=float, default=None)
    p.add_argument("--keep-bh", action="store_true")
    p.add_argument("--drop-density", action="store_true", default=True)
    p.add_argument("--keep-density", dest="drop_density", action="store_false")

    p.add_argument("--split-gas", type=int, default=1)
    p.add_argument("--split-dm", type=int, default=1)
    p.add_argument("--split-stars", type=int, default=1)
    p.add_argument("--downsample-gas", type=int, default=1)
    p.add_argument("--downsample-dm", type=int, default=1)
    p.add_argument("--downsample-stars", type=int, default=1)

    p.add_argument("--target-mass-code", type=float, default=None)
    p.add_argument("--target-mass-msun", type=float, default=None)
    p.add_argument("--mass-unit-msun", type=float, default=1.0e10)
    p.add_argument("--max-split-factor", type=int, default=16)
    p.add_argument("--max-downsample-factor", type=int, default=16)
    p.add_argument("--target-can-downsample", action="store_true")

    p.add_argument("--min-split-radius-kpc", type=float, default=0.002)
    p.add_argument("--collisionless-jitter-frac-spacing", type=float, default=0.03)
    p.add_argument("--gas-jitter-frac-hsml", type=float, default=0.20)
    p.add_argument("--gas-jitter-frac-spacing", type=float, default=0.05)
    p.add_argument("--parent-spacing-k", type=int, default=2)
    p.add_argument("--no-random-rotation", action="store_true")
    p.add_argument("--collisionless-velocity-jitter-frac", type=float, default=0.0)
    p.add_argument("--softening-gas-kpc", type=float, default=None)
    p.add_argument("--softening-dm-kpc", type=float, default=None)
    p.add_argument("--softening-star-kpc", type=float, default=None)
    p.add_argument("--max-split-radius-frac-softening", type=float, default=None)
    p.add_argument("--des-ngb", type=int, default=64)
    p.add_argument("--report-json", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    target_mass_code = args.target_mass_code
    if target_mass_code is None and args.target_mass_msun is not None:
        target_mass_code = args.target_mass_msun / args.mass_unit_msun

    result = build_from_existing_ic(
        args.input,
        args.output,
        split_factors={0: args.split_gas, 1: args.split_dm, 4: args.split_stars},
        downsample_factors={0: args.downsample_gas, 1: args.downsample_dm, 4: args.downsample_stars},
        seed=args.seed,
        center_ptype=args.center_ptype,
        no_recenter=args.no_recenter,
        box_size=args.box_size,
        keep_bh=args.keep_bh,
        drop_density=args.drop_density,
        target_mass_code=target_mass_code,
        max_split_factor=args.max_split_factor,
        max_downsample_factor=args.max_downsample_factor,
        target_can_downsample=args.target_can_downsample,
        min_split_radius_kpc=args.min_split_radius_kpc,
        collisionless_jitter_frac_spacing=args.collisionless_jitter_frac_spacing,
        gas_jitter_frac_hsml=args.gas_jitter_frac_hsml,
        gas_jitter_frac_spacing=args.gas_jitter_frac_spacing,
        parent_spacing_k=args.parent_spacing_k,
        rotate_each_parent=not args.no_random_rotation,
        velocity_jitter_frac=args.collisionless_velocity_jitter_frac,
        softening_kpc=None,
        max_radius_frac_softening=args.max_split_radius_frac_softening,
        des_ngb=args.des_ngb,
    )
    print(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else x))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else x), encoding="utf-8")


if __name__ == "__main__":
    main()
