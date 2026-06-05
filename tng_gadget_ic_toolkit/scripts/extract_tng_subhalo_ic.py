#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tng_gadget_ic.extract_tng import extract_tng_subhalo_ic


def main():
    p = argparse.ArgumentParser(description="Extract a TNG subhalo to an isolated Gadget4 HDF5 IC using your local TNGFunctions module.")
    p.add_argument("--subhalo-id", type=int, required=True)
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tng-module-dir", default=None)
    p.add_argument("--snaps-time-csv", default=None)
    p.add_argument("--sim", default="TNG50")
    p.add_argument("--h", type=float, default=0.6774)
    p.add_argument("--box-ckpc-h", type=float, default=35000.0)
    p.add_argument("--mass-unit-msun", type=float, default=1.0e10)
    p.add_argument("--no-center-to-com", dest="center_to_com", action="store_false")
    p.add_argument("--apply-subhalo-slices", action="store_true")
    p.add_argument("--box-pad-frac", type=float, default=0.10)
    p.add_argument("--box-pad-min-kpc", type=float, default=2.0)
    p.add_argument("--float32", dest="output_float_dtype", action="store_const", const="float32", default="float64")
    args = p.parse_args()
    result = extract_tng_subhalo_ic(
        subhalo_id=args.subhalo_id,
        snap=args.snap,
        output_file=args.output,
        tng_module_dir=args.tng_module_dir,
        snaps_time_csv=args.snaps_time_csv,
        sim=args.sim,
        h=args.h,
        box_ckpc_h=args.box_ckpc_h,
        mass_unit_msun=args.mass_unit_msun,
        center_to_com=args.center_to_com,
        apply_subhalo_slices=args.apply_subhalo_slices,
        box_pad_frac=args.box_pad_frac,
        box_pad_min_kpc=args.box_pad_min_kpc,
        output_float_dtype=args.output_float_dtype,
    )
    print(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else x))


if __name__ == "__main__":
    main()
