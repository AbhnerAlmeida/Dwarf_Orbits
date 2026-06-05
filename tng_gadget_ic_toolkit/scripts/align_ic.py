#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tng_gadget_ic.transform import transform_gadget_file


def main():
    p = argparse.ArgumentParser(description="Recenter a Gadget HDF5 file and align the angular momentum vector with the z-axis.")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--types", nargs="+", type=int, default=[4])
    p.add_argument("--rmax", type=float, default=None)
    p.add_argument("--decimals", type=int, default=10)
    args = p.parse_args()
    meta = transform_gadget_file(args.input, args.output, ref_ptypes=tuple(args.types), rmax=args.rmax, decimals=args.decimals)
    print(json.dumps(meta, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else x))


if __name__ == "__main__":
    main()
