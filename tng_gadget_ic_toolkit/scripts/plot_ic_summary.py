#!/usr/bin/env python3
from __future__ import annotations

import argparse

from tng_gadget_ic.plotting import plot_ic_summary, make_density_map


def main():
    p = argparse.ArgumentParser(description="Make a density-map summary plot with particle counts/masses/spacing diagnostics.")
    p.add_argument("input")
    p.add_argument("output_png")
    p.add_argument("--axis", default="z", choices=["x", "y", "z"])
    p.add_argument("--width", type=float, default=25.0)
    p.add_argument("--npix", type=int, default=384)
    p.add_argument("--single-ptype", type=int, default=None, help="If set, make only one density map instead of the full IC summary.")
    args = p.parse_args()
    if args.single_ptype is None:
        out = plot_ic_summary(args.input, args.output_png, axis=args.axis, width=args.width, npix=args.npix)
    else:
        out = make_density_map(args.input, args.output_png, ptype=args.single_ptype, axis=args.axis, width=args.width, npix=args.npix)
    print(out)


if __name__ == "__main__":
    main()
