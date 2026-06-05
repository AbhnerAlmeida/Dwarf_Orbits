#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tng_gadget_ic.diagnostics import write_report


def main():
    p = argparse.ArgumentParser(description="Write a JSON diagnostics report for a Gadget HDF5 IC/snapshot.")
    p.add_argument("input")
    p.add_argument("output_json")
    args = p.parse_args()
    report = write_report(args.input, args.output_json)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
