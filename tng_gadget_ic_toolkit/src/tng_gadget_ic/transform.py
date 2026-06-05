from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from .geometry import align_angular_momentum_to_z
from .io import read_gadget, write_gadget


def transform_gadget_file(input_file: str | Path, output_file: str | Path, ref_ptypes: Iterable[int] = (4,), rmax: Optional[float] = None, decimals: Optional[int] = 10) -> dict:
    data, header = read_gadget(input_file, ptypes=(0, 1, 2, 3, 4, 5))
    meta = align_angular_momentum_to_z(data, ref_ptypes=tuple(ref_ptypes), rmax=rmax, decimals=decimals)
    header = dict(header)
    for key, value in meta.items():
        header[key] = value
    header["AlignmentTypes"] = list(ref_ptypes)
    if rmax is not None:
        header["AlignmentRmax"] = float(rmax)
    write_gadget(output_file, data, header_attrs=header, rewrite_ids=False, write_density=True)
    return meta
