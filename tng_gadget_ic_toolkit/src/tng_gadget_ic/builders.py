from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .diagnostics import file_report
from .geometry import choose_isolated_box, recenter
from .io import read_gadget, write_gadget
from .particles import ParticleSet
from .splitting import compute_downsample_factor_from_target, compute_split_factor_from_target, refine_data


def build_from_existing_ic(
    input_file: str | Path,
    output_file: str | Path,
    split_factors: Optional[Dict[int, int]] = None,
    downsample_factors: Optional[Dict[int, int]] = None,
    seed: int = 42,
    center_ptype: Optional[int] = 4,
    no_recenter: bool = False,
    box_size: Optional[float] = None,
    keep_bh: bool = False,
    drop_density: bool = True,
    target_mass_code: Optional[float] = None,
    max_split_factor: int = 16,
    max_downsample_factor: int = 16,
    target_can_downsample: bool = False,
    **split_kwargs,
) -> dict:
    ptypes = (0, 1, 4, 5) if keep_bh else (0, 1, 4)
    data, header = read_gadget(input_file, ptypes=ptypes)
    input_report = file_report(data)

    if not no_recenter:
        center_removed, vbulk_removed = recenter(data, center_ptype=center_ptype)
    else:
        center_removed = np.zeros(3)
        vbulk_removed = np.zeros(3)

    split_factors = {int(k): int(v) for k, v in (split_factors or {}).items()}
    downsample_factors = {int(k): int(v) for k, v in (downsample_factors or {}).items()}

    if target_mass_code is not None:
        for ptype, ps in data.items():
            if ptype == 5:
                continue
            med = float(np.median(ps.masses))
            if target_mass_code < med:
                split_factors[ptype] = compute_split_factor_from_target(med, split_factors.get(ptype, 1), target_mass_code, max_split_factor)
            elif target_can_downsample and target_mass_code > med:
                downsample_factors[ptype] = compute_downsample_factor_from_target(med, target_mass_code, max_downsample_factor)

    out = refine_data(data, split_factors=split_factors, downsample_factors=downsample_factors, seed=seed, **split_kwargs)
    if drop_density and 0 in out:
        out[0].rho = None

    if box_size is None:
        box_size, _ = choose_isolated_box(out)

    output_report = file_report(out)
    for comp, rep in output_report.items():
        if isinstance(rep, dict) and rep.get("deg_n_4th_lt_1e-12", 0) > 0:
            raise RuntimeError(f"{comp} still has nearly identical coordinates. Increase min split radius.")

    metadata = {
        "Generator": "tng_gadget_ic.build_from_existing_ic",
        "Seed": int(seed),
        "CenterPType": -1 if center_ptype is None else int(center_ptype),
        "NoRecenter": int(no_recenter),
        "CenterRemoved": center_removed,
        "BulkVelocityRemoved": vbulk_removed,
        "SplitFactorsJSON": json.dumps(split_factors),
        "DownsampleFactorsJSON": json.dumps(downsample_factors),
        "InputReportJSON": json.dumps(input_report),
        "OutputReportJSON": json.dumps(output_report),
    }
    write_gadget(output_file, out, header_attrs=header, box_size=box_size, metadata_group="IC_BuildInfo", metadata=metadata, rewrite_ids=True, write_density=not drop_density)
    return {"input_report": input_report, "output_report": output_report, "box_size": box_size, "split_factors": split_factors, "downsample_factors": downsample_factors}
