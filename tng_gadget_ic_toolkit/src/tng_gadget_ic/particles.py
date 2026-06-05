from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

PTYPE_NAMES = {0: "gas", 1: "dm", 2: "disk", 3: "bulge", 4: "stars", 5: "bh"}
NAME_TO_PTYPE = {v: k for k, v in PTYPE_NAMES.items()}


@dataclass
class ParticleSet:
    """In-memory representation of one Gadget/TNG particle group."""

    coords: np.ndarray
    vels: np.ndarray
    masses: np.ndarray
    ids: np.ndarray
    extras: Dict[str, np.ndarray] = field(default_factory=dict)
    u: Optional[np.ndarray] = None
    hsml: Optional[np.ndarray] = None
    rho: Optional[np.ndarray] = None
    metal: Optional[np.ndarray] = None

    def copy(self, store_original_ids: bool = True) -> "ParticleSet":
        extras = {k: np.asarray(v).copy() for k, v in self.extras.items()}
        if store_original_ids and "OriginalParticleIDs" not in extras:
            extras["OriginalParticleIDs"] = np.asarray(self.ids).copy()
        return ParticleSet(
            coords=np.asarray(self.coords, dtype=np.float64).copy(),
            vels=np.asarray(self.vels, dtype=np.float64).copy(),
            masses=np.asarray(self.masses, dtype=np.float64).copy(),
            ids=np.asarray(self.ids, dtype=np.uint64).copy(),
            extras=extras,
            u=None if self.u is None else np.asarray(self.u, dtype=np.float64).copy(),
            hsml=None if self.hsml is None else np.asarray(self.hsml, dtype=np.float64).copy(),
            rho=None if self.rho is None else np.asarray(self.rho, dtype=np.float64).copy(),
            metal=None if self.metal is None else np.asarray(self.metal, dtype=np.float64).copy(),
        )

    @property
    def n(self) -> int:
        return int(len(self.coords))

    @property
    def total_mass(self) -> float:
        return float(np.sum(self.masses))
