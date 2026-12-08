"""Reader for MATPOWER ``.m`` case files and the internal :class:`Case` object."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pyfacts.powerflow.idx import BUS_I, F_BUS, GEN_BUS, T_BUS

_MATRIX_RE = re.compile(r"mpc\.(\w+)\s*=\s*\[(.*?)\];", re.S)
_SCALAR_RE = re.compile(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;")


@dataclass
class Case:
    """A power-flow case in MATPOWER layout with *internal* 0-based bus indexing.

    ``bus_ids`` keeps the original (external) bus numbers so results can be
    reported with the numbering of the source file.
    """

    name: str
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    bus_ids: np.ndarray = field(default=None)

    @property
    def n_bus(self) -> int:
        return self.bus.shape[0]

    @property
    def n_branch(self) -> int:
        return self.branch.shape[0]

    def copy(self) -> "Case":
        return Case(self.name, self.base_mva, self.bus.copy(), self.gen.copy(),
                    self.branch.copy(), self.bus_ids.copy())

    def to_ppc(self) -> dict:
        """Return a PYPOWER/pandapower ``ppc`` dict with external bus numbers."""
        bus, gen, branch = self.bus.copy(), self.gen.copy(), self.branch.copy()
        bus[:, BUS_I] = self.bus_ids
        gen[:, GEN_BUS] = self.bus_ids[gen[:, GEN_BUS].astype(int)]
        branch[:, F_BUS] = self.bus_ids[branch[:, F_BUS].astype(int)]
        branch[:, T_BUS] = self.bus_ids[branch[:, T_BUS].astype(int)]
        return {"version": "2", "baseMVA": self.base_mva, "bus": bus, "gen": gen, "branch": branch}


def _parse_matrix(body: str) -> np.ndarray:
    rows = []
    for line in body.splitlines():
        line = line.split("%", 1)[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.replace(",", " ").split()])
    return np.array(rows, dtype=float)


def from_ppc(ppc: dict, name: str = "case") -> Case:
    """Build a :class:`Case` from a MATPOWER/PYPOWER dict (external numbering)."""
    bus = np.array(ppc["bus"], dtype=float).copy()
    gen = np.array(ppc["gen"], dtype=float).copy()
    branch = np.array(ppc["branch"], dtype=float).copy()
    bus_ids = bus[:, BUS_I].astype(int)
    ext2int = {b: i for i, b in enumerate(bus_ids)}
    bus[:, BUS_I] = np.arange(len(bus_ids))
    gen[:, GEN_BUS] = [ext2int[int(b)] for b in gen[:, GEN_BUS]]
    branch[:, F_BUS] = [ext2int[int(b)] for b in branch[:, F_BUS]]
    branch[:, T_BUS] = [ext2int[int(b)] for b in branch[:, T_BUS]]
    return Case(name, float(ppc["baseMVA"]), bus, gen, branch, bus_ids)


def load_matpower(path: str | Path) -> Case:
    """Load a MATPOWER version-2 ``.m`` case file (bus, gen and branch tables)."""
    path = Path(path)
    text = path.read_text()
    mats = {name: _parse_matrix(body) for name, body in _MATRIX_RE.findall(text)}
    base = _SCALAR_RE.search(text)
    ppc = {"baseMVA": float(base.group(1)) if base else 100.0,
           "bus": mats["bus"], "gen": mats["gen"], "branch": mats["branch"]}
    return from_ppc(ppc, name=path.stem)
