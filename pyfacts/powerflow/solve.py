"""High-level power-flow driver: case in, results out."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyfacts.powerflow.fdlf import fast_decoupled, make_b
from pyfacts.powerflow.idx import (BUS_TYPE, F_BUS, GEN_BUS, GEN_STATUS, PD, PG, PQ, PV, QD,
                                   QG, REF, T_BUS, VA, VG, VM)
from pyfacts.powerflow.newton import newton_raphson
from pyfacts.powerflow.ybus import make_ybus


@dataclass
class PFResult:
    """Power-flow solution. Powers in MW/Mvar, angles in degrees, internal bus order."""

    case: object
    method: str
    converged: bool
    iterations: int
    V: np.ndarray
    vm: np.ndarray
    va_deg: np.ndarray
    p_gen: np.ndarray          # per generator (case.gen order)
    q_gen: np.ndarray
    s_from: np.ndarray         # complex MVA at branch from-ends
    s_to: np.ndarray           # complex MVA at branch to-ends
    mismatch_history: list
    device_states: list

    @property
    def losses(self) -> np.ndarray:
        """Complex series + shunt losses per branch [MVA]."""
        return self.s_from + self.s_to

    @property
    def p_loss_total(self) -> float:
        return float(self.losses.real.sum())


def bus_types(case):
    """Return ``ref, pv, pq`` index arrays.

    A PV/REF bus without an in-service generator is treated as PQ (as in MATPOWER).
    """
    btype = case.bus[:, BUS_TYPE].astype(int).copy()
    on = case.gen[:, GEN_STATUS] > 0
    has_gen = np.zeros(case.n_bus, bool)
    has_gen[case.gen[on, GEN_BUS].astype(int)] = True
    btype[(btype == PV) & ~has_gen] = PQ
    ref = np.flatnonzero(btype == REF)
    if len(ref) == 0:
        raise ValueError("case has no reference bus")
    return ref, np.flatnonzero(btype == PV), np.flatnonzero(btype == PQ)


def make_sbus(case):
    """Specified complex injections (generation - load) in p.u."""
    on = case.gen[:, GEN_STATUS] > 0
    sg = np.zeros(case.n_bus, complex)
    np.add.at(sg, case.gen[on, GEN_BUS].astype(int), case.gen[on, PG] + 1j * case.gen[on, QG])
    sd = case.bus[:, PD] + 1j * case.bus[:, QD]
    return (sg - sd) / case.base_mva


def initial_voltage(case, flat_start=True):
    if flat_start:
        V0 = np.ones(case.n_bus, complex)
    else:
        V0 = case.bus[:, VM] * np.exp(1j * np.deg2rad(case.bus[:, VA]))
    on = case.gen[:, GEN_STATUS] > 0
    gbus = case.gen[on, GEN_BUS].astype(int)
    V0[gbus] = case.gen[on, VG] * V0[gbus] / np.abs(V0[gbus])
    return V0


def runpf(case, method="nr", tol=1e-10, max_iter=None, flat_start=True, devices=()):
    """Run a power flow.

    method : ``"nr"`` (Newton-Raphson polar), ``"fdxb"`` or ``"fdbx"`` (fast decoupled).
    tol : infinity norm of the mismatch, p.u.
    devices : FACTS device hooks (NR only, see :mod:`pyfacts.powerflow.devices`).

    Assumption: generator reactive limits are *not* enforced (no PV->PQ switching).
    """
    method = method.lower()
    ref, pv, pq = bus_types(case)
    Ybus, Yf, Yt = make_ybus(case)
    Sbus = make_sbus(case)
    V0 = initial_voltage(case, flat_start)

    if method == "nr":
        out = newton_raphson(Ybus, Sbus, V0, ref, pv, pq, tol, max_iter or 20, devices)
        Ybus_eff = Ybus
        for d in devices:
            if hasattr(d, "modify_ybus"):
                Ybus_eff = d.modify_ybus(Ybus_eff)
        for d, x in zip(devices, out.device_states):
            if hasattr(d, "ybus_delta"):
                Ybus_eff = Ybus_eff + d.ybus_delta(x)
    elif method in ("fdxb", "fdbx"):
        if devices:
            raise NotImplementedError("FACTS devices are only supported by the NR solver")
        Bp, Bpp = make_b(case, method[2:])
        out = fast_decoupled(Ybus, Sbus, V0, ref, pv, pq, Bp, Bpp, tol, max_iter or 100)
        Ybus_eff = Ybus
    else:
        raise ValueError(f"unknown method {method!r}")

    V = out.V
    base = case.base_mva
    s_calc = V * np.conj(Ybus_eff @ V) * base
    # device injections (PIM) are part of the network side, not of the generators
    for d, x in zip(devices, out.device_states or [None] * len(devices)):
        if hasattr(d, "injections"):
            s_calc = s_calc - d.injections(V, x) * base
    s_gen_bus = s_calc + case.bus[:, PD] + 1j * case.bus[:, QD]

    p_gen = case.gen[:, PG].astype(float).copy()
    q_gen = case.gen[:, QG].astype(float).copy()
    on = case.gen[:, GEN_STATUS] > 0
    p_gen[~on] = 0.0
    q_gen[~on] = 0.0
    gbus = case.gen[:, GEN_BUS].astype(int)
    # Assumption: Q of a bus is shared equally among its in-service generators;
    # the slack P mismatch goes to the first in-service generator at the ref bus.
    for b in np.unique(gbus[on]):
        idx = np.flatnonzero(on & (gbus == b))
        q_gen[idx] = s_gen_bus[b].imag / len(idx)
        if b in ref:
            p_gen[idx] = 0.0
            p_gen[idx[0]] = s_gen_bus[b].real - case.gen[idx[1:], PG].sum()
            p_gen[idx[1:]] = case.gen[idx[1:], PG]

    f = case.branch[:, F_BUS].astype(int)
    t = case.branch[:, T_BUS].astype(int)
    s_from = V[f] * np.conj(Yf @ V) * base
    s_to = V[t] * np.conj(Yt @ V) * base

    return PFResult(case, method, out.converged, out.iterations, V, np.abs(V),
                    np.rad2deg(np.angle(V)), p_gen, q_gen, s_from, s_to,
                    out.mismatch_history, out.device_states)
