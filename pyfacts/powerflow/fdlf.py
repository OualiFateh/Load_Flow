"""Fast Decoupled Load Flow (Stott & Alsac), XB and BX variants."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu

from pyfacts.powerflow.idx import BR_B, BR_R, BS, SHIFT, TAP
from pyfacts.powerflow.newton import SolverOutput
from pyfacts.powerflow.ybus import make_ybus


def make_b(case, variant="XB"):
    """Return B' and B'' (sparse) following MATPOWER ``makeB``.

    B' : no shunts, no line charging, unit taps; resistance dropped for XB.
    B'': phase shifters removed; resistance dropped for BX.
    """
    variant = variant.upper()
    if variant not in ("XB", "BX"):
        raise ValueError("variant must be 'XB' or 'BX'")
    bus_p = case.bus.copy()
    bus_p[:, BS] = 0.0
    br_p = case.branch.copy()
    br_p[:, BR_B] = 0.0
    br_p[:, TAP] = 1.0
    if variant == "XB":
        br_p[:, BR_R] = 0.0
    Bp = -make_ybus(case, bus_p, br_p)[0].imag

    br_pp = case.branch.copy()
    br_pp[:, SHIFT] = 0.0
    if variant == "BX":
        br_pp[:, BR_R] = 0.0
    Bpp = -make_ybus(case, case.bus, br_pp)[0].imag
    return Bp.tocsc(), Bpp.tocsc()


def fast_decoupled(Ybus, Sbus, V0, ref, pv, pq, Bp, Bpp, tol=1e-10, max_iter=100):
    """Solve the power flow with the fast decoupled method (constant B', B'')."""
    pv, pq = np.asarray(pv, int), np.asarray(pq, int)
    pvpq = np.r_[pv, pq]
    V = np.asarray(V0, dtype=complex).copy()
    Va, Vm = np.angle(V), np.abs(V)

    lu_p = splu(Bp[pvpq][:, pvpq].tocsc())
    lu_pp = splu(Bpp[pq][:, pq].tocsc()) if len(pq) else None

    def mism(V):
        m = (V * np.conj(Ybus @ V) - Sbus) / np.abs(V)
        return m[pvpq].real, m[pq].imag

    def norm(P, Q):
        return max(np.max(np.abs(P), initial=0.0), np.max(np.abs(Q), initial=0.0))

    P, Q = mism(V)
    history = [norm(P, Q)]
    converged = history[-1] < tol
    it = 0
    while not converged and it < max_iter:
        it += 1
        Va[pvpq] -= lu_p.solve(P)
        V = Vm * np.exp(1j * Va)
        P, Q = mism(V)
        history.append(norm(P, Q))
        if history[-1] < tol:
            converged = True
            break
        if lu_pp is not None:
            Vm[pq] -= lu_pp.solve(Q)
            V = Vm * np.exp(1j * Va)
        P, Q = mism(V)
        history.append(norm(P, Q))
        converged = history[-1] < tol
    return SolverOutput(V, bool(converged), it, history, [])
