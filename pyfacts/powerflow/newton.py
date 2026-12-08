"""Full Newton-Raphson power flow in polar coordinates (sparse, vectorised)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from pyfacts.powerflow import devices as dev
from pyfacts.powerflow.jacobian import dSbus_dV, polar_jacobian


@dataclass
class SolverOutput:
    V: np.ndarray
    converged: bool
    iterations: int
    mismatch_history: list = field(default_factory=list)
    device_states: list = field(default_factory=list)


def _total_ybus(Ybus, devices, xs):
    Y = Ybus
    for d, x in zip(devices, xs):
        if hasattr(d, "ybus_delta"):
            Y = Y + d.ybus_delta(x)
    return sp.csr_matrix(Y)


def _spec(Sbus, V, devices, xs):
    S = Sbus.astype(complex).copy()
    for d, x in zip(devices, xs):
        if hasattr(d, "injections"):
            S = S + d.injections(V, x)
    return S


def _mismatch(Ybus, Sbus, V, devices, xs, pvpq, pq):
    Y = _total_ybus(Ybus, devices, xs)
    mis = V * np.conj(Y @ V) - _spec(Sbus, V, devices, xs)
    parts = [mis[pvpq].real, mis[pq].imag]
    for d, x in zip(devices, xs):
        if dev.n_states(d):
            parts.append(np.asarray(d.mismatch_rows(V, x), dtype=float))
    return np.concatenate(parts), Y


class _Frozen:
    """Wraps a stateful device with its state fixed at ``x`` (no extra equations)."""

    def __init__(self, device, x):
        self.d, self.x = device, x
        if hasattr(device, "ybus_delta"):
            self.ybus_delta = lambda _x: device.ybus_delta(self.x)
        if hasattr(device, "injections"):
            self.injections = lambda V, _x: device.injections(V, self.x)
        if hasattr(device, "dinjections_dV"):
            self.dinjections_dV = lambda V, _x: device.dinjections_dV(V, self.x)


def newton_raphson(Ybus, Sbus, V0, ref, pv, pq, tol=1e-10, max_iter=20, devices=(),
                   presolve=True):
    """Solve ``V conj(Ybus V) = Sbus`` with Newton-Raphson in polar form.

    Parameters
    ----------
    Ybus : sparse (nb, nb) admittance matrix in p.u.
    Sbus : complex (nb,) specified net injections in p.u. (generation - load).
    V0 : complex (nb,) initial voltages; |V| of PV/REF buses and angle of REF are kept.
    ref, pv, pq : integer index arrays of the bus types.
    tol : infinity-norm tolerance on the mismatch vector [p.u.].
    devices : iterable of objects following :mod:`pyfacts.powerflow.devices`.
    presolve : when stateful devices are present, first solve with their states
        frozen at ``x0()``. From a flat start the voltages across a controlled
        branch are equal, so its state column in the Jacobian is zero
        (singular matrix); the pre-solve gives a consistent starting point.
    """
    devices = list(devices)
    for d in devices:
        if hasattr(d, "modify_ybus"):
            Ybus = d.modify_ybus(Ybus)
    pv, pq = np.asarray(pv, int), np.asarray(pq, int)
    pvpq = np.r_[pv, pq]
    npvpq, npq = len(pvpq), len(pq)
    nstates = [dev.n_states(d) for d in devices]
    xs = [dev.x0(d) for d in devices]

    V = np.asarray(V0, dtype=complex).copy()
    pre_it, pre_hist = 0, []
    if presolve and sum(nstates):
        frozen = [_Frozen(d, x) if n else d for d, x, n in zip(devices, xs, nstates)]
        frozen = [f for f in frozen if not hasattr(f, "modify_ybus")]  # Ybus already modified
        pre = newton_raphson(Ybus, Sbus, V, ref, pv, pq, tol, max_iter, frozen, False)
        if pre.converged:
            V, pre_it, pre_hist = pre.V, pre.iterations, pre.mismatch_history
    Va, Vm = np.angle(V), np.abs(V)

    F, Y = _mismatch(Ybus, Sbus, V, devices, xs, pvpq, pq)
    history = [np.max(np.abs(F)) if F.size else 0.0]
    converged = history[-1] < tol
    it = 0
    while not converged and it < max_iter:
        it += 1
        dS_dVa, dS_dVm = dSbus_dV(Y, V)
        for d, x in zip(devices, xs):
            if hasattr(d, "dinjections_dV"):
                dI_dVa, dI_dVm = d.dinjections_dV(V, x)
                dS_dVa = dS_dVa - sp.csr_matrix(dI_dVa)
                dS_dVm = dS_dVm - sp.csr_matrix(dI_dVm)
        J = polar_jacobian(dS_dVa, dS_dVm, pvpq, pq)

        if sum(nstates):
            J = _augment(J, devices, xs, V, pvpq, pq, nstates)

        dx = spsolve(J.tocsc(), F)
        Va[pvpq] -= dx[:npvpq]
        Vm[pq] -= dx[npvpq:npvpq + npq]
        k = npvpq + npq
        for i, n in enumerate(nstates):
            if n:
                xs[i] = xs[i] - dx[k:k + n]
                if hasattr(devices[i], "limit_states"):
                    xs[i] = np.asarray(devices[i].limit_states(xs[i]), dtype=float)
                k += n
        V = Vm * np.exp(1j * Va)
        F, Y = _mismatch(Ybus, Sbus, V, devices, xs, pvpq, pq)
        history.append(np.max(np.abs(F)))
        converged = history[-1] < tol

    return SolverOutput(V, bool(converged), pre_it + it, pre_hist + history, xs)


def _augment(J, devices, xs, V, pvpq, pq, nstates):
    """Border the Jacobian with device state columns and constraint rows."""
    ntot = sum(nstates)
    nb = len(V)
    col_blocks, row_va, row_vm, row_x = [], [], [], []
    offset = 0
    for d, x, n in zip(devices, xs, nstates):
        if not n:
            continue
        dSx = np.asarray(d.dS_dx(V, x), dtype=complex).reshape(nb, n)
        col_blocks.append(np.vstack([dSx[pvpq].real, dSx[pq].imag]))
        gVa, gVm, gx = (np.asarray(a, dtype=float) for a in d.constraint_jac(V, x))
        row_va.append(gVa.reshape(n, nb)[:, pvpq])
        row_vm.append(gVm.reshape(n, nb)[:, pq])
        full_gx = np.zeros((n, ntot))
        full_gx[:, offset:offset + n] = np.asarray(gx).reshape(n, n)
        row_x.append(full_gx)
        offset += n
    # columns of other devices' states do not enter this device's S-mismatch
    # through dS_dx, so the column block is the horizontal stack.
    C = np.hstack(col_blocks)
    R = np.hstack([np.vstack(row_va), np.vstack(row_vm)])
    D = np.vstack(row_x)
    return sp.bmat([[J, sp.csr_matrix(C)], [sp.csr_matrix(R), sp.csr_matrix(D)]], format="csr")
