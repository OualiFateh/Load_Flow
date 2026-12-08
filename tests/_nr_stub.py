"""TEMPORARY test harness: minimal polar NR implementing the agreed device
protocol (modify_ybus / ybus_delta / injections / dS_dx / mismatch_rows /
constraint_jac). To be replaced by ``pyfacts.powerflow.runpf`` once the
engine branch is merged; it only exists so the TCSC models can be tested now.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def make_ybus(ppc):
    base = ppc["baseMVA"]
    bus, br = np.asarray(ppc["bus"]).real, np.asarray(ppc["branch"]).real
    nb = bus.shape[0]
    br = br[br[:, 10] > 0]
    f, t = br[:, 0].astype(int), br[:, 1].astype(int)
    ys = 1.0 / (br[:, 2] + 1j * br[:, 3])
    bc = br[:, 4]
    tap = np.where(br[:, 8] == 0, 1.0, br[:, 8]) * np.exp(1j * np.radians(br[:, 9]))
    Ytt = ys + 1j * bc / 2
    Yff = Ytt / (tap * np.conj(tap))
    Yft = -ys / np.conj(tap)
    Ytf = -ys / tap
    Ysh = (bus[:, 4] + 1j * bus[:, 5]) / base
    rows = np.r_[f, f, t, t, np.arange(nb)]
    cols = np.r_[f, t, f, t, np.arange(nb)]
    vals = np.r_[Yff, Yft, Ytf, Ytt, Ysh]
    return sp.csr_matrix((vals, (rows, cols)), shape=(nb, nb))


def dSbus_dV(Y, V):
    Ibus = Y @ V
    dV, dI, dVn = sp.diags(V), sp.diags(Ibus), sp.diags(V / abs(V))
    dVa = 1j * dV @ np.conj(dI - Y @ dV)
    dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
    return dVa, dVm


def runpf(ppc, devices=(), tol=1e-10, max_it=30, presolve=True):
    """presolve: first converge with device states frozen at x0() (as the real engine)."""
    base = ppc["baseMVA"]
    bus, gen = np.asarray(ppc["bus"]).real, np.asarray(ppc["gen"]).real
    nb = bus.shape[0]
    btype = bus[:, 1].astype(int)
    ref, pv, pq = (np.where(btype == c)[0] for c in (3, 2, 1))
    pvpq = np.r_[pv, pq]
    gen = gen[gen[:, 7] > 0]
    gb = gen[:, 0].astype(int)
    Sbus = -(bus[:, 2] + 1j * bus[:, 3]) / base
    np.add.at(Sbus, gb, (gen[:, 1] + 1j * gen[:, 2]) / base)
    Vm = np.ones(nb)
    Vm[gb] = gen[:, 5]
    V = Vm.astype(complex)
    Y0 = make_ybus(ppc)
    for d in devices:
        Y0 = d.modify_ybus(Y0)
    xs = [d.x0() for d in devices]
    ns = [d.n_states for d in devices]
    nst = sum(ns)
    npvpq, npq = len(pvpq), len(pq)

    def F_of(V, xs):
        Y = Y0.copy()
        for d, x in zip(devices, xs):
            dY = d.ybus_delta(x, nb)
            if dY is not None:
                Y = Y + dY
        Ssp = Sbus.copy()
        for d, x in zip(devices, xs):
            Ssp = Ssp + d.injections(V, x)
        mis = V * np.conj(Y @ V) - Ssp
        G = np.concatenate([d.mismatch_rows(V, x) for d, x in zip(devices, xs)] + [np.zeros(0)])
        return Y, np.r_[mis[pvpq].real, mis[pq].imag, G]

    if presolve and nst:
        V = runpf(ppc, [_Frozen(d) for d in devices], tol=1e-6, max_it=max_it, presolve=False)["V"]
    for it in range(max_it + 1):
        Y, F = F_of(V, xs)
        if np.max(np.abs(F)) < tol:
            return dict(V=V, xs=xs, iterations=it, success=True, Ybus=Y)
        dVa, dVm = dSbus_dV(Y, V)
        dVa, dVm = dVa.tocsr(), dVm.tocsr()
        J11 = dVa[pvpq][:, pvpq].real; J12 = dVm[pvpq][:, pq].real
        J21 = dVa[pq][:, pvpq].imag; J22 = dVm[pq][:, pq].imag
        J = sp.bmat([[J11, J12], [J21, J22]]).toarray()
        if nst:
            Jx = np.zeros((npvpq + npq, nst))
            Jg = np.zeros((nst, npvpq + npq + nst))
            c = 0
            for d, x, n in zip(devices, xs, ns):
                if not n:
                    continue
                dS = d.dS_dx(V, x)
                Jx[:npvpq, c:c + n] = dS[pvpq].real
                Jx[npvpq:, c:c + n] = dS[pq].imag
                gVa, gVm, gx = d.constraint_jac(V, x)
                Jg[c:c + n, :npvpq] = gVa[:, pvpq]
                Jg[c:c + n, npvpq:npvpq + npq] = gVm[:, pq]
                Jg[c:c + n, npvpq + npq + c:npvpq + npq + c + n] = gx
                c += n
            J = np.block([[J, Jx], [Jg]])
        dx = -np.linalg.solve(J, F)
        Va, Vm = np.angle(V), abs(V)
        Va[pvpq] += dx[:npvpq]
        Vm[pq] += dx[npvpq:npvpq + npq]
        V = Vm * np.exp(1j * Va)
        c = npvpq + npq
        xs = [x + dx[c + sum(ns[:i]): c + sum(ns[:i]) + n] for i, (x, n) in enumerate(zip(xs, ns))]
        xs = [d.limit_states(x) if hasattr(d, "limit_states") else x for d, x in zip(devices, xs)]
    return dict(V=V, xs=xs, iterations=max_it, success=False, Ybus=Y)


class _Frozen:
    """Device wrapper with its states frozen at x0() (pre-solve)."""

    def __init__(self, d):
        self.d, self.n_states, self._x = d, 0, d.x0()

    def x0(self):
        return np.zeros(0)

    def modify_ybus(self, Y):
        return self.d.modify_ybus(Y)

    def ybus_delta(self, x, nb):
        return self.d.ybus_delta(self._x, nb) if self.d.n_states else None

    def injections(self, V, x):
        return self.d.injections(V, self._x)

    def mismatch_rows(self, V, x):
        return np.zeros(0)
