"""Minimal devices used to exercise the solver hooks (not physical TCSC models)."""
import numpy as np
import scipy.sparse as sp


def _pair_matrix(nb, f, t, y):
    return sp.csr_matrix((np.array([y, -y, -y, y]), ([f, f, t, t], [f, t, f, t])), shape=(nb, nb))


class FixedParallelReactance:
    """Adds a series reactance X between f and t through ``modify_ybus``."""

    def __init__(self, nb, f, t, x):
        self.nb, self.f, self.t, self.x = nb, f, t, x

    def modify_ybus(self, Ybus):
        return Ybus + _pair_matrix(self.nb, self.f, self.t, 1 / (1j * self.x))


class PowerControlledReactance:
    """Series reactance X (state variable) between f and t holding P_ft = p_spec [p.u.]."""

    n_states = 1

    def __init__(self, nb, f, t, p_spec, x_init=0.5):
        self.nb, self.f, self.t, self.p_spec, self.x_init = nb, f, t, p_spec, x_init

    def x0(self):
        return np.array([self.x_init])

    def ybus_delta(self, x):
        return _pair_matrix(self.nb, self.f, self.t, 1 / (1j * x[0]))

    def _sft(self, V, x):
        y = 1 / (1j * x[0])
        return np.conj(y) * (abs(V[self.f]) ** 2 - V[self.f] * np.conj(V[self.t]))

    def dS_dx(self, V, x):
        dy = 1j / x[0] ** 2
        f, t = self.f, self.t
        out = np.zeros((self.nb, 1), complex)
        out[f, 0] = V[f] * np.conj(dy * (V[f] - V[t]))
        out[t, 0] = V[t] * np.conj(dy * (V[t] - V[f]))
        return out

    def mismatch_rows(self, V, x):
        return np.array([self._sft(V, x).real - self.p_spec])

    def constraint_jac(self, V, x):
        f, t = self.f, self.t
        cy = np.conj(1 / (1j * x[0]))
        vfvt = V[f] * np.conj(V[t])
        gVa = np.zeros((1, self.nb))
        gVm = np.zeros((1, self.nb))
        gVa[0, f] = (-cy * 1j * vfvt).real
        gVa[0, t] = (cy * 1j * vfvt).real
        gVm[0, f] = (cy * (2 * abs(V[f]) - V[f] / abs(V[f]) * np.conj(V[t]))).real
        gVm[0, t] = (cy * (-V[f] * np.conj(V[t] / abs(V[t])))).real
        dcy = np.conj(1j / x[0] ** 2)
        gx = np.array([[(dcy * (abs(V[f]) ** 2 - vfvt)).real]])
        return gVa, gVm, gx
