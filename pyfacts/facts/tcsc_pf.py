r"""TCSC power-flow models plugged into the Newton-Raphson engine via the
``device`` protocol of ``pyfacts.powerflow.devices``.

Three ways of representing the same TCSC are provided:

1. **Fixed reactance** (``TCSC(..., mode="fixed")``): the series admittance of
   the compensated path is replaced once in ``Ybus`` (``modify_ybus``).

2. **Variable-reactance model, state variable** (``mode="power_control"``):
   the TCSC reactance :math:`X` -- or directly the firing angle :math:`\alpha`
   when ``state="alpha"`` -- becomes an extra NR unknown. One extra equation
   :math:`G = P_{km}(V,\theta,X) - P^{spec} = 0` is appended and the Jacobian
   is augmented with a column :math:`\partial S/\partial X` and a row
   :math:`[\partial G/\partial\theta,\ \partial G/\partial|V|,\ \partial G/\partial X]`
   (Fuerte-Esquivel & Acha 2000). When the state is :math:`\alpha`, the
   chain rule :math:`\partial(\cdot)/\partial\alpha = \partial(\cdot)/\partial X
   \cdot dX/d\alpha` uses the physical law of :mod:`pyfacts.facts.tcsc`.

3. **Power Injection Model** (``TCSC(..., mode="fixed", pim=True)``): ``Ybus``
   is left untouched (original line) and the TCSC is replaced by the
   equivalent bus injections

   .. math:: \Delta S_k = V_k\,[\Delta y\,(V_k - V_m)]^*,\quad
             \Delta S_m = V_m\,[\Delta y\,(V_m - V_k)]^*,\quad
             \Delta y = y(X) - y_0,

   which are passed to the engine as *specified* injections
   (:math:`S^{inj} = -\Delta S`), recomputed at every iteration. This is the
   form used for fast placement/optimisation loops because Ybus and its
   factorisation do not change with the TCSC setting.

Topology: a TCSC is either inserted **in series with an existing branch**
(``branch=...``: the compensated path impedance is :math:`r + j(x + X)`) or
**standalone between two buses** (``from_bus/to_bus``: impedance :math:`jX`,
no branch in the base case). Branches with an off-nominal tap or phase shift
are rejected (assumption H6 of docs/TCSC_MODEL.md).

Per-unit, 0-based bus indices, MATPOWER ``ppc`` column layout.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .tcsc import TCSCParameters

# MATPOWER branch columns
F_BUS, T_BUS, BR_R, BR_X, BR_B, TAP, SHIFT, BR_STATUS = 0, 1, 2, 3, 4, 8, 9, 10


def _table(case, name):
    """``case.<name>`` for a :class:`pyfacts.cases.Case`, ``case[name]`` for a ppc dict."""
    return np.asarray(case[name] if isinstance(case, dict) else getattr(case, name))


class TCSC:
    """A TCSC device for the NR engine.

    Parameters
    ----------
    params : TCSCParameters or None
        Needed whenever the firing angle is used (``alpha=``, ``state="alpha"``)
        or to report α. May be ``None`` for a pure reactance study.
    ppc : pyfacts.cases.Case or dict
        Network case (``Case`` or MATPOWER-style ppc dict, 0-based internal
        indices), needed with ``branch=``.
    branch : int, optional
        Index of the branch in series with which the TCSC is installed.
    from_bus, to_bus : int, optional
        Terminals of a standalone TCSC (no underlying branch).
    mode : ``"fixed"`` or ``"power_control"``
    alpha, x : float
        Fixed setting (``mode="fixed"``) or initial guess (``"power_control"``).
        Give one of them; ``alpha`` (rad) is converted with ``params``.
    p_spec : float
        Active-power set-point (p.u.) for ``"power_control"``.
    measure_end : ``"from"`` or ``"to"``
        Terminal at which P is controlled. ``"from"``: power leaving bus k into
        the path; ``"to"``: power leaving bus m into the path (so a flow k→m
        gives a negative value there).
    state : ``"x"`` or ``"alpha"``
        Extra NR unknown in ``"power_control"`` mode.
    pim : bool
        Represent a fixed setting with the Power Injection Model instead of
        modifying ``Ybus``.
    x_limits : (float, float), optional
        Bounds on X (p.u.) enforced by :meth:`limit_states` in power-control
        mode. Default: the capacitive operating branch of the device,
        ``[max(X(α_res + margin), -0.8 x_line), X(π - margin)]``, or ``[-0.8 x_line, 0.5 x_line]`` when no
        ``params`` are given.
    alpha_margin : float
        Distance (rad) kept from the resonance and from α = π (where
        dX/dα = 0 and the α-Jacobian column vanishes). Default 1°.
    """

    def __init__(self, params: TCSCParameters | None = None, *, ppc=None, branch=None,
                 from_bus=None, to_bus=None, mode="fixed", alpha=None, x=None,
                 p_spec=None, measure_end="from", state="x", pim=False,
                 x_limits=None, alpha_margin=np.radians(1.0)):
        if mode not in ("fixed", "power_control"):
            raise ValueError("mode must be 'fixed' or 'power_control'")
        if state not in ("x", "alpha"):
            raise ValueError("state must be 'x' or 'alpha'")
        if measure_end not in ("from", "to"):
            raise ValueError("measure_end must be 'from' or 'to'")
        if (alpha is None) == (x is None):
            raise ValueError("give exactly one of alpha= or x=")
        if (alpha is not None or state == "alpha") and params is None:
            raise ValueError("params (X_C, X_L) are required to use the firing angle")
        if mode == "power_control" and p_spec is None:
            raise ValueError("p_spec is required in power_control mode")
        if mode == "power_control" and pim:
            raise ValueError("PIM is implemented for fixed settings only (see docs)")

        self.params = params
        self.mode, self.state, self.pim = mode, state, pim
        self.p_spec, self.measure_end = p_spec, measure_end

        self.nb = None if ppc is None else int(_table(ppc, "bus").shape[0])
        if branch is not None:
            br = _table(ppc, "branch")[branch]
            tap = br[TAP].real
            if (tap not in (0.0, 1.0)) or br[SHIFT].real != 0.0:
                raise ValueError("TCSC on a transformer branch (tap/shift) is not supported")
            self.k, self.m = int(br[F_BUS].real), int(br[T_BUS].real)
            self.r, self.x_line, self.b_sh = float(br[BR_R].real), float(br[BR_X].real), float(br[BR_B].real)
            self.branch = branch
        else:
            if from_bus is None or to_bus is None:
                raise ValueError("give branch= or both from_bus= and to_bus=")
            self.k, self.m = int(from_bus), int(to_bus)
            self.r = self.x_line = self.b_sh = 0.0
            self.branch = None

        self.y0 = 0j if self.branch is None else 1.0 / complex(self.r, self.x_line)

        if alpha is not None:
            self.alpha_init = float(alpha)
            self.x_init = float(params.reactance(alpha))
        else:
            self.x_init = float(x)
            self.alpha_init = None
        # operating limits of the controlled state
        if params is not None:
            a_lo = params.capacitive_range()[0] + alpha_margin
            a_hi = min(params.alpha_max, np.pi - alpha_margin)
            self.alpha_limits = (a_lo, a_hi)
            default_x = (float(params.reactance(a_lo)), float(params.reactance(a_hi)))
            if self.x_line > 0:   # never let the path reach series resonance (x_line + X -> 0)
                default_x = (max(default_x[0], -0.8 * self.x_line), default_x[1])
                self.alpha_limits = (params.alpha_for_reactance(default_x[0]), a_hi)
        else:
            self.alpha_limits = None
            default_x = (-0.8 * self.x_line, 0.5 * self.x_line)
        self.x_limits = tuple(x_limits) if x_limits is not None else default_x
        if x_limits is not None and params is not None:
            self.alpha_limits = (params.alpha_for_reactance(x_limits[0]) if x_limits[0] < 0 else self.alpha_limits[0],
                                 self.alpha_limits[1])
        # state-variable initial value
        if mode == "power_control" and state == "alpha" and self.alpha_init is None:
            self.alpha_init = params.alpha_for_reactance(self.x_init)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def n_states(self) -> int:
        return 1 if self.mode == "power_control" else 0

    def x0(self):
        if self.mode != "power_control":
            return np.zeros(0)
        return np.array([self.alpha_init if self.state == "alpha" else self.x_init])

    def reactance_of(self, xs):
        """TCSC reactance X for the state vector ``xs`` (or the fixed setting)."""
        if self.mode != "power_control":
            return self.x_init
        if self.state == "alpha":
            return float(self.params.reactance(xs[0]))
        return float(xs[0])

    def _dX_dstate(self, xs):
        if self.state == "alpha":
            return float(self.params.dreactance(xs[0]))
        return 1.0

    def y_series(self, X):
        """Series admittance of the compensated path."""
        return 1.0 / complex(self.r, self.x_line + X)

    def _delta_y_matrix(self, dy, nb):
        k, m = self.k, self.m
        return sp.csr_matrix(([dy, dy, -dy, -dy], ([k, m, k, m], [k, m, m, k])), shape=(nb, nb))

    # ------------------------------------------------------------------
    # device protocol
    # ------------------------------------------------------------------
    def modify_ybus(self, Ybus):
        """Fixed-reactance model: replace the path admittance once."""
        self.nb = Ybus.shape[0]
        if self.mode == "fixed" and not self.pim:
            dy = self.y_series(self.x_init) - self.y0
            return Ybus + self._delta_y_matrix(dy, Ybus.shape[0])
        return Ybus

    def limit_states(self, xs):
        """Clip the state to its operating range (called after each NR update).

        Keeps α on the capacitive branch (away from resonance) and X inside
        ``x_limits``; also prevents divergence from a flat start, where the
        first NR step on X is typically far too large.
        """
        if self.mode != "power_control":
            return xs
        lo, hi = self.alpha_limits if self.state == "alpha" else self.x_limits
        return np.clip(xs, lo, hi)

    def at_limit(self, xs, tol=1e-9):
        """True if the state sits on a bound (set-point not reachable)."""
        if self.mode != "power_control":
            return False
        lo, hi = self.alpha_limits if self.state == "alpha" else self.x_limits
        return bool(xs[0] <= lo + tol or xs[0] >= hi - tol)

    def ybus_delta(self, xs, nb=None):
        """State-dependent Ybus contribution (variable-reactance model)."""
        nb = nb if nb is not None else self.nb
        if self.mode != "power_control":
            return sp.csr_matrix((nb, nb), dtype=complex)
        dy = self.y_series(self.reactance_of(xs)) - self.y0
        return self._delta_y_matrix(dy, nb)

    def injections(self, V, xs):
        """PIM: specified injections S_inj (complex, nb) replacing the TCSC."""
        nb = len(V)
        s = np.zeros(nb, dtype=complex)
        if not (self.mode == "fixed" and self.pim):
            return s
        dy = self.y_series(self.x_init) - self.y0
        vk, vm = V[self.k], V[self.m]
        s[self.k] -= vk * np.conj(dy * (vk - vm))
        s[self.m] -= vm * np.conj(dy * (vm - vk))
        return s

    def dS_dx(self, V, xs):
        """∂S_calc/∂state, shape (nb, n_states)."""
        nb = len(V)
        out = np.zeros((nb, self.n_states), dtype=complex)
        if self.mode != "power_control":
            return out
        X = self.reactance_of(xs)
        yc = np.conj(self.y_series(X))
        dyc_dX = 1j * yc**2              # conj(dy/dX), dy/dX = -j y²
        vk, vm = V[self.k], V[self.m]
        g = self._dX_dstate(xs)
        out[self.k, 0] = dyc_dX * (abs(vk) ** 2 - vk * np.conj(vm)) * g
        out[self.m, 0] = dyc_dX * (abs(vm) ** 2 - vm * np.conj(vk)) * g
        return out

    def _end(self):
        return (self.k, self.m) if self.measure_end == "from" else (self.m, self.k)

    def branch_flow(self, V, xs):
        """Complex power leaving the measuring terminal into the path (p.u.)."""
        i, j = self._end()
        y = self.y_series(self.reactance_of(xs))
        vi, vj = V[i], V[j]
        return vi * np.conj(y * (vi - vj) + 0.5j * self.b_sh * vi)

    def mismatch_rows(self, V, xs):
        if self.mode != "power_control":
            return np.zeros(0)
        return np.array([self.branch_flow(V, xs).real - self.p_spec])

    def constraint_jac(self, V, xs):
        """(dG/dVa (n_states, nb), dG/dVm (n_states, nb), dG/dx (n_states, n_states))."""
        nb = len(V)
        dVa = np.zeros((self.n_states, nb))
        dVm = np.zeros((self.n_states, nb))
        dx = np.zeros((self.n_states, self.n_states))
        if self.mode != "power_control":
            return dVa, dVm, dx
        i, j = self._end()
        X = self.reactance_of(xs)
        yc = np.conj(self.y_series(X))
        vi, vj = V[i], V[j]
        ei, ej = vi / abs(vi), vj / abs(vj)
        cross = yc * vi * np.conj(vj)
        dVa[0, i] = (-1j * cross).real
        dVa[0, j] = (1j * cross).real
        # shunt term -j b/2 |Vi|² has no real part
        dVm[0, i] = (2 * yc * abs(vi) - yc * ei * np.conj(vj)).real
        dVm[0, j] = (-yc * vi * np.conj(ej)).real
        dyc_dX = 1j * yc**2
        dx[0, 0] = (dyc_dX * (abs(vi) ** 2 - vi * np.conj(vj))).real * self._dX_dstate(xs)
        return dVa, dVm, dx

    # ------------------------------------------------------------------
    # post-processing
    # ------------------------------------------------------------------
    def results(self, V, xs=None):
        """Operating point of the TCSC after convergence."""
        xs = self.x0() if xs is None else xs
        X = self.reactance_of(xs)
        y = self.y_series(X)
        vk, vm = V[self.k], V[self.m]
        i_series = y * (vk - vm)
        alpha = None
        if self.params is not None:
            if self.mode == "power_control" and self.state == "alpha":
                alpha = float(xs[0])
            elif self.alpha_init is not None and self.mode == "fixed":
                alpha = self.alpha_init
            else:
                try:
                    region = "capacitive" if X < 0 else "inductive"
                    alpha = self.params.alpha_for_reactance(X, region=region)
                except ValueError:
                    alpha = None
        s_from = vk * np.conj(i_series + 0.5j * self.b_sh * vk)
        s_to = vm * np.conj(-i_series + 0.5j * self.b_sh * vm)
        return {
            "x_tcsc": X,
            "alpha_rad": alpha,
            "alpha_deg": None if alpha is None else float(np.degrees(alpha)),
            "compensation_pct": (-X / self.x_line * 100.0) if self.x_line else None,
            "s_from": s_from,
            "s_to": s_to,
            "i_series": i_series,
            "q_tcsc": abs(i_series) ** 2 * X,   # reactive power absorbed (>0 inductive)
            "p_loss_path": (s_from + s_to).real,
        }
