"""Hook protocol letting FACTS devices plug into the power-flow solvers.

A device is any object implementing a subset of the methods below; every
method is optional (missing = no effect). Bus indices are internal 0-based.

Fixed-parameter devices (e.g. TCSC as a fixed reactance)
    ``modify_ybus(Ybus) -> Ybus``  called once before iterating.

Power Injection Model (PIM)
    ``injections(V, x) -> complex (nb,)``   added to the *specified* injections
    ``dinjections_dV(V, x) -> (dSinj_dVa, dSinj_dVm)``  nb x nb (sparse or dense)

Devices with their own state variables (e.g. X_TCSC controlling P_km)
    ``n_states: int`` and ``x0() -> (n_states,)``
    ``ybus_delta(x) -> sparse nb x nb``     admittance added to Ybus each iteration
    ``dS_dx(V, x) -> complex (nb, n_states)``
        derivative w.r.t. x of the complex mismatch ``S_calc - S_spec``
        (so a PIM device returns ``-d(injections)/dx`` here).
    ``mismatch_rows(V, x) -> (n_states,)``  extra equations g(V, x) = 0
    ``limit_states(x) -> x``  optional clipping applied right after each NR update
        of the states (e.g. keep X_TCSC away from series resonance)
    ``constraint_jac(V, x) -> (dG_dVa (n_states, nb), dG_dVm (n_states, nb), dG_dx (n_states, n_states))``

Newton-Raphson ordering: unknowns ``[theta(pv+pq), |V|(pq), x_dev1, x_dev2, ...]``,
equations ``[dP(pv+pq), dQ(pq), g_dev1, g_dev2, ...]``.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Device(Protocol):
    """Marker protocol; see module docstring for the optional methods."""


def n_states(device) -> int:
    return int(getattr(device, "n_states", 0) or 0)


def x0(device) -> np.ndarray:
    if n_states(device) == 0:
        return np.zeros(0)
    return np.asarray(device.x0(), dtype=float)
