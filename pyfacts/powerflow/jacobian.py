"""Partial derivatives of complex bus injections in polar coordinates."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def dSbus_dV(Ybus, V):
    """Return ``(dS_dVa, dS_dVm)`` for ``S = diag(V) conj(Ybus V)`` (sparse, nb x nb).

    Vectorised formulation (no loops over buses), as in MATPOWER ``dSbus_dV``.
    """
    Ibus = Ybus @ V
    diagV = sp.diags(V)
    diagIbus = sp.diags(Ibus)
    diagVnorm = sp.diags(V / np.abs(V))
    dS_dVm = diagV @ np.conj(Ybus @ diagVnorm) + np.conj(diagIbus) @ diagVnorm
    dS_dVa = 1j * diagV @ np.conj(diagIbus - Ybus @ diagV)
    return dS_dVa.tocsr(), dS_dVm.tocsr()


def polar_jacobian(dS_dVa, dS_dVm, pvpq, pq):
    """Assemble the reduced NR Jacobian.

    Rows: ``[P(pv+pq), Q(pq)]``; columns: ``[theta(pv+pq), |V|(pq)]``.
    """
    j11 = dS_dVa[pvpq][:, pvpq].real
    j12 = dS_dVm[pvpq][:, pq].real
    j21 = dS_dVa[pq][:, pvpq].imag
    j22 = dS_dVm[pq][:, pq].imag
    return sp.bmat([[j11, j12], [j21, j22]], format="csr")
