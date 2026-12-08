"""Sparse bus admittance matrix (MATPOWER pi-model with off-nominal taps and phase shifters)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from pyfacts.powerflow.idx import BR_B, BR_R, BR_STATUS, BR_X, BS, F_BUS, GS, SHIFT, T_BUS, TAP


def branch_admittances(case, branch=None):
    """Return the 2x2 branch admittance terms ``(Yff, Yft, Ytf, Ytt)`` per branch.

    Out-of-service branches get zero admittances. ``TAP == 0`` means a line
    (ratio 1). ``SHIFT`` is in degrees.
    """
    br = case.branch if branch is None else branch
    status = br[:, BR_STATUS]
    ys = status / (br[:, BR_R] + 1j * br[:, BR_X])
    bc = status * br[:, BR_B]
    tap = np.where(br[:, TAP] == 0, 1.0, br[:, TAP]) * np.exp(1j * np.deg2rad(br[:, SHIFT]))
    ytt = ys + 1j * bc / 2
    yff = ytt / (tap * np.conj(tap))
    yft = -ys / np.conj(tap)
    ytf = -ys / tap
    return yff, yft, ytf, ytt


def make_ybus(case, bus=None, branch=None):
    """Build ``Ybus`` (nb x nb) and the branch matrices ``Yf``, ``Yt`` (nl x nb), all CSR.

    ``Yf @ V`` gives the current injected at the *from* end of every branch,
    ``Yt @ V`` at the *to* end. ``bus``/``branch`` overrides are used by FDLF
    to build B' and B'' from modified data.
    """
    bus = case.bus if bus is None else bus
    branch = case.branch if branch is None else branch
    nb, nl = bus.shape[0], branch.shape[0]
    yff, yft, ytf, ytt = branch_admittances(case, branch)
    ysh = (bus[:, GS] + 1j * bus[:, BS]) / case.base_mva

    f = branch[:, F_BUS].astype(int)
    t = branch[:, T_BUS].astype(int)
    rows = np.r_[np.arange(nl), np.arange(nl)]
    cols = np.r_[f, t]
    Yf = sp.csr_matrix((np.r_[yff, yft], (rows, cols)), shape=(nl, nb))
    Yt = sp.csr_matrix((np.r_[ytf, ytt], (rows, cols)), shape=(nl, nb))
    Cf = sp.csr_matrix((np.ones(nl), (np.arange(nl), f)), shape=(nl, nb))
    Ct = sp.csr_matrix((np.ones(nl), (np.arange(nl), t)), shape=(nl, nb))
    Ybus = (Cf.T @ Yf + Ct.T @ Yt + sp.diags(ysh)).tocsr()
    return Ybus, Yf, Yt
