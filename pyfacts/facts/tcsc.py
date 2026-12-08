r"""Physical steady-state reactance of a TCSC as a function of the firing angle.

Two laws are provided:

``"physical"`` (default)
    Fundamental-frequency reactance of a fixed capacitor :math:`X_C` in parallel
    with a thyristor-controlled reactor :math:`X_L`, *including* the
    capacitor/reactor interaction during the conduction interval
    (Fuerte-Esquivel, Acha & Ambriz-Pérez, IEEE Trans. Power Syst. 15(1), 2000;
    Acha et al., *FACTS: Modelling and Simulation in Power Networks*, 2004):

    .. math::

        X_{TCSC}(\alpha) = -X_C + C_1\,[2(\pi-\alpha) + \sin 2(\pi-\alpha)]
                           - C_2\cos^2(\pi-\alpha)\,[\varpi\tan(\varpi(\pi-\alpha))
                           - \tan(\pi-\alpha)]

    with :math:`X_{LC}=X_C X_L/(X_C-X_L)`, :math:`C_1=(X_C+X_{LC})/\pi`,
    :math:`C_2=4X_{LC}^2/(\pi X_L)`, :math:`\varpi=\sqrt{X_C/X_L}`.

``"fc_tcr"``
    Quasi-static fixed-capacitor + TCR susceptance law (no harmonic interaction),
    :math:`X = 1/(B_{TCR}(\alpha) - 1/X_C)` with
    :math:`B_{TCR}=(2(\pi-\alpha)+\sin 2\alpha)/(\pi X_L)`.
    This is the law used by pandapower's ``tcsc`` element; it is kept to
    cross-validate the power-flow integration against pandapower.

Conventions (see docs/TCSC_MODEL.md):

* :math:`\alpha` in radians, :math:`\alpha\in[\pi/2,\pi]`, measured from the zero
  crossing of the capacitor voltage. :math:`\alpha=\pi` → thyristors blocked
  (:math:`X=-X_C`); :math:`\alpha=\pi/2` → full conduction (:math:`X=+X_{LC}`).
* ``X_C`` and ``X_L`` are positive magnitudes in p.u. on the system base.
* The returned reactance is signed: **negative = capacitive**, positive = inductive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAWS = ("physical", "fc_tcr")


@dataclass(frozen=True)
class TCSCParameters:
    """Electrical parameters of one TCSC module.

    Attributes
    ----------
    x_c : capacitor reactance magnitude, p.u. (> 0)
    x_l : reactor reactance magnitude, p.u. (> 0, must be < x_c)
    law : ``"physical"`` or ``"fc_tcr"``
    alpha_min, alpha_max : firing-angle limits in radians (default π/2..π)
    """

    x_c: float
    x_l: float
    law: str = "physical"
    alpha_min: float = np.pi / 2
    alpha_max: float = np.pi

    def __post_init__(self):
        if self.x_c <= 0 or self.x_l <= 0:
            raise ValueError("x_c and x_l must be positive magnitudes (p.u.)")
        if self.x_l >= self.x_c:
            raise ValueError("x_l must be smaller than x_c (otherwise no capacitive region)")
        if self.law not in LAWS:
            raise ValueError(f"law must be one of {LAWS}")

    # -- derived constants -------------------------------------------------
    @property
    def varpi(self) -> float:
        """ϖ = sqrt(X_C / X_L) = ω_r / ω (normalised LC resonance frequency)."""
        return float(np.sqrt(self.x_c / self.x_l))

    @property
    def x_lc(self) -> float:
        """Reactance of L ‖ C, i.e. X(α=π/2) of the physical law."""
        return self.x_c * self.x_l / (self.x_c - self.x_l)

    # -- reactance law -----------------------------------------------------
    def reactance(self, alpha):
        """Signed TCSC reactance X(α) in p.u. (negative = capacitive)."""
        return tcsc_reactance(alpha, self.x_c, self.x_l, self.law)

    def dreactance(self, alpha):
        """dX/dα in p.u./rad."""
        return tcsc_dreactance_dalpha(alpha, self.x_c, self.x_l, self.law)

    def resonance_angles(self):
        """Firing angles (rad, ascending) where X(α) → ±∞, inside [π/2, π]."""
        return resonance_angles(self.x_c, self.x_l, self.law)

    def capacitive_range(self):
        """(α_low, α_high) open interval of the capacitive branch next to α=π."""
        res = self.resonance_angles()
        return (res[-1] if len(res) else np.pi / 2, np.pi)

    def alpha_for_reactance(self, x_target, region="capacitive", tol=1e-12):
        """Inverse law: firing angle giving reactance ``x_target``.

        ``region="capacitive"`` searches the branch (α_res,max, π] adjacent to
        α=π (X ≤ -X_C); ``"inductive"`` searches [π/2, α_res,min) (X ≥ X(π/2)).
        Raises ``ValueError`` if ``x_target`` is not reachable on that branch.
        """
        res = self.resonance_angles()
        eps = 1e-9
        if region == "capacitive":
            lo = (res[-1] if len(res) else np.pi / 2) + eps
            hi = np.pi
        elif region == "inductive":
            lo = np.pi / 2
            hi = (res[0] if len(res) else np.pi) - eps
        else:
            raise ValueError("region must be 'capacitive' or 'inductive'")
        f = lambda a: self.reactance(a) - x_target  # noqa: E731
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            raise ValueError(
                f"X={x_target:.6g} p.u. not reachable on the {region} branch "
                f"[X({lo:.4f})={self.reactance(lo):.4g}, X({hi:.4f})={self.reactance(hi):.4g}]"
            )
        # X(α) is monotonic on each branch -> bisection then Newton polish
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            if flo * fm <= 0:
                hi = mid
            else:
                lo, flo = mid, fm
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Vectorised functions
# ---------------------------------------------------------------------------
def _consts(x_c, x_l):
    x_lc = x_c * x_l / (x_c - x_l)
    c1 = (x_c + x_lc) / np.pi
    c2 = 4.0 * x_lc**2 / (x_l * np.pi)
    w = np.sqrt(x_c / x_l)
    return x_lc, c1, c2, w


def tcsc_reactance(alpha, x_c, x_l, law="physical"):
    """Signed TCSC reactance X(α) (p.u.). See module docstring."""
    alpha = np.asarray(alpha, dtype=float)
    if law == "physical":
        _, c1, c2, w = _consts(x_c, x_l)
        b = np.pi - alpha  # β = π - α  (half conduction angle)
        # cos²β·tanβ = ½ sin2β  -> no singularity at β = π/2
        return (-x_c + c1 * (2 * b + np.sin(2 * b))
                - c2 * (np.cos(b) ** 2 * w * np.tan(w * b) - 0.5 * np.sin(2 * b)))
    if law == "fc_tcr":
        b_tcr = (2 * (np.pi - alpha) + np.sin(2 * alpha)) / (np.pi * x_l)
        return 1.0 / (b_tcr - 1.0 / x_c)
    raise ValueError(f"unknown law {law!r}")


def tcsc_dreactance_dalpha(alpha, x_c, x_l, law="physical"):
    """Analytic derivative dX/dα (p.u./rad)."""
    alpha = np.asarray(alpha, dtype=float)
    if law == "physical":
        _, c1, c2, w = _consts(x_c, x_l)
        b = np.pi - alpha
        cb, cwb = np.cos(b), np.cos(w * b)
        # dX/dβ
        dx_db = (2 * c1 * (1 + np.cos(2 * b))
                 + c2 * np.sin(2 * b) * w * np.tan(w * b)
                 - c2 * (w**2 * cb**2 / cwb**2 - np.cos(2 * b)))
        return -dx_db
    if law == "fc_tcr":
        b_tcr = (2 * (np.pi - alpha) + np.sin(2 * alpha)) / (np.pi * x_l)
        db_da = (-2 + 2 * np.cos(2 * alpha)) / (np.pi * x_l)
        return -db_da / (b_tcr - 1.0 / x_c) ** 2
    raise ValueError(f"unknown law {law!r}")


def resonance_angles(x_c, x_l, law="physical"):
    """Resonance firing angles in [π/2, π] (radians, ascending)."""
    if law == "physical":
        w = np.sqrt(x_c / x_l)
        # ϖ(π-α) = (2k-1)π/2  with  π-α ∈ (0, π/2]
        out = []
        k = 1
        while True:
            b = (2 * k - 1) * np.pi / (2 * w)
            if b > np.pi / 2 + 1e-12:
                break
            out.append(np.pi - b)
            k += 1
        return np.sort(np.array(out))
    if law == "fc_tcr":
        # B_TCR(α) = 1/X_C, B_TCR decreasing from π/(πX_L)=1/X_L at π/2 to 0 at π
        g = lambda a: (2 * (np.pi - a) + np.sin(2 * a)) / (np.pi * x_l) - 1 / x_c  # noqa: E731
        lo, hi = np.pi / 2, np.pi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0:
                lo = mid
            else:
                hi = mid
        return np.array([0.5 * (lo + hi)])
    raise ValueError(f"unknown law {law!r}")
