import numpy as np
import pytest

from pyfacts.facts.tcsc import TCSCParameters, tcsc_dreactance_dalpha, tcsc_reactance

XC, XL = 0.06, 0.01  # ϖ = 2.449 -> one resonance


@pytest.mark.parametrize("law", ["physical", "fc_tcr"])
def test_limits(law):
    p = TCSCParameters(XC, XL, law=law)
    assert p.reactance(np.pi) == pytest.approx(-XC, abs=1e-14)       # thyristors blocked
    assert p.reactance(np.pi / 2) == pytest.approx(p.x_lc, rel=1e-12)  # full conduction: L || C


def test_resonance_physical():
    p = TCSCParameters(XC, XL)
    (a_r,) = p.resonance_angles()
    assert a_r == pytest.approx(np.pi - np.pi / (2 * p.varpi))
    assert p.reactance(a_r + 1e-6) < -1e3        # capacitive side -> -inf
    assert p.reactance(a_r - 1e-6) > 1e3         # inductive side -> +inf


def test_multiple_resonances():
    p = TCSCParameters(0.1, 0.004)  # ϖ = 5 -> 3 resonances in [90°,180°]
    assert len(p.resonance_angles()) == 3


@pytest.mark.parametrize("law", ["physical", "fc_tcr"])
def test_derivative_fd(law):
    p = TCSCParameters(XC, XL, law=law)
    a_r = p.resonance_angles()[-1]
    for a in np.r_[np.linspace(a_r + 0.05, np.pi, 7), np.linspace(np.pi / 2, a_r - 0.05, 5)]:
        h = 1e-6
        fd = (tcsc_reactance(a + h, XC, XL, law) - tcsc_reactance(a - h, XC, XL, law)) / (2 * h)
        assert tcsc_dreactance_dalpha(a, XC, XL, law) == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_monotonic_capacitive_branch_and_inverse():
    p = TCSCParameters(XC, XL)
    lo, hi = p.capacitive_range()
    a = np.linspace(lo + 1e-3, hi, 500)
    x = p.reactance(a)
    assert np.all(np.diff(x) > 0) and np.all(x <= -XC + 1e-12)
    for xt in (-0.07, -0.1, -0.3):
        assert p.reactance(p.alpha_for_reactance(xt)) == pytest.approx(xt, rel=1e-9)
    with pytest.raises(ValueError):
        p.alpha_for_reactance(-0.05)  # less than X_C: unreachable in capacitive mode


def test_bad_parameters():
    with pytest.raises(ValueError):
        TCSCParameters(0.01, 0.06)
