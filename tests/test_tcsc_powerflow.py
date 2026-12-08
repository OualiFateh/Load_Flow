import copy

import numpy as np
import pytest
import scipy.sparse as sp

from pyfacts.cases import from_ppc
from pyfacts.facts import TCSC, TCSCParameters
from pyfacts.powerflow import runpf as _runpf
from pyfacts.powerflow.ybus import make_ybus as _make_ybus


def runpf(ppc, devices=()):
    """Engine run on a pandapower ppc; returns the fields the tests use."""
    res = _runpf(from_ppc(copy.deepcopy(ppc)), method="nr", devices=list(devices), max_iter=30)
    return {"V": res.V, "xs": res.device_states, "iterations": res.iterations,
            "success": res.converged}


def make_ybus(ppc):
    return _make_ybus(from_ppc(copy.deepcopy(ppc)))[0]

BR = 1                 # IEEE 14 line 1-5 (0-based buses 0 -> 4), x = 0.223 p.u.
PARAMS = TCSCParameters(x_c=0.04, x_l=0.008)   # ϖ = 2.236, α_res ≈ 139.75°
TOL = 1e-6             # p.u. / rad acceptance vs pandapower


def pp_voltages(net):
    return net.res_bus.vm_pu.values * np.exp(1j * np.radians(net.res_bus.va_degree.values))


def run_pp_with_line_x(net0, line, x_extra_pu):
    import pandapower as pp
    net = copy.deepcopy(net0)
    zbase = net.bus.vn_kv[net.line.from_bus[line]] ** 2 / net.sn_mva
    l = net.line.loc[line]
    net.line.loc[line, "x_ohm_per_km"] = l.x_ohm_per_km + x_extra_pu * zbase / l.length_km
    pp.runpp(net, tolerance_mva=1e-12, numba=False)
    return pp_voltages(net)


# ---------------------------------------------------------------- harness
def test_engine_matches_pandapower_base(ppc14, pp_case14):
    r = runpf(ppc14)
    assert r["success"]
    assert np.max(abs(r["V"] - pp_voltages(pp_case14))) < TOL


# ---------------------------------------------------------------- derivatives
@pytest.mark.parametrize("state,x0", [("x", -0.08), ("alpha", 2.9)])
@pytest.mark.parametrize("end", ["from", "to"])
def test_device_derivatives_fd(ppc14, state, x0, end):
    kw = dict(x=x0) if state == "x" else dict(alpha=x0)
    d = TCSC(PARAMS, ppc=ppc14, branch=BR, mode="power_control", p_spec=0.5,
             state=state, measure_end=end, **kw)
    rng = np.random.default_rng(0)
    nb = ppc14["bus"].shape[0]
    Va, Vm = rng.normal(0, 0.1, nb), 1 + rng.normal(0, 0.03, nb)
    Y0 = make_ybus(ppc14)
    xs = d.x0()

    def S(Va, Vm, xs):
        V = Vm * np.exp(1j * Va)
        Y = Y0 + d.ybus_delta(xs, nb)
        return V * np.conj(Y @ V)

    def G(Va, Vm, xs):
        return d.mismatch_rows(Vm * np.exp(1j * Va), xs)[0]

    V = Vm * np.exp(1j * Va)
    h = 1e-7
    fd = (S(Va, Vm, xs + h) - S(Va, Vm, xs - h)) / (2 * h)
    assert np.allclose(d.dS_dx(V, xs)[:, 0], fd, rtol=1e-6, atol=1e-8)
    gVa, gVm, gx = d.constraint_jac(V, xs)
    assert gx[0, 0] == pytest.approx((G(Va, Vm, xs + h) - G(Va, Vm, xs - h)) / (2 * h), rel=1e-6)
    for b in range(nb):
        e = np.zeros(nb); e[b] = h
        assert gVa[0, b] == pytest.approx((G(Va + e, Vm, xs) - G(Va - e, Vm, xs)) / (2 * h), abs=1e-7)
        assert gVm[0, b] == pytest.approx((G(Va, Vm + e, xs) - G(Va, Vm - e, xs)) / (2 * h), abs=1e-7)


# ---------------------------------------------------------------- fixed setting
@pytest.mark.parametrize("pim", [False, True])
def test_fixed_alpha_matches_pandapower(ppc14, pp_case14, pim):
    alpha = np.radians(160.0)
    X = PARAMS.reactance(alpha)
    d = TCSC(PARAMS, ppc=ppc14, branch=BR, alpha=alpha, pim=pim)
    r = runpf(ppc14, [d])
    assert r["success"]
    v_ref = run_pp_with_line_x(pp_case14, BR, X)
    assert np.max(abs(r["V"] - v_ref)) < TOL


# ---------------------------------------------------------------- power control
@pytest.mark.parametrize("state,init", [("x", dict(x=-0.1)), ("alpha", dict(alpha=np.radians(170)))])
@pytest.mark.parametrize("end", ["from", "to"])
def test_power_control(ppc14, pp_case14, state, init, end):
    p_spec = 0.95 if end == "from" else -0.92
    d = TCSC(PARAMS, ppc=ppc14, branch=BR, mode="power_control", p_spec=p_spec,
             state=state, measure_end=end, **init)
    r = runpf(ppc14, [d])
    assert r["success"] and r["iterations"] <= 15
    res = d.results(r["V"], r["xs"][0])
    s_end = res["s_from"] if end == "from" else res["s_to"]
    assert s_end.real == pytest.approx(p_spec, abs=1e-9)
    assert res["x_tcsc"] < 0 and res["alpha_deg"] > np.degrees(PARAMS.capacitive_range()[0])
    # same X as a fixed reactance -> same operating point as pandapower
    v_ref = run_pp_with_line_x(pp_case14, BR, res["x_tcsc"])
    assert np.max(abs(r["V"] - v_ref)) < TOL


def test_state_x_and_alpha_agree(ppc14):
    common = dict(ppc=ppc14, branch=BR, mode="power_control", p_spec=0.95)
    a = TCSC(PARAMS, state="x", x=-0.1, **common)
    b = TCSC(PARAMS, state="alpha", alpha=np.radians(170), **common)
    ra, rb = runpf(ppc14, [a]), runpf(ppc14, [b])
    assert np.max(abs(ra["V"] - rb["V"])) < 1e-9
    assert PARAMS.reactance(rb["xs"][0][0]) == pytest.approx(ra["xs"][0][0], rel=1e-8)


# ---------------------------------------------------------------- vs pandapower TCSC element
def test_fc_tcr_power_control_vs_pandapower_tcsc(pp_case14):
    """Firing-angle state with the FC-TCR law reproduces pandapower's TCSC element.

    Both sides: line 1-5 rerouted to an auxiliary bus (15th bus), standalone
    TCSC between the auxiliary bus and bus 5, P = 90 MW arriving at bus 5.
    """
    import pandapower as pp
    net = copy.deepcopy(pp_case14)
    vn = net.bus.vn_kv[4]
    zb = vn**2 / net.sn_mva
    xl_pu, xc_pu = 0.008, 0.04
    aux = pp.create_bus(net, vn_kv=vn)
    net.line.loc[BR, "to_bus"] = aux
    base = copy.deepcopy(net)              # same topology, TCSC removed (aux bus left on the line)
    pp.runpp(base, numba=False)
    ppc = copy.deepcopy(base._ppc)
    # pandapower: p_to_mw = power leaving bus 5 into the TCSC = -90 MW.
    # NB: pandapower's own NR is fragile here (from other initial angles it fails or finds an
    # over-compensated root at α ≈ 136°); 165° gives the physical root.
    pp.create_tcsc(net, aux, 4, x_l_ohm=xl_pu * zb, x_cvar_ohm=-xc_pu * zb, set_p_to_mw=-90.0,
                   thyristor_firing_angle_degree=165, controllable=True)
    pp.runpp(net, tolerance_mva=1e-12, numba=False, max_iteration=100, init="dc")
    v_ref = pp_voltages(net)

    params = TCSCParameters(x_c=xc_pu, x_l=xl_pu, law="fc_tcr")
    d = TCSC(params, ppc=ppc, from_bus=aux, to_bus=4, mode="power_control", state="alpha",
             alpha=np.radians(165), p_spec=-0.90, measure_end="to")
    r = runpf(ppc, [d])
    assert r["success"]
    assert np.max(abs(r["V"] - v_ref)) < TOL
    assert np.degrees(r["xs"][0][0]) == pytest.approx(net.res_tcsc.thyristor_firing_angle_degree[0], abs=1e-5)
    assert d.results(r["V"], r["xs"][0])["x_tcsc"] == pytest.approx(net.res_tcsc.x_ohm[0] / zb, abs=1e-7)


def test_unreachable_setpoint_hits_limit(ppc14):
    d = TCSC(PARAMS, ppc=ppc14, branch=BR, mode="power_control", p_spec=1.5, x=-0.05)
    r = runpf(ppc14, [d])
    assert not r["success"] and d.at_limit(r["xs"][0])
    assert r["xs"][0][0] == pytest.approx(-0.8 * ppc14["branch"][BR, 3].real)   # series-resonance guard of the path
