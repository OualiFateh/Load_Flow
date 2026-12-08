import numpy as np
import pytest

from pyfacts.cases import case14, case_ieee30
from pyfacts.powerflow import bus_types, dSbus_dV, make_ybus, newton_raphson, runpf
from pyfacts.powerflow.idx import BR_B, BR_R, BR_X, F_BUS, T_BUS
from pyfacts.powerflow.solve import initial_voltage, make_sbus
from toy_devices import FixedParallelReactance, PowerControlledReactance

CASES = {"case14": case14, "case_ieee30": case_ieee30}


def test_case_sizes():
    c14, c30 = case14(), case_ieee30()
    assert (c14.n_bus, c14.n_branch, c14.gen.shape[0]) == (14, 20, 5)
    assert (c30.n_bus, c30.n_branch, c30.gen.shape[0]) == (30, 41, 6)


@pytest.mark.parametrize("name", CASES)
def test_jacobian_matches_finite_differences(name):
    case = CASES[name]()
    Ybus = make_ybus(case)[0]
    rng = np.random.default_rng(0)
    V = (1 + 0.05 * rng.standard_normal(case.n_bus)) * np.exp(1j * 0.1 * rng.standard_normal(case.n_bus))
    dVa, dVm = dSbus_dV(Ybus, V)
    S = lambda V: V * np.conj(Ybus @ V)
    h = 1e-7
    for k in range(case.n_bus):
        Va_p = np.angle(V); Va_p[k] += h
        Vm_p = np.abs(V); Vm_p[k] += h
        fd_a = (S(np.abs(V) * np.exp(1j * Va_p)) - S(V)) / h
        fd_m = (S(Vm_p * np.exp(1j * np.angle(V))) - S(V)) / h
        assert np.allclose(dVa[:, [k]].toarray().ravel(), fd_a, atol=1e-5)
        assert np.allclose(dVm[:, [k]].toarray().ravel(), fd_m, atol=1e-5)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["nr", "fdxb", "fdbx"])
def test_converges(name, method):
    res = runpf(CASES[name](), method=method)
    assert res.converged
    assert res.mismatch_history[-1] < 1e-10
    if method == "nr":
        assert res.iterations <= 6  # quadratic convergence


def test_case14_reference_values():
    """Published MATPOWER case14 solution (runpf, flat start)."""
    res = runpf(case14())
    assert res.p_loss_total == pytest.approx(13.393, abs=1e-3)
    assert res.p_gen[0] == pytest.approx(232.393, abs=1e-3)
    assert res.vm[13] == pytest.approx(1.036, abs=1e-3)
    assert res.va_deg[13] == pytest.approx(-16.034, abs=1e-3)


def test_fixed_device_equals_extra_branch():
    case = case14()
    f, t, x = 3, 8, 0.3  # buses 4 and 9 (internal 0-based)
    with_dev = runpf(case, devices=[FixedParallelReactance(case.n_bus, f, t, x)])
    extended = case.copy()
    row = extended.branch[0].copy()
    row[[F_BUS, T_BUS, BR_R, BR_X, BR_B]] = [f, t, 0.0, x, 0.0]
    row[8:10] = 0.0
    extended.branch = np.vstack([extended.branch, row])
    ref = runpf(extended)
    assert np.allclose(with_dev.V, ref.V, atol=1e-12)


@pytest.mark.parametrize("p_spec", [0.10, 0.20])
def test_state_device_reaches_power_target(p_spec):
    case = case14()
    ref, pv, pq = bus_types(case)
    Ybus = make_ybus(case)[0]
    dev = PowerControlledReactance(case.n_bus, 3, 8, p_spec, x_init=0.5)
    out = newton_raphson(Ybus, make_sbus(case), initial_voltage(case), ref, pv, pq, devices=[dev])
    assert out.converged and out.iterations <= 12  # pre-solve + full NR
    x = out.device_states[0]
    assert x[0] > 0
    assert dev.mismatch_rows(out.V, x)[0] == pytest.approx(0.0, abs=1e-10)
    Y = Ybus + dev.ybus_delta(x)
    mis = out.V * np.conj(Y @ out.V) - make_sbus(case)
    assert np.max(np.abs(mis[np.r_[pv, pq]].real)) < 1e-10


def test_limit_states_hook_is_applied():
    case = case14()
    ref, pv, pq = bus_types(case)
    dev = PowerControlledReactance(case.n_bus, 3, 8, 0.10, x_init=0.5)
    calls = []
    dev.limit_states = lambda x: (calls.append(x.copy()), np.clip(x, 0.05, 5.0))[1]
    out = newton_raphson(make_ybus(case)[0], make_sbus(case), initial_voltage(case), ref, pv, pq,
                         devices=[dev])
    assert out.converged and calls
    assert 0.05 <= out.device_states[0][0] <= 5.0
