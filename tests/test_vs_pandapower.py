"""Cross-validation against pandapower (requires ``pip install pandapower``)."""
import numpy as np
import pytest

from pyfacts.cases import case14, case_ieee30
from pyfacts.powerflow import runpf

pp = pytest.importorskip("pandapower")
from pyfacts.validation import pandapower_reference, voltage_errors  # noqa: E402

TOL = 1e-6  # p.u. (and rad for angles): requirement of the project
CASES = {"case14": case14, "case_ieee30": case_ieee30}


@pytest.fixture(scope="module", params=list(CASES))
def solved(request):
    case = CASES[request.param]()
    return case, pandapower_reference(case)


@pytest.mark.parametrize("method", ["nr", "fdxb", "fdbx"])
def test_bus_voltages(solved, method):
    case, net = solved
    res = runpf(case, method=method)
    assert res.converged
    dvm, dva = voltage_errors(res, net)
    assert dvm < TOL, f"max |dVm| = {dvm:.2e} pu"
    assert dva < TOL, f"max |dVa| = {dva:.2e} rad"


def test_generators_and_losses(solved):
    case, net = solved
    res = runpf(case)
    base = case.base_mva
    assert abs(res.p_gen[0] - net.res_ext_grid.p_mw.iloc[0]) / base < TOL
    assert abs(res.q_gen[0] - net.res_ext_grid.q_mvar.iloc[0]) / base < TOL
    q_pp = net.res_gen.q_mvar.values
    assert np.max(np.abs(res.q_gen[1:] - q_pp)) / base < TOL
    p_loss_pp = net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()
    assert abs(res.p_loss_total - p_loss_pp) / base < TOL


def test_branch_flows(solved):
    case, net = solved
    res = runpf(case)
    lookup = {}
    for i, r in net.res_line.iterrows():
        fb, tb = net.line.from_bus.at[i], net.line.to_bus.at[i]
        lookup[(fb, tb)] = (r.p_from_mw, r.q_from_mvar)
    for i, r in net.res_trafo.iterrows():
        hv, lv = net.trafo.hv_bus.at[i], net.trafo.lv_bus.at[i]
        lookup[(hv, lv)] = (r.p_hv_mw, r.q_hv_mvar)
        lookup.setdefault((lv, hv), (r.p_lv_mw, r.q_lv_mvar))  # from-bus on the LV side
    # from_ppc indexes pandapower buses by the external MATPOWER bus numbers
    assert list(net.bus.index) == list(case.bus_ids)
    ids = case.bus_ids
    if "impedance" in net:  # zero-resistance tap-1 branches become impedance elements
        for i, r in net.res_impedance.iterrows():
            fb, tb = net.impedance.from_bus.at[i], net.impedance.to_bus.at[i]
            lookup[(fb, tb)] = (r.p_from_mw, r.q_from_mvar)
    checked = 0
    for k in range(case.n_branch):
        f, t = case.branch[k, 0].astype(int), case.branch[k, 1].astype(int)
        key = (ids[f], ids[t])
        if key in lookup:
            p, q = lookup[key]
            assert abs(res.s_from[k].real - p) / case.base_mva < TOL
            assert abs(res.s_from[k].imag - q) / case.base_mva < TOL
            checked += 1
    assert checked == case.n_branch
