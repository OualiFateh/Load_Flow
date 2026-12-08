"""Cross-validation helpers against pandapower (optional dependency)."""
from __future__ import annotations

import warnings

import numpy as np

from pyfacts.powerflow.idx import BASE_KV


def pandapower_reference(case, tol_mva=1e-10):
    """Convert ``case`` to pandapower, solve it (flat start, NR) and return the net.

    pandapower buses are indexed by the external bus numbers of the case.
    """
    import pandapower as pp
    from pandapower.converter.pypower import from_ppc

    ppc = case.to_ppc()
    # MATPOWER cases may carry baseKV = 0; pandapower needs a voltage level. Any
    # value works since all data are already in p.u. on the system base.
    ppc["bus"][ppc["bus"][:, BASE_KV] == 0, BASE_KV] = 135.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_ppc(ppc, f_hz=60, validate_conversion=False)
        pp.runpp(net, init="flat", tolerance_mva=tol_mva, calculate_voltage_angles=True,
                 trafo_model="pi", enforce_q_lims=False, numba=False)
    return net


def voltage_errors(result, net):
    """Return ``(max |dVm| [pu], max |dVa| [rad])`` between a PFResult and a solved net."""
    vm = net.res_bus.loc[result.case.bus_ids, "vm_pu"].values
    va = net.res_bus.loc[result.case.bus_ids, "va_degree"].values
    return (float(np.max(np.abs(result.vm - vm))),
            float(np.max(np.abs(np.deg2rad(result.va_deg - va)))))
