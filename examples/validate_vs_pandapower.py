"""Print the maximum deviation between PyFACTS-Opt and pandapower on IEEE 14 / 30.

    python examples/validate_vs_pandapower.py
"""
import time

from pyfacts.cases import case14, case_ieee30
from pyfacts.powerflow import runpf
from pyfacts.validation import pandapower_reference, voltage_errors

print(f"{'case':<12}{'method':<7}{'iter':>5}{'max|dVm| pu':>14}{'max|dVa| rad':>14}{'Ploss MW':>11}{'time ms':>9}")
for make in (case14, case_ieee30):
    case = make()
    net = pandapower_reference(case)
    for method in ("nr", "fdxb", "fdbx"):
        t0 = time.perf_counter()
        res = runpf(case, method=method)
        dt = (time.perf_counter() - t0) * 1e3
        dvm, dva = voltage_errors(res, net)
        print(f"{case.name:<12}{method:<7}{res.iterations:>5}{dvm:>14.1e}{dva:>14.1e}"
              f"{res.p_loss_total:>11.4f}{dt:>9.2f}")
