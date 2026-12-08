# PyFACTS-Opt

Modelling, contingency analysis and techno-economic optimisation of series FACTS
devices (TCSC / SSSC) in meshed transmission grids.

| Module | Package | Status |
|---|---|---|
| 1. Power-flow engine (NR polar, FDLF, FACTS hooks) | `pyfacts.powerflow` | **v0.1** |
| 2. N-1 contingency, PI_P, L-index / P-V, congestion | `pyfacts.contingency` | planned |
| 3. NSGA-II / PSO TCSC placement & sizing | `pyfacts.optim` | planned |
| 4. Visualisation & dashboard | `pyfacts.viz` | planned |

## Install

```bash
pip install -e ".[dev]"   # numpy, scipy (+ pytest, pandapower for validation)
```

## Quick start

```python
from pyfacts.cases import case14, case_ieee30
from pyfacts.powerflow import runpf

res = runpf(case14(), method="nr")        # "nr", "fdxb" or "fdbx"
print(res.converged, res.iterations, res.p_loss_total)   # True 4 13.393...
print(res.vm, res.va_deg)                 # |V| [pu], angle [deg], internal bus order
print(res.s_from)                         # complex branch flows [MVA]
```

## Module 1: power-flow engine

* `make_ybus` builds sparse `Ybus`, `Yf`, `Yt` with the MATPOWER pi model
  (line charging, off-nominal taps, phase shifters, bus shunts).
* `newton_raphson`: full NR in polar coordinates, vectorised sparse Jacobian
  (`dSbus_dV`), unknowns `[θ(pv+pq), |V|(pq)]`, mismatches `[P(pv+pq), Q(pq)]`.
* `fast_decoupled`: Stott-Alsac FDLF, XB and BX variants (`make_b` as in MATPOWER),
  with LU factors of B' and B'' computed once.
* FACTS hooks (`pyfacts/powerflow/devices.py`): a device can modify `Ybus`
  (fixed reactance model), add injections (Power Injection Model) or add its own
  state variables and control equations, which border the NR Jacobian
  (e.g. `X_TCSC` holding a target `P_km`).
* Cases: original MATPOWER files `case14.m` and `case_ieee30.m`
  (`pyfacts.cases.load_matpower` reads any MATPOWER v2 `.m` file).

### Validation against pandapower (flat start, tolerance 1e-10 pu)

```
python examples/validate_vs_pandapower.py
```

| case | method | iter | max abs dVm (pu) | max abs dVa (rad) | P loss (MW) |
|---|---|---|---|---|---|
| IEEE 14 | NR | 4 | 4.4e-16 | 5.0e-16 | 13.3933 |
| IEEE 14 | FDLF XB | 10 | 1.0e-12 | 3.5e-12 | 13.3933 |
| IEEE 14 | FDLF BX | 13 | 2.8e-12 | 2.6e-12 | 13.3933 |
| IEEE 30 | NR | 4 | 1.2e-15 | 3.1e-16 | 17.5569 |
| IEEE 30 | FDLF XB | 10 | 4.3e-12 | 7.4e-12 | 17.5569 |
| IEEE 30 | FDLF BX | 11 | 6.4e-12 | 4.0e-12 | 17.5569 |

The test suite (`pytest`) asserts < 1e-6 pu on bus voltages, generator outputs,
total losses and every branch flow, plus a finite-difference check of the
Jacobian and tests of the device hooks.

### Current assumptions / limitations

* Generator reactive limits are not enforced (no PV→PQ switching) yet.
* One reference bus; distributed slack is not supported.
* Reactive output of a bus is split equally between its generators.
* FACTS devices are supported by the NR solver only (FDLF raises).
* "IEEE 30-bus" is MATPOWER `case_ieee30` (IEEE CDF data), not `case30`
  (the Alsac & Stott variant).

Case data © MATPOWER (BSD-3-Clause).
