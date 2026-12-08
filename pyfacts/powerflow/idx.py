"""Column indices of the MATPOWER case format (version 2), 0-based.

Keeping the MATPOWER layout lets cases be exchanged with MATPOWER, PYPOWER
and pandapower (``from_ppc``) without any translation layer.
"""

# bus types
PQ, PV, REF, NONE = 1, 2, 3, 4

# bus columns
BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, VA, BASE_KV, ZONE, VMAX, VMIN = range(13)

# gen columns
GEN_BUS, PG, QG, QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX, PMIN = range(10)

# branch columns
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, TAP, SHIFT, BR_STATUS, ANGMIN, ANGMAX = range(13)
