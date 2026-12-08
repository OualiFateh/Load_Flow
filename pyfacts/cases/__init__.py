"""Benchmark cases. Data files are the original MATPOWER cases (BSD-3 licence)."""
from pathlib import Path

from pyfacts.cases.matpower import Case, from_ppc, load_matpower

DATA_DIR = Path(__file__).parent / "data"


def case14() -> Case:
    """IEEE 14-bus test case (MATPOWER ``case14.m``)."""
    return load_matpower(DATA_DIR / "case14.m")


def case_ieee30() -> Case:
    """IEEE 30-bus test case from the IEEE CDF (MATPOWER ``case_ieee30.m``).

    Note: MATPOWER's ``case30.m`` is a *different* 30-bus system (Alsac & Stott);
    the IEEE one is used here.
    """
    return load_matpower(DATA_DIR / "case_ieee30.m")


__all__ = ["Case", "case14", "case_ieee30", "from_ppc", "load_matpower"]
