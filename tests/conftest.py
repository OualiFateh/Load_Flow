import copy
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(scope="session")
def pp_case14():
    pp = pytest.importorskip("pandapower")
    import pandapower.networks as pn
    net = pn.case14()
    pp.runpp(net, tolerance_mva=1e-12, numba=False)
    return net


@pytest.fixture
def ppc14(pp_case14):
    """IEEE 14-bus internal ppc (0-based, pandapower bus order = IEEE order)."""
    return copy.deepcopy(pp_case14._ppc)
