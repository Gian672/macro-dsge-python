"""Benchmarks: the numerical solutions must match the hand-derived results."""
import numpy as np
import pytest

from dsge import nk_spread, rbc, soe_copper
from dsge.solver import BlanchardKahnError


def test_rbc_matrix_and_saddle_path():
    M = rbc.transition_matrix(rbc.RBCParams())
    np.testing.assert_allclose(M, [[0.979, 0, 0], [0.1621, 1.0290, -0.1371], [0.0495, -0.0120, 0.9783]], atol=1e-4)
    sol = rbc.solve()
    np.testing.assert_allclose(np.sort(sol.eigenvalues.real), [0.9558, 0.9790, 1.0515], atol=1e-4)
    np.testing.assert_allclose(sol.F, [[0.5115, 0.5343]], atol=1e-4)
    np.testing.assert_allclose(sol.P, [[0.979, 0], [0.0920, 0.9558]], atol=1e-4)
    # capital-block roots come in pairs {lambda, 1/(beta*lambda)}
    assert sol.eigenvalues[0].real * sol.eigenvalues[2].real == pytest.approx(1 / 0.995, rel=1e-8)


def test_soe_resource_movement():
    st = soe_copper.static_block(soe_copper.SOEParams())
    np.testing.assert_allclose(st["nY"], [1.2, -0.45, -0.75])
    np.testing.assert_allclose(st["nX"], [-1.8, 2.55, -0.75])
    np.testing.assert_allclose(st["y"], [1.8, -0.30, -0.50])
    np.testing.assert_allclose(st["x"], [-1.2, 1.70, -0.50])
    sol = soe_copper.solve()
    np.testing.assert_allclose(sol.F, [[0.189, 0.047, 0.020]], atol=1e-3)
    assert sol.P[2, 2] == pytest.approx(0.975, abs=5e-4)
    cu = soe_copper.irf(shock="copper", size=10.0)
    assert cu["nX"][0] == pytest.approx(25.1, abs=0.1)
    assert cu["y"][0] == pytest.approx(-3.2, abs=0.1)
    assert cu["ca"][0] == pytest.approx(2.3, abs=0.05)
    tf = soe_copper.irf(shock="tfp", size=1.0)
    assert tf["gdp_real"][0] == pytest.approx(1.1, abs=0.05)
    assert tf["ca"][0] == pytest.approx(0.9, abs=0.05)


def test_nk_spread_shock():
    sol = nk_spread.solve()
    np.testing.assert_allclose(sol.F.ravel(), [-0.592026, -1.444657], atol=1e-6)
    np.testing.assert_allclose(np.abs(sol.eigenvalues), [0.9, 1.231, 1.231], atol=1e-3)
    r = nk_spread.irf()
    np.testing.assert_allclose([r[k][0] for k in ("x", "pi", "i", "r", "rb")],
                               [-0.148, -0.361, -0.560, -0.235, 0.015], atol=1e-3)


def test_taylor_principle_violation_is_indeterminate():
    p = nk_spread.NKParams(phi_pi=0.8)
    assert nk_spread.determinacy_condition(p) < 0
    with pytest.raises(BlanchardKahnError):
        nk_spread.solve(p)
