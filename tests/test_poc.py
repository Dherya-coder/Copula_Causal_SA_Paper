import numpy as np
import pytest

from copula_poc import poc
from copula_poc.distributions import Pareto

# Running example of Sections 3.1-3.3: Y1 ~ Pareto(5, 9), Y0 ~ Pareto(5, 6), y = 10
F1 = float(Pareto(5, 9).cdf(10.0))
F0 = float(Pareto(5, 6).cdf(10.0))


@pytest.mark.parametrize("rho", [-0.95, -0.5, 0.0, 0.3, 0.9])
def test_pns_closed_form_equals_eq15(rho):
    assert poc.pns_gaussian(F1, F0, rho) == pytest.approx(poc.pns_gaussian_eq15(F1, F0, rho), abs=1e-8)


def test_pns_independence():
    # rho = 0: PNS = F0 (1 - F1)
    assert poc.pns_gaussian(F1, F0, 0.0) == pytest.approx(F0 * (1 - F1), abs=1e-12)


@pytest.mark.parametrize("fn", [poc.pns_gaussian, poc.pn_gaussian, poc.ps_gaussian])
def test_strictly_decreasing_in_rho(fn):  # Theorems 7(i), 11(i), 14(i)
    # strict decrease is numerically visible away from the end points ...
    assert np.all(np.diff(fn(F1, F0, np.linspace(-0.9, 0.9, 181))) < 0)
    # ... and near +-1 the curve is flat to machine precision but never increases
    assert np.all(np.diff(fn(F1, F0, np.linspace(-0.999, 0.999, 999))) <= 1e-14)


@pytest.mark.parametrize(
    "fn,bounds",
    [(poc.pns_gaussian, poc.pns_frechet_bounds), (poc.pn_gaussian, poc.pn_frechet_bounds),
     (poc.ps_gaussian, poc.ps_frechet_bounds)],
)
def test_limits_equal_frechet_bounds(fn, bounds):  # Theorems 7(ii), 11(ii), 14(ii)
    lb, ub = bounds(F1, F0)
    assert fn(F1, F0, 1.0) == pytest.approx(lb, abs=1e-12)
    assert fn(F1, F0, -1.0) == pytest.approx(ub, abs=1e-12)
    assert fn(F1, F0, 0.99999) == pytest.approx(lb, abs=2e-3)
    assert fn(F1, F0, -0.99999) == pytest.approx(ub, abs=2e-3)


def test_paper_numbers_section3():
    # Section 3.1: Frechet bounds [0.513, 0.590]; rho >= 0: [0.513, 0.545]
    np.testing.assert_allclose(poc.pns_frechet_bounds(F1, F0), (0.513, 0.590), atol=5e-4)
    np.testing.assert_allclose(poc.bounds_given_rho_range(poc.pns_gaussian, F1, F0, 0, 1), (0.513, 0.545), atol=5e-4)
    # Section 3.2: PN [0.868, 1.000]; rho1 >= 0: [0.868, 0.922]
    np.testing.assert_allclose(poc.pn_frechet_bounds(F1, F0), (0.868, 1.000), atol=5e-4)
    np.testing.assert_allclose(poc.bounds_given_rho_range(poc.pn_gaussian, F1, F0, 0, 1), (0.868, 0.922), atol=5e-4)
    # Section 3.3: PS [0.556, 0.640]; rho0 >= 0: [0.556, 0.590]
    np.testing.assert_allclose(poc.ps_frechet_bounds(F1, F0), (0.556, 0.640), atol=5e-4)
    np.testing.assert_allclose(poc.bounds_given_rho_range(poc.ps_gaussian, F1, F0, 0, 1), (0.556, 0.590), atol=5e-4)
    # ATE = 3.75
    assert Pareto(5, 9).mean() - Pareto(5, 6).mean() == pytest.approx(3.75)


def test_vectorised_over_units_and_saturated_cdfs():
    F1v = np.array([0.0, 0.2, 0.7, 1.0])
    F0v = np.array([0.5, 0.6, 0.9, 1.0])
    out = poc.pns_gaussian(F1v, F0v, 0.3)
    assert out.shape == (4,)
    assert np.all((out >= 0) & (out <= 1))
    assert out[-1] == pytest.approx(0.0)  # F1 = 1 => Y1 < y a.s. => PNS = 0
