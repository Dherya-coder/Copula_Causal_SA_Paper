import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from copula_poc import evidence as ev
from copula_poc.distributions import Pareto


def _eq35_by_quadrature(Y0: Pareto, Y1: Pareto, y: float, y_obs: float, rho: float) -> float:
    """Literal Eq. (35): int_y^inf f^rho_{(Y0,Y1)}(y', z) dz / f_{Y0}(y'), Gaussian-copula density."""
    a0 = norm.ppf(Y0.cdf(y_obs))

    def joint_density(z):
        a1 = norm.ppf(Y1.cdf(z))
        q = (a0**2 - 2 * rho * a0 * a1 + a1**2) / (2 * (1 - rho**2))
        cop = np.exp(-q + (a0**2 + a1**2) / 2) / np.sqrt(1 - rho**2)  # Gaussian copula density
        return cop * Y0.pdf(y_obs) * Y1.pdf(z)

    val, _ = integrate.quad(joint_density, y, np.inf, limit=500)
    return val / Y0.pdf(y_obs)


@pytest.mark.parametrize("rho", [-0.8, -0.2, 0.0, 0.4, 0.85])
def test_closed_form_matches_eq35(rho):
    Y0, Y1 = Pareto(5, 7), Pareto(5, 9)
    F_in, F_obs = float(Y1.cdf(10.0)), float(Y0.cdf(8.0))
    assert ev.pns_evidence_x0(F_in, F_obs, rho) == pytest.approx(_eq35_by_quadrature(Y0, Y1, 10.0, 8.0, rho), abs=1e-6)


def test_consistency_zero():
    assert ev.pns_evidence_x0(0.7, 0.4, 0.3, y_greater_than_yprime=False) == 0
    assert ev.pns_evidence_x1(0.7, 0.4, 0.3, yprime_at_least_y=False) == 0


def test_turning_point_is_extremum():
    F_in, F_obs = float(Pareto(5, 7).cdf(10.0)), float(Pareto(5, 7).cdf(8.0))
    rs = ev.threshold_x0(F_in, F_obs)
    grid = np.linspace(-0.999, 0.999, 20001)
    vals = ev.pns_evidence_x0(F_in, F_obs, grid)
    assert grid[np.argmax(vals)] == pytest.approx(rs, abs=2e-4)


# (shape0, scale0, shape1, scale1) -> (case, bounds, bounds | rho >= 0) as reported in the paper
X0_CASES = [
    ((5, 7, 5, 7), "i", (0, 0.168), (0, 0.168)),
    ((5, 7, 5, 9), "ii", (0.590, 1), (0.590, 1)),
    ((5, 6, 5, 9), "iii", (0, 1), (0.590, 1)),
    ((2, 7, 2, 6), "iv", (0, 1), (0, 0.360)),
]
X1_CASES = [
    ((5, 6, 5, 8), "i", (0.712, 1), (0.712, 1)),
    ((1, 6, 1, 4), "ii", (0, 0.266), (0, 0.250)),
    ((5, 7, 5, 6), "iii", (0, 1), (0, 0.487)),
    ((5, 7, 5, 9), "iv", (0, 1), (0.487, 1)),
]


@pytest.mark.parametrize("par,case,b_all,b_pos", X0_CASES)
def test_paper_figures_2_to_5(par, case, b_all, b_pos):
    Y0, Y1 = Pareto(par[0], par[1]), Pareto(par[2], par[3])
    F_in, F_obs = float(Y1.cdf(10.0)), float(Y0.cdf(8.0))
    pat = ev.classify_x0(F_in, F_obs)
    f = lambda r: ev.pns_evidence_x0(F_in, F_obs, r)  # noqa: E731
    assert pat.case == case
    np.testing.assert_allclose(ev.evidence_bounds(f, pat.rho_star), b_all, atol=5e-4)
    np.testing.assert_allclose(ev.evidence_bounds(f, pat.rho_star, 0, 1), b_pos, atol=5e-4)


@pytest.mark.parametrize("par,case,b_all,b_pos", X1_CASES)
def test_paper_figures_10_to_13(par, case, b_all, b_pos):
    Y0, Y1 = Pareto(par[0], par[1]), Pareto(par[2], par[3])
    F_in, F_obs = float(Y0.cdf(8.0)), float(Y1.cdf(10.0))
    pat = ev.classify_x1(F_in, F_obs)
    f = lambda r: ev.pns_evidence_x1(F_in, F_obs, r)  # noqa: E731
    assert pat.case == case
    np.testing.assert_allclose(ev.evidence_bounds(f, pat.rho_star), b_all, atol=5e-4)
    np.testing.assert_allclose(ev.evidence_bounds(f, pat.rho_star, 0, 1), b_pos, atol=5e-4)


def test_constant_case_v():
    assert ev.classify_x0(0.5, 0.5).case == "v"
    np.testing.assert_allclose(ev.pns_evidence_x0(0.5, 0.5, np.linspace(-0.9, 0.9, 7)), 0.5)
