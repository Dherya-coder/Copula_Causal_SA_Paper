import numpy as np
import pytest
from scipy.stats import multivariate_normal

from copula_poc.copula import bvn_cdf, gaussian_copula, gaussian_copula_lemma6


@pytest.mark.parametrize("seed", range(5))
def test_bvn_cdf_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        h, k = rng.normal(0, 2, 2)
        r = rng.uniform(-0.99, 0.99)
        ref = multivariate_normal(cov=[[1, r], [r, 1]]).cdf([h, k])
        assert bvn_cdf(h, k, r) == pytest.approx(ref, abs=1e-7)


def test_bvn_cdf_known_values():
    # Sheppard's formula: P(Z1<=0, Z2<=0) = 1/4 + arcsin(rho)/(2 pi)
    for r in (-0.9, -0.3, 0.0, 0.5, 0.95):
        assert bvn_cdf(0.0, 0.0, r) == pytest.approx(0.25 + np.arcsin(r) / (2 * np.pi), abs=1e-12)
    assert bvn_cdf(np.inf, 0.3, 0.4) == pytest.approx(0.6179114222, abs=1e-9)
    assert bvn_cdf(-np.inf, 0.3, 0.4) == 0.0


@pytest.mark.parametrize("u,v,rho", [(0.3, 0.7, 0.4), (0.9, 0.2, -0.8), (0.5, 0.5, 0.95), (0.05, 0.6, -0.2)])
def test_lemma6_integral_representation(u, v, rho):
    assert gaussian_copula(u, v, rho) == pytest.approx(gaussian_copula_lemma6(u, v, rho), abs=1e-8)


def test_copula_boundary_conditions():
    u = np.linspace(0, 1, 11)
    for r in (-0.7, 0.0, 0.7):
        np.testing.assert_allclose(gaussian_copula(u, 1.0, r), u, atol=1e-12)
        np.testing.assert_allclose(gaussian_copula(u, 0.0, r), 0.0, atol=1e-12)
    # independence copula
    assert gaussian_copula(0.3, 0.6, 0.0) == pytest.approx(0.18, abs=1e-12)


def test_copula_converges_to_frechet_bounds():
    u, v = 0.35, 0.8
    assert gaussian_copula(u, v, 0.99999) == pytest.approx(min(u, v), abs=1e-3)
    assert gaussian_copula(u, v, -0.99999) == pytest.approx(max(0.0, u + v - 1), abs=1e-3)
    assert gaussian_copula(u, v, 1.0) == min(u, v)
    assert gaussian_copula(u, v, -1.0) == max(0.0, u + v - 1)
