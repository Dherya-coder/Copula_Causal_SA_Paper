"""Smoke tests of the estimation pipeline on simulated data with known truth."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from copula_poc import poc
from copula_poc.estimation import LogisticCDF, PoCBootstrap, ate_bootstrap, bootstrap_indices


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(0)
    n = 3000
    C1, C2 = rng.normal(size=n), rng.normal(size=n)
    X = rng.normal(size=n)
    # logistic error => P(Y < y | X, C) is exactly logistic in (X, C)
    Y = 2.0 * X + C1 - 0.5 * C2 + rng.logistic(size=n)
    return pd.DataFrame({"X": X, "Y": Y, "C1": C1, "C2": C2})


def test_ate_recovers_slope(sim):
    draws = ate_bootstrap(sim, 0.0, 1.0, bootstrap_indices(len(sim), 20, 1))
    assert draws.mean() == pytest.approx(2.0, abs=0.15)


def test_poc_bootstrap_shapes_and_truth(sim):
    idx = bootstrap_indices(len(sim), 10, 2)
    bs = PoCBootstrap.fit(sim, 0.0, 0.0, 1.0, idx, LogisticCDF(max_iter=500))
    assert bs.F0.shape == bs.F1.shape == idx.shape
    # true conditional CDFs at the resampled covariates
    eta = sim["C1"].to_numpy() - 0.5 * sim["C2"].to_numpy()
    F0_true = 1 / (1 + np.exp(eta))
    F1_true = 1 / (1 + np.exp(2.0 + eta))
    truth = poc.pns_gaussian(F1_true, F0_true, 0.3).mean()
    assert bs.pns(0.3).mean() == pytest.approx(truth, abs=0.02)
    # monotone in rho for every replicate
    assert np.all(bs.pns(-0.5) > bs.pns(0.5))
    # Frechet bounds bracket the copula curve
    lb, ub = bs.frechet()["PNS"]
    assert np.all(lb <= bs.pns(0.0) + 1e-12) and np.all(bs.pns(0.0) <= ub + 1e-12)


def test_solve_rho(sim):
    bs = PoCBootstrap.fit(sim, 0.0, 0.0, 1.0, bootstrap_indices(len(sim), 10, 3), LogisticCDF(max_iter=500))
    target = float(np.mean(bs.pns(0.25)))
    assert bs.solve_rho("PNS", target, "mean") == pytest.approx(0.25, abs=1e-4)
