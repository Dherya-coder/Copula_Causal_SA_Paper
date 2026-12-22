"""Estimation of PoC from observational data (Section 4.3).

Pipeline
--------
1. Conditional CDFs  F_{Y | X=x, C=c}(y) = P(Y < y | X = x, C = c)  are estimated
   by a logistic regression of 1{Y < y} on (X, C1, C2)  (scikit-learn).
2. Under conditional exogeneity (Assumption 7) these give the marginals of the
   potential outcomes (Proposition 21), which are plugged into the closed-form
   Gaussian-copula expressions of :mod:`copula_poc.poc` and
   :mod:`copula_poc.evidence`.
3. Population-level PoC average the conditional PoC over the sample
   covariates C_i (Eq. 53).
4. Uncertainty: nonparametric bootstrap (resampling country-years), percentile
   95% confidence intervals.

Design note
-----------
The bootstrap resamples and the fitted CDF models are drawn **once** and then
reused for every value of the sensitivity parameter (common random numbers).
The resulting curves rho -> PoC_b(rho) are exact deterministic functions for
each replicate b, which makes the confidence bands smooth and allows solving
for rho by root-finding (Question 4 of Section 4.4.2) instead of a noisy
bisection on re-sampled estimates.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import evidence as ev
from . import poc

FEATURES = ["X", "C1", "C2"]


# --------------------------------------------------------------------------- #
# Conditional CDF model                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class LogisticCDF:
    """Logistic-regression model for F_{Y|X,C}(y) = P(Y < y | X, C).

    Defaults (unstandardised features, scikit-learn's default L2 penalty
    C = 1) replicate the estimator used for the results in the paper.
    """

    max_iter: int = 200
    standardize: bool = False
    n_convergence_warnings: int = field(default=0, init=False)

    def _make(self):
        clf = LogisticRegression(max_iter=self.max_iter)
        return make_pipeline(StandardScaler(), clf) if self.standardize else clf

    def fit_predict(self, train: pd.DataFrame, y: float, query: np.ndarray) -> np.ndarray:
        """Fit on ``train`` for threshold ``y`` and return P(Y < y | query rows)."""
        target = (train["Y"].to_numpy() < y).astype(int)
        if target.min() == target.max():  # degenerate resample: empirical probability
            return np.full(len(query), float(target[0]))
        model = self._make()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train[FEATURES].to_numpy(), target)
        self.n_convergence_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        return model.predict_proba(query)[:, 1]


def _with_treatment(C: np.ndarray, x: float) -> np.ndarray:
    return np.column_stack([np.full(len(C), x), C])


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) array of resampling indices."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def summarize(draws: np.ndarray, alpha: float = 0.05) -> Dict[str, np.ndarray]:
    """Mean and percentile CI over the bootstrap axis (axis 0)."""
    return {
        "mean": np.mean(draws, axis=0),
        "lower": np.percentile(draws, 100 * alpha / 2, axis=0),
        "upper": np.percentile(draws, 100 * (1 - alpha / 2), axis=0),
    }


# --------------------------------------------------------------------------- #
# ATE (Section 4.4.1)                                                         #
# --------------------------------------------------------------------------- #
def ate_bootstrap(df: pd.DataFrame, x_from: float, x_to: float, idx: np.ndarray) -> np.ndarray:
    """Bootstrap draws of ATE = E[Y_{x_to}] - E[Y_{x_from}] from a linear outcome model."""
    out = np.empty(len(idx))
    for b, ix in enumerate(idx):
        d = df.iloc[ix]
        C = d[["C1", "C2"]].to_numpy()
        m = LinearRegression().fit(d[FEATURES].to_numpy(), d["Y"].to_numpy())
        out[b] = np.mean(m.predict(_with_treatment(C, x_to)) - m.predict(_with_treatment(C, x_from)))
    return out


# --------------------------------------------------------------------------- #
# PNS, PN, PS (Section 4.4.2)                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class PoCBootstrap:
    """Bootstrap replicates of the counterfactual CDFs for PNS / PN / PS.

    ``F0[b, i] = F_{Y_{x0} | C=C_i}(y)`` and ``F1[b, i] = F_{Y_{x1} | C=C_i}(y)``
    for bootstrap replicate b and unit i of that replicate.
    """

    F0: np.ndarray
    F1: np.ndarray
    y: float
    x0: float
    x1: float

    @classmethod
    def fit(
        cls, df: pd.DataFrame, y: float, x0: float, x1: float, idx: np.ndarray, cdf: LogisticCDF
    ) -> "PoCBootstrap":
        F0 = np.empty(idx.shape)
        F1 = np.empty(idx.shape)
        for b, ix in enumerate(idx):
            d = df.iloc[ix]
            C = d[["C1", "C2"]].to_numpy()
            both = cdf.fit_predict(d, y, np.vstack([_with_treatment(C, x0), _with_treatment(C, x1)]))
            F0[b], F1[b] = both[: len(ix)], both[len(ix):]
        return cls(F0, F1, y, x0, x1)

    # population-level PoC for each replicate, shape (B,) -------------------
    def pns(self, rho: float) -> np.ndarray:
        return poc.pns_gaussian(self.F1, self.F0, rho).mean(axis=1)

    def pn(self, rho: float) -> np.ndarray:
        return poc.pn_gaussian(self.F1, self.F0, rho).mean(axis=1)

    def ps(self, rho: float) -> np.ndarray:
        return poc.ps_gaussian(self.F1, self.F0, rho).mean(axis=1)

    def measure(self, name: str):
        return {"PNS": self.pns, "PN": self.pn, "PS": self.ps}[name]

    def curves(self, rhos: np.ndarray, alpha: float = 0.05) -> Dict[str, Dict[str, np.ndarray]]:
        """Mean and CI of PNS/PN/PS over a grid of rho."""
        out = {}
        for name in ("PNS", "PN", "PS"):
            draws = np.column_stack([self.measure(name)(r) for r in rhos])  # (B, n_rho)
            out[name] = summarize(draws, alpha)
        return out

    def frechet(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Bootstrap draws of the Frechet-Hoeffding lower / upper bounds (Eq. 56)."""
        res = {}
        for name, fn in (
            ("PNS", poc.pns_frechet_bounds),
            ("PN", poc.pn_frechet_bounds),
            ("PS", poc.ps_frechet_bounds),
        ):
            lb, ub = fn(self.F1, self.F0)
            res[name] = (np.clip(lb, 0, 1).mean(axis=1), np.clip(ub, 0, 1).mean(axis=1))
        return res

    def solve_rho(self, name: str, target: float, stat: str = "mean", alpha: float = 0.05) -> float:
        """Value of rho at which the bootstrap ``stat`` of ``name`` equals ``target``.

        ``stat`` is "mean", "lower" (alpha/2 percentile) or "upper". Returns NaN
        if the target is not attained on (-1, 1).
        """
        q = {"lower": 100 * alpha / 2, "upper": 100 * (1 - alpha / 2)}
        fn = self.measure(name)

        def g(r):
            d = fn(r)
            v = np.mean(d) if stat == "mean" else np.percentile(d, q[stat])
            return v - target

        lo, hi = -0.999999, 0.999999
        if np.sign(g(lo)) == np.sign(g(hi)):
            return float("nan")
        return brentq(g, lo, hi, xtol=1e-6)


# --------------------------------------------------------------------------- #
# PNS with evidence (Section 4.4.3)                                           #
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceBootstrap:
    """Bootstrap replicates for PNS(y; y', x', c) at a single covariate value c.

    ``evidence_on`` is "x0" (evidence X = x0, the lower treatment level; Sec. 3.4)
    or "x1" (evidence X = x1, the higher level; Sec. 3.5). The arrays hold

    * x0-evidence:  F_in = F_{Y | X=x1, c}(y),  F_obs = F_{Y | X=x0, c}(y')
    * x1-evidence:  F_in = F_{Y | X=x0, c}(y),  F_obs = F_{Y | X=x1, c}(y')

    plus ``F_y_x0``, ``F_y_x1`` (both at threshold y) for the monotonicity-based
    identification of Kawakami et al. (2024).
    """

    evidence_on: str
    F_in: np.ndarray
    F_obs: np.ndarray
    F_y_x0: np.ndarray
    F_y_x1: np.ndarray
    y: float
    y_obs: float

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        evidence_on: str,
        y: float,
        y_obs: float,
        x0: float,
        x1: float,
        c: Tuple[float, float],
        idx: np.ndarray,
        cdf: LogisticCDF,
    ) -> "EvidenceBootstrap":
        if evidence_on not in ("x0", "x1"):
            raise ValueError("evidence_on must be 'x0' or 'x1'")
        x_obs = x0 if evidence_on == "x0" else x1
        q_y = np.array([[x0, *c], [x1, *c]])
        q_obs = np.array([[x_obs, *c]])
        Fy = np.empty((len(idx), 2))
        Fobs = np.empty(len(idx))
        for b, ix in enumerate(idx):
            d = df.iloc[ix]
            Fy[b] = cdf.fit_predict(d, y, q_y)
            Fobs[b] = cdf.fit_predict(d, y_obs, q_obs)[0]
        F_in = Fy[:, 1] if evidence_on == "x0" else Fy[:, 0]
        return cls(evidence_on, F_in, Fobs, Fy[:, 0], Fy[:, 1], y, y_obs)

    @property
    def admissible(self) -> bool:
        """Consistency: x0-evidence needs y > y'; x1-evidence needs y' >= y."""
        return self.y > self.y_obs if self.evidence_on == "x0" else self.y_obs >= self.y

    def pns(self, rho: float) -> np.ndarray:
        if self.evidence_on == "x0":
            return ev.pns_evidence_x0(self.F_in, self.F_obs, rho, self.admissible)
        return ev.pns_evidence_x1(self.F_in, self.F_obs, rho, self.admissible)

    def thresholds(self) -> np.ndarray:
        if self.evidence_on == "x0":
            return ev.threshold_x0(self.F_in, self.F_obs)
        return ev.threshold_x1(self.F_in, self.F_obs)

    def curve(self, rhos: np.ndarray, alpha: float = 0.05) -> Dict[str, np.ndarray]:
        return summarize(np.column_stack([self.pns(r) for r in rhos]), alpha)

    def monotone_identified(self) -> np.ndarray:
        """PNS with evidence identified under monotonicity (Kawakami et al., 2024).

        With rank variable U = F_{Y_{x'}}(y'), Y_{x0} < y <= Y_{x1} holds iff
        F_{Y_{x1}}(y) <= U < F_{Y_{x0}}(y); the estimate is the indicator of this event.
        The non-strict inequality matters: when a resample has no outcome between y and
        y', the fitted CDFs at y and y' coincide, and that tie belongs to the event.
        """
        if not self.admissible:
            return np.zeros_like(self.F_obs)
        tol = 1e-12
        return ((self.F_y_x1 <= self.F_obs + tol) & (self.F_obs < self.F_y_x0 - tol)).astype(float)
