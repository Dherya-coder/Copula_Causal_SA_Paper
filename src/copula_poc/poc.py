"""Probabilities of causation (PNS, PN, PS) for a continuous outcome.

Notation (Section 3 of the paper). For a threshold y and a covariate value c,

    F1 = F_{Y1 | ., C=c}(y)   and   F0 = F_{Y0 | ., C=c}(y)

are the (conditional) marginal CDFs of the two potential outcomes evaluated at
y. The conditioning set "." is empty for PNS, {X = 1} for PN and {X = 0} for PS;
under conditional exogeneity (Assumption 7, Proposition 21) all of them equal
the observational CDFs F_{Y | X=x, C=c}(y).

Every function is vectorised over F1, F0 and rho.

Paper references
----------------
* Theorem 4  / Corollary 5   : Frechet-Hoeffding bounds and identification of PNS
* Theorem 9  / Corollary 10  : same for PN
* Theorem 12 / Corollary 13  : same for PS
* Eq. (14), (23), (31)       : PNS, PN, PS under a Gaussian copula
* Eq. (15)                   : erf-integral representation of PNS
* Theorem 7, 11, 14          : monotone decrease in rho, limits = Frechet bounds
* Corollary 8, Thm 11(iii), Thm 14(iii) : bounds for a given range of rho
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
from scipy import integrate, special
from scipy.stats import norm

from .copula import gaussian_copula

__all__ = [
    "pns_frechet_bounds",
    "pn_frechet_bounds",
    "ps_frechet_bounds",
    "pns_gaussian",
    "pn_gaussian",
    "ps_gaussian",
    "pns_gaussian_eq15",
    "bounds_given_rho_range",
]

_TINY = 1e-12


# --------------------------------------------------------------------------- #
# Frechet-Hoeffding-type bounds (Theorems 4, 9, 12)                           #
# --------------------------------------------------------------------------- #
def pns_frechet_bounds(F1, F0) -> Tuple[np.ndarray, np.ndarray]:
    """Sharp bounds of Theorem 4:  max{0, F0 - F1} <= PNS <= min{F0, 1 - F1}.

    The lower bound is the identified value under comonotonicity (Corollary 5A),
    the upper bound under countercomonotonicity (Corollary 5B).
    """
    F1, F0 = np.asarray(F1, float), np.asarray(F0, float)
    return np.maximum(0.0, F0 - F1), np.minimum(F0, 1.0 - F1)


def pn_frechet_bounds(F1, F0) -> Tuple[np.ndarray, np.ndarray]:
    """Sharp bounds of Theorem 9 (PN); requires F1 < 1."""
    lb, ub = pns_frechet_bounds(F1, F0)
    den = np.maximum(1.0 - np.asarray(F1, float), _TINY)
    return lb / den, ub / den


def ps_frechet_bounds(F1, F0) -> Tuple[np.ndarray, np.ndarray]:
    """Sharp bounds of Theorem 12 (PS); requires F0 > 0."""
    lb, ub = pns_frechet_bounds(F1, F0)
    den = np.maximum(np.asarray(F0, float), _TINY)
    return lb / den, ub / den


# --------------------------------------------------------------------------- #
# Gaussian-copula sensitivity models (Eqs. 14, 23, 31)                        #
# --------------------------------------------------------------------------- #
def pns_gaussian(F1, F0, rho):
    """PNS_rho = F0 - C_rho(F1, F0)   (Eq. 14).

    ``rho`` may take the limiting values -1 and +1, where the function returns
    the Frechet upper and lower bound respectively (Theorem 7(ii)).
    """
    F1, F0 = np.asarray(F1, float), np.asarray(F0, float)
    return np.clip(F0 - gaussian_copula(F1, F0, rho), 0.0, 1.0)


def pn_gaussian(F1, F0, rho):
    """PN_rho1 = [F0 - C_rho1(F1, F0)] / (1 - F1)   (Eq. 23), with F = F_{.|X=1,C=c}."""
    den = np.maximum(1.0 - np.asarray(F1, float), _TINY)
    return np.clip(pns_gaussian(F1, F0, rho) / den, 0.0, 1.0)


def ps_gaussian(F1, F0, rho):
    """PS_rho0 = [F0 - C_rho0(F1, F0)] / F0   (Eq. 31), with F = F_{.|X=0,C=c}."""
    den = np.maximum(np.asarray(F0, float), _TINY)
    return np.clip(pns_gaussian(F1, F0, rho) / den, 0.0, 1.0)


def pns_gaussian_eq15(F1: float, F0: float, rho: float) -> float:
    """Literal scalar implementation of the erf-integral formula, Eq. (15).

        PNS = 1/4 (1 - erf(Phi^-1(F1)/sqrt2))
              + 1/(2 sqrt(pi)) int_{Phi^-1(F1)/sqrt2}^{inf} exp(-z^2)
                    erf((Phi^-1(F0) - sqrt2 rho z) / sqrt(2(1 - rho^2))) dz

    Used only to cross-validate :func:`pns_gaussian` in the tests.
    """
    if not -1 < rho < 1:
        raise ValueError("rho must lie strictly inside (-1, 1)")
    a = norm.ppf(F0)
    lower = norm.ppf(F1) / np.sqrt(2.0)
    den = np.sqrt(2.0 * (1.0 - rho * rho))

    def integrand(z):
        return np.exp(-z * z) * special.erf((a - np.sqrt(2.0) * rho * z) / den)

    val, _ = integrate.quad(integrand, lower, np.inf, limit=500)
    return 0.25 * (1.0 - special.erf(lower)) + val / (2.0 * np.sqrt(np.pi))


# --------------------------------------------------------------------------- #
# Bounds for a restricted range of the sensitivity parameter                  #
# --------------------------------------------------------------------------- #
def bounds_given_rho_range(
    poc: Callable, F1, F0, rho_lo: float, rho_hi: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Sharp bounds when rho is known to lie in [rho_lo, rho_hi].

    PNS, PN and PS are strictly decreasing in rho (Theorems 7, 11, 14), hence
    (Corollary 8, Theorem 11(iii), Theorem 14(iii))

        [poc(rho_hi), poc(rho_lo)].

    ``poc`` is one of :func:`pns_gaussian`, :func:`pn_gaussian`, :func:`ps_gaussian`.
    """
    if not -1 <= rho_lo <= rho_hi <= 1:
        raise ValueError("need -1 <= rho_lo <= rho_hi <= 1")
    return poc(F1, F0, rho_hi), poc(F1, F0, rho_lo)
