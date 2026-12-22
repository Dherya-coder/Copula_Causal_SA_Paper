"""Bivariate Gaussian copula (Definition 3 and Lemma 6 of the paper).

The production implementation evaluates the bivariate standard normal CDF in
closed form through Owen's T function, which is exact to machine precision and
fully vectorised. ``gaussian_copula_lemma6`` is a literal transcription of the
one-dimensional integral representation in Lemma 6 (Eq. 12); it is slower and
is kept as an independent reference implementation for the test-suite.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, special
from scipy.stats import norm

__all__ = [
    "bvn_cdf",
    "gaussian_copula",
    "gaussian_copula_lemma6",
    "frechet_upper",
    "frechet_lower",
]

_EPS = 1e-300


def bvn_cdf(h, k, rho):
    """Bivariate standard normal CDF  P(Z1 <= h, Z2 <= k)  with corr(Z1, Z2) = rho.

    Uses Owen's (1956) identity

        Phi2(h, k; rho) = 1/2 Phi(h) + 1/2 Phi(k) - T(h, a_h) - T(k, a_k) - beta,

    with a_h = (k - rho h) / (h sqrt(1 - rho^2)), a_k = (h - rho k) / (k sqrt(1 - rho^2))
    and beta = 1/2 if h k < 0 (or h k = 0 and h + k < 0), else 0.

    Parameters broadcast against each other. ``rho`` must lie in (-1, 1);
    infinite ``h`` / ``k`` are supported.
    """
    h, k, rho = np.broadcast_arrays(
        np.asarray(h, float), np.asarray(k, float), np.asarray(rho, float)
    )
    if np.any(np.abs(rho) >= 1):
        raise ValueError("rho must lie strictly inside (-1, 1); use the Frechet bounds for |rho| = 1")

    out = np.empty(h.shape, dtype=float)

    # Infinite arguments reduce to univariate probabilities.
    h_inf, k_inf = np.isinf(h), np.isinf(k)
    special_case = h_inf | k_inf
    out[special_case] = np.where(
        (h[special_case] == -np.inf) | (k[special_case] == -np.inf),
        0.0,
        np.where(h_inf[special_case], norm.cdf(k[special_case]), norm.cdf(h[special_case])),
    )

    m = ~special_case
    if np.any(m):
        hh, kk, rr = h[m], k[m], rho[m]
        # Owen's identity is singular at h = 0 or k = 0; nudge by a negligible amount.
        hh = np.where(hh == 0, _EPS * 1e10, hh)
        kk = np.where(kk == 0, _EPS * 1e10, kk)
        s = np.sqrt(1.0 - rr * rr)
        a_h = (kk - rr * hh) / (hh * s)
        a_k = (hh - rr * kk) / (kk * s)
        beta = np.where(hh * kk < 0, 0.5, 0.0)
        val = 0.5 * norm.cdf(hh) + 0.5 * norm.cdf(kk) - special.owens_t(hh, a_h) - special.owens_t(kk, a_k) - beta
        out[m] = np.clip(val, 0.0, 1.0)
    return out if out.ndim else float(out)


def frechet_upper(u, v):
    """Frechet-Hoeffding upper bound copula C+(u, v) = min(u, v)  (comonotonicity)."""
    return np.minimum(u, v)


def frechet_lower(u, v):
    """Frechet-Hoeffding lower bound copula C-(u, v) = max(0, u + v - 1)  (countercomonotonicity)."""
    return np.maximum(0.0, np.asarray(u) + np.asarray(v) - 1.0)


def gaussian_copula(u, v, rho):
    """Bivariate Gaussian copula C_rho(u, v) (Eq. 7).

    ``rho`` may be any value in [-1, 1]; the end points return the
    Frechet-Hoeffding limits C- (rho = -1) and C+ (rho = +1), which the
    Gaussian family attains only in the limit.
    """
    u, v, rho = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(rho, float))
    if np.any((u < 0) | (u > 1) | (v < 0) | (v > 1)):
        raise ValueError("u and v must lie in [0, 1]")
    out = np.empty(u.shape, dtype=float)
    up, lo = rho >= 1, rho <= -1
    inner = ~(up | lo)
    out[up] = frechet_upper(u[up], v[up])
    out[lo] = frechet_lower(u[lo], v[lo])
    if np.any(inner):
        out[inner] = bvn_cdf(norm.ppf(u[inner]), norm.ppf(v[inner]), rho[inner])
    return out if out.ndim else float(out)


def gaussian_copula_lemma6(u: float, v: float, rho: float) -> float:
    """Gaussian copula via the erf integral representation of Lemma 6 (Eq. 12).

        C_rho(u, v) = 1/4 (1 + erf(Phi^-1(v)/sqrt2))
                      + 1/(2 sqrt(pi)) * int_{-inf}^{Phi^-1(v)/sqrt2}
                            exp(-z^2) erf((Phi^-1(u) - sqrt2 rho z) / sqrt(2(1 - rho^2))) dz

    Scalar reference implementation (numerical quadrature).
    """
    if not -1 < rho < 1:
        raise ValueError("rho must lie strictly inside (-1, 1)")
    a, b = norm.ppf(u), norm.ppf(v)
    upper = b / np.sqrt(2.0)
    den = np.sqrt(2.0 * (1.0 - rho * rho))

    def integrand(z):
        return np.exp(-z * z) * special.erf((a - np.sqrt(2.0) * rho * z) / den)

    val, _ = integrate.quad(integrand, -np.inf, upper, limit=500)
    return 0.25 * (1.0 + special.erf(upper)) + val / (2.0 * np.sqrt(np.pi))
