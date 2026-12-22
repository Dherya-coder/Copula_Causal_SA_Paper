"""PNS with evidence under a Gaussian copula (Sections 3.4 and 3.5).

Evidence (Y = y', X = 0)  --  Eq. (35), Theorems 15-17
    PNS(y; y', 0, c) = P(Y1 >= y | Y0 = y', X = 0, C = c)          for y > y'
    With a1 = Phi^-1(F_{Y1|X=0,c}(y)) and a0 = Phi^-1(F_{Y0|X=0,c}(y')) the
    Gaussian-copula integral in Eq. (35) has the closed form

        PNS_rho0(y; y', 0, c) = 1 - Phi( (a1 - rho0 a0) / sqrt(1 - rho0^2) ),

    since, on the normal-score scale, Z1 | Z0 = a0 ~ N(rho0 a0, 1 - rho0^2).
    The turning point of Theorem 15 is rho0* = a0 / a1.

Evidence (Y = y', X = 1)  --  Eq. (43), Theorems 18-20
    PNS(y; y', 1, c) = P(Y0 < y | Y1 = y', X = 1, C = c)            for y' >= y
    With a0 = Phi^-1(F_{Y0|X=1,c}(y)) and a1 = Phi^-1(F_{Y1|X=1,c}(y')),

        PNS_rho1(y; y', 1, c) = Phi( (a0 - rho1 a1) / sqrt(1 - rho1^2) ),

    and the turning point of Theorem 18 is rho1* = a1 / a0.

The closed forms are algebraically identical to the integrals in Eqs. (35) and
(43); ``tests/test_evidence.py`` checks them against direct quadrature.
Limits rho -> +-1 are returned exactly, so the functions accept rho in [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from scipy.stats import norm

__all__ = [
    "pns_evidence_x0",
    "pns_evidence_x1",
    "threshold_x0",
    "threshold_x1",
    "classify_x0",
    "classify_x1",
    "EvidencePattern",
    "evidence_bounds",
]


def _conditional_cdf(s, t, rho):
    """P(Z_s <= s | Z_t = t) for standard normals with correlation rho, rho in [-1, 1]."""
    s, t, rho = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float), np.asarray(rho, float))
    out = np.empty(s.shape, dtype=float)
    inner = np.abs(rho) < 1
    num = s[inner] - rho[inner] * t[inner]
    out[inner] = norm.cdf(num / np.sqrt(1.0 - rho[inner] ** 2))
    # Limits: the conditional law degenerates to a point mass at rho * t.
    lim = ~inner
    diff = s[lim] - rho[lim] * t[lim]
    out[lim] = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
    return out if out.ndim else float(out)


def pns_evidence_x0(F1_y, F0_yprime, rho, y_greater_than_yprime=True):
    """PNS_rho0(y; y', X=0, c)  (Eq. 35).

    Parameters
    ----------
    F1_y : F_{Y1 | X=0, C=c}(y)
    F0_yprime : F_{Y0 | X=0, C=c}(y')  (= F_{Y | X=0, C=c}(y') by consistency)
    rho : sensitivity parameter rho0 in [-1, 1]
    y_greater_than_yprime : if False (y <= y') the PNS is 0 by consistency.
    """
    if not y_greater_than_yprime:
        return np.zeros(np.broadcast(np.asarray(F1_y), np.asarray(rho)).shape) * 0.0
    a1, a0 = norm.ppf(F1_y), norm.ppf(F0_yprime)
    return 1.0 - _conditional_cdf(a1, a0, rho)


def pns_evidence_x1(F0_y, F1_yprime, rho, yprime_at_least_y=True):
    """PNS_rho1(y; y', X=1, c)  (Eq. 43).

    Parameters
    ----------
    F0_y : F_{Y0 | X=1, C=c}(y)
    F1_yprime : F_{Y1 | X=1, C=c}(y')  (= F_{Y | X=1, C=c}(y') by consistency)
    rho : sensitivity parameter rho1 in [-1, 1]
    yprime_at_least_y : if False (y' < y) the PNS is 0 by consistency.
    """
    if not yprime_at_least_y:
        return np.zeros(np.broadcast(np.asarray(F0_y), np.asarray(rho)).shape) * 0.0
    a0, a1 = norm.ppf(F0_y), norm.ppf(F1_yprime)
    return _conditional_cdf(a0, a1, rho)


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(num, den)


def threshold_x0(F1_y, F0_yprime):
    """rho0* = Phi^-1(F_{Y0|X=0,c}(y')) / Phi^-1(F_{Y1|X=0,c}(y))   (Theorem 15)."""
    return _ratio(norm.ppf(F0_yprime), norm.ppf(F1_y))


def threshold_x1(F0_y, F1_yprime):
    """rho1* = Phi^-1(F_{Y1|X=1,c}(y')) / Phi^-1(F_{Y0|X=1,c}(y))   (Theorem 18)."""
    return _ratio(norm.ppf(F1_yprime), norm.ppf(F0_y))


@dataclass(frozen=True)
class EvidencePattern:
    """Shape of rho -> PNS_rho(y; y', x', c) (cases (i)-(v) of Theorems 15 / 18)."""

    case: str
    description: str
    rho_star: float


_DESCR = {
    "inc-dec": "strictly increasing, then strictly decreasing",
    "dec-inc": "strictly decreasing, then strictly increasing",
    "inc": "strictly increasing",
    "dec": "strictly decreasing",
    "const": "constant (= 0.5)",
}


def _classify(p_out: float, p_in: float, outer_increasing_first: bool, rho_star: float) -> EvidencePattern:
    """Shared logic. ``p_out`` is the CDF value in the denominator of rho*, ``p_in`` the numerator."""
    if np.isclose(p_out, 0.5) and np.isclose(p_in, 0.5):
        return EvidencePattern("v", _DESCR["const"], np.nan)
    first, second = ("inc-dec", "dec-inc") if outer_increasing_first else ("dec-inc", "inc-dec")
    if not np.isclose(p_out, 0.5) and -1 < rho_star < 1:
        shape = first if p_out > 0.5 else second
        return EvidencePattern("i" if p_out > 0.5 else "ii", _DESCR[shape], float(rho_star))
    # Monotone cases: sign of the derivative is constant, decided at rho = 0.
    return EvidencePattern("mono", "", float(rho_star))


def classify_x0(F1_y: float, F0_yprime: float) -> EvidencePattern:
    """Classify the pattern of Theorem 15 for evidence (Y = y', X = 0)."""
    rs = float(threshold_x0(F1_y, F0_yprime))
    pat = _classify(F1_y, F0_yprime, outer_increasing_first=True, rho_star=rs)
    if pat.case != "mono":
        return pat
    a1, a0 = norm.ppf(F1_y), norm.ppf(F0_yprime)
    # d/drho of the argument at rho=0 is -a0; PNS = 1 - Phi(arg) so PNS'(0) has the sign of a0.
    # When a0 = 0 the sign is decided by a1 (rho* = 0 lies on the boundary of the range).
    increasing = a0 > 0 if not np.isclose(a0, 0) else a1 < 0
    return EvidencePattern("iii" if increasing else "iv", _DESCR["inc" if increasing else "dec"], rs)


def classify_x1(F0_y: float, F1_yprime: float) -> EvidencePattern:
    """Classify the pattern of Theorem 18 for evidence (Y = y', X = 1)."""
    rs = float(threshold_x1(F0_y, F1_yprime))
    pat = _classify(F0_y, F1_yprime, outer_increasing_first=False, rho_star=rs)
    if pat.case != "mono":
        return pat
    a0, a1 = norm.ppf(F0_y), norm.ppf(F1_yprime)
    # PNS = Phi(arg), arg'(0) = -a1  -> decreasing iff a1 > 0.
    decreasing = a1 > 0 if not np.isclose(a1, 0) else a0 > 0
    return EvidencePattern("iii" if decreasing else "iv", _DESCR["dec" if decreasing else "inc"], rs)


def evidence_bounds(
    pns: Callable[[float], float], rho_star: float, rho_lo: float = -1.0, rho_hi: float = 1.0
) -> Tuple[float, float]:
    """Sharp bounds of PNS with evidence when rho lies in [rho_lo, rho_hi].

    Because rho -> PNS_rho is either monotone or unimodal with its only turning
    point at rho* (Theorems 15 and 18), its range over [rho_lo, rho_hi] is
    spanned by the end points and, if it lies inside the interval, rho*. This
    single rule reproduces Theorems 16/19 (rho_lo=-1, rho_hi=1) and
    Theorems 17/20 (general interval) in all of their cases.
    """
    if not -1 <= rho_lo <= rho_hi <= 1:
        raise ValueError("need -1 <= rho_lo <= rho_hi <= 1")
    cand = [float(pns(rho_lo)), float(pns(rho_hi))]
    if np.isfinite(rho_star) and rho_lo < rho_star < rho_hi:
        cand.append(float(pns(rho_star)))
    return min(cand), max(cand)
