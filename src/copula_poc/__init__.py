"""copula_poc: Gaussian-copula sensitivity analysis of probabilities of causation.

Companion code for

    D. Malhotra, Y. Kawakami and J. Tian,
    "Sensitivity Analysis of Probabilities of Causation Using Gaussian Copulas".

Modules
-------
copula        Gaussian copula and Frechet-Hoeffding copulas (Def. 3, Lemma 6)
poc           PNS / PN / PS: Frechet bounds, Gaussian-copula models, rho-range bounds
evidence      PNS with evidence (Y = y', X = x'), thresholds, patterns, sharp bounds
distributions Pareto marginals for the numerical examples
estimation    Logistic-CDF plug-in estimators and bootstrap inference
data          The oil-export and stock-market panel, built from the raw source files
plotting      Figure style
"""

from .copula import bvn_cdf, gaussian_copula
from .evidence import (
    classify_x0,
    classify_x1,
    evidence_bounds,
    pns_evidence_x0,
    pns_evidence_x1,
    threshold_x0,
    threshold_x1,
)
from .poc import (
    bounds_given_rho_range,
    pn_frechet_bounds,
    pn_gaussian,
    pns_frechet_bounds,
    pns_gaussian,
    ps_frechet_bounds,
    ps_gaussian,
)

__version__ = "1.0.0"

__all__ = [
    "bvn_cdf",
    "gaussian_copula",
    "pns_gaussian",
    "pn_gaussian",
    "ps_gaussian",
    "pns_frechet_bounds",
    "pn_frechet_bounds",
    "ps_frechet_bounds",
    "bounds_given_rho_range",
    "pns_evidence_x0",
    "pns_evidence_x1",
    "threshold_x0",
    "threshold_x1",
    "classify_x0",
    "classify_x1",
    "evidence_bounds",
]
