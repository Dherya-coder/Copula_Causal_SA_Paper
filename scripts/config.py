"""Experimental settings, one place, with references to the paper.

Edit here (or override on the command line of each script) - never inside the
library code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # allows running without `pip install -e .`

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

SEED = 42

# --------------------------------------------------------------------------- #
# Section 3: numerical examples with Pareto marginals                         #
# --------------------------------------------------------------------------- #
# Fig. 1 and the PN / PS examples (Sections 3.1-3.3): Eqs. (16)-(17), (24)-(25), (32)-(33)
PARETO_POC = dict(shape1=5, scale1=9, shape0=5, scale0=6, y=10.0)

# Figs. 2-5: PNS with evidence (Y = y', X = 0), y = 10, y' = 8   (Section 3.4)
EVIDENCE_X0 = dict(
    y=10.0,
    y_obs=8.0,
    cases={  # figure -> (shape0, scale0, shape1, scale1)
        "fig02_case_i": dict(shape0=5, scale0=7, shape1=5, scale1=7),
        "fig03_case_ii": dict(shape0=5, scale0=7, shape1=5, scale1=9),
        "fig04_case_iii": dict(shape0=5, scale0=6, shape1=5, scale1=9),
        "fig05_case_iv": dict(shape0=2, scale0=7, shape1=2, scale1=6),
    },
)

# Figs. 10-13: PNS with evidence (Y = y', X = 1), y = 8, y' = 10   (Appendix B)
EVIDENCE_X1 = dict(
    y=8.0,
    y_obs=10.0,
    cases={
        "fig10_case_i": dict(shape0=5, scale0=6, shape1=5, scale1=8),
        "fig11_case_ii": dict(shape0=1, scale0=6, shape1=1, scale1=4),
        "fig12_case_iii": dict(shape0=5, scale0=7, shape1=5, scale1=6),
        "fig13_case_iv": dict(shape0=5, scale0=7, shape1=5, scale1=9),
    },
)

RHO_GRID_SIM = np.linspace(-0.9999, 0.9999, 801)

# --------------------------------------------------------------------------- #
# Section 4: application                                                      #
# --------------------------------------------------------------------------- #
OUTCOME_THRESHOLD = 4.0          # y = 4 (% stock-market return), Questions 1-4
INCREASE = (0.0, 0.10)           # intervention X: 0% -> +10%   (Figs. 6-8)
DECREASE = (0.0, -0.10)          # intervention X: 0% -> -10%   (Figs. 14-16)
ATE_CONTRASTS = {                # Section 4.4.1
    "0% -> +10%": (0.0, 0.10),
    "+10% -> 0%": (0.10, 0.0),
    "0% -> -10%": (0.0, -0.10),
    "+10% -> -10%": (0.10, -0.10),
}
TARGET_POC = 0.30                # Question 4

N_BOOT_POC = 1000                # bootstrap replicates for PNS / PN / PS (Sec. 4.3)
N_BOOT_EVIDENCE = 1000           # bootstrap replicates for PNS with evidence
MAX_ITER_POC = 200               # logistic-regression iterations (as in the original analysis)
MAX_ITER_EVIDENCE = 500
RHO_GRID_APP = np.linspace(-0.999, 0.999, 201)

# Evidence unit: United Arab Emirates, 2011 (Section 4.4.3); x' = 37.3%, y' = 14.82%
EVIDENCE_UNIT = dict(country="United Arab Emirates", year=2011)
PHI0 = dict(y=25.0, shift=+0.10)   # phi_0: x' -> x' + 10 pp, threshold 25%   (Eq. 59)
PHI1 = dict(y=14.0, shift=-0.20)   # phi_1: x' - 20 pp vs x', threshold 14%   (Eq. 64)
