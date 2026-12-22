"""The Section 4 numbers printed in the paper, checked against results/tables/.

Run ``make application`` (or ``make all``) first; the tests are skipped if the tables
do not exist. Values are copied from the manuscript (Eqs. 54-68, Question 4).
"""

import pandas as pd
import pytest

from copula_poc.data import ROOT

TAB = ROOT / "results" / "tables"


def _table(name):
    path = TAB / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} not found - run `make application` first")
    return pd.read_csv(path)


def _estimate(df, **where):
    rows = df
    for col, val in where.items():
        if col == "measure":   # exact, so that "PN" does not match "PNS"
            rows = rows[rows[col] == val]
        else:
            rows = rows[rows[col].astype(str).str.startswith(val)]
    assert len(rows) == 1, where
    return rows["estimate"].iloc[0]


@pytest.mark.parametrize("intervention, expected", [
    ("0% -> +10%", "3.089 (95% CI: [2.249, 3.965])"),            # Eq. (54)
    ("0% -> -10%", "-3.089 (95% CI: [-3.965, -2.249])"),         # Sec. 4.4.1
])
def test_ate(intervention, expected):
    df = _table("app_ate")
    assert df.loc[df["intervention"] == intervention, "bootstrap mean (95% percentile CI)"].iloc[0] == expected


@pytest.mark.parametrize("measure, quantity, expected", [
    ("PNS", "LB =", "4.599% (95% CI: [2.756%, 6.464%])"),           # Eqs. (55)-(56)
    ("PN", "LB =", "8.436% (95% CI: [5.010%, 11.908%])"),
    ("PS", "LB =", "9.622% (95% CI: [5.796%, 13.458%])"),
    ("PNS", "UB =", "45.462% (95% CI: [40.444%, 49.796%])"),        # Eq. (56)
    ("PN", "UB =", "83.830% (95% CI: [67.150%, 98.584%])"),
    ("PS", "UB =", "94.401% (95% CI: [82.484%, 100.000%])"),
    ("PNS", "rho = 0", "26.592% (95% CI: [25.041%, 27.893%])"),   # Eqs. (57)-(58)
    ("PN", "rho = 0", "48.871% (95% CI: [41.509%, 56.224%])"),
    ("PS", "rho = 0", "55.728% (95% CI: [48.502%, 62.728%])"),
])
def test_poc_bounds(measure, quantity, expected):
    df = _table("app_poc_bounds_increase")
    assert _estimate(df, measure=measure, quantity=quantity) == expected


def test_question_4():
    df = _table("app_q4_rho_increase").set_index("measure").round(3)
    assert df.loc["PNS"].tolist() == [-0.225, -0.354, -0.136]
    assert df.loc["PN"].tolist() == [0.624, 0.468, 0.732]
    assert df.loc["PS"].tolist() == [0.721, 0.613, 0.800]


@pytest.mark.parametrize("quantity, setting, expected", [
    ("phi_0", "monotonicity", "1.000% (95% CI: [0.000%, 0.000%])"),           # Eq. (60)
    ("phi_0", "rho = -0.999", "0.478% (95% CI: [0.000%, 0.000%])"),           # Eq. (61)
    ("phi_0", "rho = +0.999", "1.181% (95% CI: [0.000%, 7.944%])"),           # Eq. (62)
    ("phi_0", "max of mean curve, rho = 0.470", "30.458% (95% CI: [18.657%, 42.648%])"),  # Eq. (63)
    ("phi_1", "monotonicity", "99.800% (95% CI: [100.000%, 100.000%])"),      # Eq. (65)
    ("phi_1", "rho = -0.999", "99.193% (95% CI: [99.988%, 100.000%])"),       # Eq. (66)
    ("phi_1", "rho = +0.999", "99.582% (95% CI: [96.349%, 100.000%])"),       # Eq. (67)
    ("phi_1", "min of mean curve, rho = 0.569", "65.448% (95% CI: [59.024%, 72.272%])"),  # Eq. (68)
])
def test_pns_with_evidence(quantity, setting, expected):
    df = _table("app_pns_evidence")
    assert _estimate(df, quantity=quantity, setting=setting) == expected
