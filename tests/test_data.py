"""The Section 4 panel, built from the raw files in data/raw/."""

import numpy as np
import pandas as pd
import pytest

from copula_poc import data


@pytest.fixture(scope="module")
def panel():
    return data.build_panel()


def test_shape_and_sample_size(panel):
    assert len(panel) == 11 * 21
    assert panel[["country", "year"]].duplicated().sum() == 0
    assert len(data.load_panel()) == 207  # Section 4.1


def test_every_price_has_a_source():
    opec = pd.read_csv(data.DATA_RAW / "opec_crude_prices.csv")
    listed = opec["price_usd_per_barrel"].notna()
    assert opec.loc[listed, "source"].str.startswith("OPEC Annual Report").all()
    # not listed by OPEC: Minas after Indonesia's 2016 suspension, Tapis in the 2005 report
    missing = set(map(tuple, opec.loc[~listed, ["country", "year"]].to_numpy()))
    assert missing == {("Indonesia", y) for y in range(2017, 2022)} | {("Malaysia", 2005)}


def test_treatment_is_price_growth(panel):
    for _, g in panel.groupby("country"):
        p = g["oil_price"].to_numpy()
        np.testing.assert_allclose(g["X"].to_numpy()[1:], p[1:] / p[:-1] - 1, equal_nan=True)


def test_evidence_unit_uae_2011(panel):
    u = panel[(panel["country"] == "United Arab Emirates") & (panel["year"] == 2011)].iloc[0]
    assert u["oil_price"] == pytest.approx(109.77)
    assert u["X"] == pytest.approx(109.77 / 79.94 - 1)    # 37.3%
    assert u["Y"] == pytest.approx(14.82319)
    assert u["C1"] == pytest.approx(43687.78, abs=0.01)
    assert u["C2"] == pytest.approx(0.9122, abs=1e-4)
