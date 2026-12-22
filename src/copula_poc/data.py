"""The oil-export / stock-market panel of Section 4, built from the raw source files.

Raw files (data/raw/, see data/README.md):

``opec_crude_prices.csv``         crude spot export price by country-year, with the OPEC
                                  Annual Report (and page) each value is taken from
``stock_market_return_final.csv`` World Bank GFDD.OM.02, stock-market return (%)
``GDP_2015_final.csv``            World Bank WDI NY.GDP.PCAP.KD, GDP per capita (constant 2015 US$)
``PV_EST_final.csv``              World Bank WGI PV.EST, political stability

:func:`build_panel` merges them and computes the treatment X as the within-country
year-on-year rate of change of the crude price. :func:`load_panel` returns the complete
cases used in the paper (N = 207 country-years).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
PANEL_FILE = ROOT / "data" / "processed" / "panel.csv"

# Row order of the panel. The bootstrap resamples row indices, so the order is part of
# what makes the reported numbers reproducible.
COUNTRIES = [
    "Saudi Arabia", "United Arab Emirates", "Kuwait", "United States", "Nigeria", "Oman",
    "Qatar", "Mexico", "Indonesia", "Malaysia", "Russian Federation",
]
YEARS = range(2001, 2022)

COLUMNS = {
    "X": "treatment: annual rate of change of the crude-oil export price (fraction, 0.10 = +10%)",
    "Y": "outcome: annual stock-market return in % (World Bank GFDD.OM.02)",
    "C1": "confounder: GDP per capita, constant 2015 US$ (World Bank NY.GDP.PCAP.KD)",
    "C2": "confounder: political stability & absence of violence (World Bank WGI PV.EST)",
}
ANALYSIS_VARS = ["X", "Y", "C1", "C2"]


# --------------------------------------------------------------------------- #
# Raw files                                                                    #
# --------------------------------------------------------------------------- #
def read_opec_prices(path: Path = DATA_RAW / "opec_crude_prices.csv") -> pd.DataFrame:
    """Long format (country, crude, year, oil_price); missing where OPEC lists no price."""
    df = pd.read_csv(path)
    return df.rename(columns={"price_usd_per_barrel": "oil_price"})[["country", "crude", "year", "oil_price"]]


def read_worldbank_stock_returns(path: Path = DATA_RAW / "stock_market_return_final.csv") -> pd.DataFrame:
    """Long format (country, year, value) from the GFDD.OM.02 DataBank export."""
    raw = pd.read_csv(path).dropna(subset=["Country Name"])
    year_cols = [c for c in raw.columns if "[YR" in c]
    long = raw.melt(id_vars=["Country Name"], value_vars=year_cols, var_name="yr", value_name="value")
    long["year"] = long["yr"].str[:4].astype(int)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")  # ".." -> NaN
    return long.rename(columns={"Country Name": "country"})[["country", "year", "value"]]


def read_worldbank_wide_by_country(path: Path) -> pd.DataFrame:
    """Long format from a DataBank export with years in rows and countries in columns."""
    raw = pd.read_csv(path)
    raw = raw[pd.to_numeric(raw["Time"], errors="coerce").notna()]
    country_cols = [c for c in raw.columns if "[" in c and "]" in c]
    long = raw.melt(id_vars=["Time"], value_vars=country_cols, var_name="col", value_name="value")
    long["country"] = long["col"].str.replace(r"\s*\[.*\]$", "", regex=True)
    long["year"] = long["Time"].astype(float).astype(int)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    return long[["country", "year", "value"]]


# --------------------------------------------------------------------------- #
# Panel                                                                        #
# --------------------------------------------------------------------------- #
def build_panel() -> pd.DataFrame:
    """All 231 country-years (11 countries x 2001-2021), including incomplete rows."""
    grid = pd.DataFrame([(c, y) for c in COUNTRIES for y in YEARS], columns=["country", "year"])
    panel = grid.merge(read_opec_prices(), on=["country", "year"], how="left", validate="1:1")
    sources = {
        "Y": read_worldbank_stock_returns(),
        "C1": read_worldbank_wide_by_country(DATA_RAW / "GDP_2015_final.csv"),
        "C2": read_worldbank_wide_by_country(DATA_RAW / "PV_EST_final.csv"),
    }
    for var, src in sources.items():
        panel = panel.merge(src.rename(columns={"value": var}), on=["country", "year"], how="left", validate="1:1")
    # Treatment: within-country percentage change of the price (undefined for 2001 and
    # next to a missing price).
    panel["X"] = panel.groupby("country", sort=False)["oil_price"].pct_change(fill_method=None)
    return panel[["country", "crude", "year", "oil_price", "X", "Y", "C1", "C2"]]


def load_panel(complete_cases: bool = True) -> pd.DataFrame:
    """The analysis panel; with ``complete_cases`` only rows with X, Y, C1 and C2 (N = 207)."""
    df = build_panel()
    if complete_cases:
        df = df.dropna(subset=ANALYSIS_VARS).reset_index(drop=True)
    return df
