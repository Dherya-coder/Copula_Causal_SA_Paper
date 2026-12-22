# Data

Country-year panel for 11 oil exporters (Indonesia, Kuwait, Malaysia, Mexico, Nigeria,
Oman, Qatar, Russian Federation, Saudi Arabia, United Arab Emirates, United States),
2001–2021 (Section 4.1 of the paper). `make data` builds it from the files below and
writes `data/processed/panel.csv`.

## Raw files (`data/raw/`)

| File | Variable | Source |
|---|---|---|
| `opec_crude_prices.csv` | crude spot export price, US$/barrel → treatment X | OPEC Annual Reports 2001–2021, "spot prices for selected crudes" tables ([opec.org/annual-report.html](https://www.opec.org/annual-report.html)) |
| `stock_market_return_final.csv` | stock-market return, % → outcome Y | World Bank Global Financial Development, [GFDD.OM.02](https://databank.worldbank.org/source/global-financial-development/Series/GFDD.OM.02) |
| `GDP_2015_final.csv` | GDP per capita, constant 2015 US$ → confounder C1 | World Bank WDI, [NY.GDP.PCAP.KD](https://databank.worldbank.org/source/world-development-indicators/Series/NY.GDP.PCAP.KD) |
| `PV_EST_final.csv` | political stability and absence of violence/terrorism, −2.5 to 2.5 → confounder C2 | World Bank WGI, [PV.EST](https://databank.worldbank.org/source/worldwide-governance-indicators/Series/PV.EST) |

The World Bank files are DataBank exports.

### OPEC prices

Crude grades: Arab Light (Saudi Arabia), Murban (UAE), Kuwait Export, West Texas
Intermediate (United States), Bonny Light (Nigeria), Oman, Dukhan (Qatar), Isthmus
(Mexico), Minas (Indonesia), Tapis (Malaysia), Urals (Russian Federation).

Each row of `opec_crude_prices.csv` gives the annual average price and, in `source`, the
Annual Report, PDF page and table column it was read from. The reports themselves are
not redistributed.

* **Not listed (6 values):** Minas 2017–2021 (Indonesia suspended its OPEC membership at
  the end of 2016 and later reports no longer list Minas) and Tapis 2005.
* **Revised by OPEC (3 values):** a later report revised Murban 2017 and 2018 and Tapis
  2018. The value used and the alternative are both in the file
  (`other_value_in_another_report`).
* **2012:** the 2012 report's table is read from the 2013 report's previous-year column,
  which lists the same values.

## Variables in the panel

| Column | Definition |
|---|---|
| `X` | treatment: year-on-year rate of change of the country's crude price (0.10 = +10%) |
| `Y` | outcome: stock-market return, % |
| `C1` | confounder: GDP per capita, constant 2015 US$ |
| `C2` | confounder: political stability |
| `oil_price`, `crude` | the price X is computed from, and the crude grade |

`X` is undefined for 2001 (first year) and next to a missing price; WGI did not publish
PV.EST for 2001; GFDD has no Qatar returns before 2008. The complete-case analysis sample
has **N = 207** country-years (2002–2021).
