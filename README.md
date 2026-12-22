# Sensitivity Analysis of Probabilities of Causation Using Gaussian Copulas

[![tests](https://github.com/Dherya-coder/Copula_Causal_SA_Paper/actions/workflows/tests.yml/badge.svg)](https://github.com/Dherya-coder/Copula_Causal_SA_Paper/actions/workflows/tests.yml)

Code and data for

> **Dherya Malhotra, Yuta Kawakami, Jin Tian.** *Sensitivity Analysis of Probabilities of
> Causation Using Gaussian Copulas.* Submitted, 2026.

Probabilities of causation (PNS, PN, PS) depend on the *joint* distribution of the
potential outcomes (Y<sub>0</sub>, Y<sub>1</sub>), which data never reveal. This
repository implements the paper's framework for continuous outcomes:

* **Fréchet–Hoeffding-type bounds** and identification under (counter)comonotonicity
  for PNS, PN and PS (Theorems 4, 9, 12; Corollaries 5, 10, 13);
* a **Gaussian-copula sensitivity analysis** in which the copula correlation ρ is the
  sensitivity parameter, including sharp bounds for a given range of ρ
  (Theorems 7, 11, 14; Corollary 8);
* **PNS with evidence** (Y = y′, X = x′): the five shape patterns in ρ, the turning point
  ρ\*, and new sharp bounds (Theorems 15–20);
* plug-in **estimation from observational data** under conditional exogeneity with
  bootstrap confidence intervals, applied to oil-export prices and stock-market returns
  of 11 oil-exporting countries (Section 4).

<p align="center">
  <img src="results/figures/fig01_pns_pareto.png" width="48%" alt="PNS as a function of rho, Pareto example">
  <img src="results/figures/fig09_phi_0_evidence.png" width="48%" alt="PNS with evidence, UAE 2011">
</p>

---

## Installation

```bash
git clone https://github.com/Dherya-coder/Copula_Causal_SA_Paper.git
cd Copula_Causal_SA_Paper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # exact versions used for the paper
pip install -e . --no-deps          # the copula_poc package
```

Requires Python ≥ 3.11; the reported results were produced with Python 3.13 and the
versions pinned in [`requirements.txt`](requirements.txt).

## Reproducing the paper

```bash
make all      # every figure and table in Sections 3-4 and Appendices B-C (~2 minutes)
make test     # 69 tests, including every number printed in Sections 3, 4 and Appendix B
```

Figures are written to [`results/figures/`](results/figures) (PDF + PNG) and tables to
[`results/tables/`](results/tables) (CSV + Markdown); both are committed, so the outputs
can be inspected without running anything. All settings are in
[`scripts/config.py`](scripts/config.py). Every random draw is seeded (seed 42).

| Paper | Content | Script | Output |
|---|---|---|---|
| Sec. 4.1 | analysis panel (N = 207) from the raw OPEC / World Bank files | [`00_build_dataset.py`](scripts/00_build_dataset.py) | `data/processed/panel.csv`, `data_summary` |
| Fig. 1, Sec. 3.1–3.3 | PNS / PN / PS vs ρ, Pareto marginals; Fréchet and ρ ≥ 0 bounds | [`01_simulation_pns_pn_ps.py`](scripts/01_simulation_pns_pn_ps.py) | `fig01_pns_pareto`, `figS_pn_pareto`, `figS_ps_pareto`, `sim_pns_pn_ps_bounds` |
| Figs. 2–5, Sec. 3.4 | PNS with evidence (Y = y′, X = 0), cases (i)–(iv) of Thm. 15 | [`02_simulation_pns_evidence.py`](scripts/02_simulation_pns_evidence.py) | `fig02`–`fig05`, `sim_pns_evidence` |
| Figs. 10–13, App. B | PNS with evidence (Y = y′, X = 1), cases (i)–(iv) of Thm. 18 | same | `fig10`–`fig13`, `sim_pns_evidence` |
| Eq. 54, Sec. 4.4.1 | ATE | [`03_application_poc.py`](scripts/03_application_poc.py) | `app_ate` |
| Eqs. 55–58, Figs. 6–8 | PNS(4), PN(4), PS(4): comonotone value, Fréchet bounds, ρ-curves with 95% CI | same | `fig06`–`fig08`, `app_poc_bounds_increase` |
| Question 4 | ρ at which PoC = 0.30 | same | `app_q4_rho_increase` |
| Figs. 14–16, App. C | decreasing intervention 0% → −10% | same | `fig14`–`fig16`, `app_poc_bounds_decrease` |
| Eqs. 59–63, Fig. 9 | φ<sub>0</sub>: PNS with evidence, UAE 2011 | [`04_application_pns_evidence.py`](scripts/04_application_pns_evidence.py) | `fig09_phi_0_evidence`, `app_pns_evidence` |
| Eqs. 64–68, Fig. 17 | φ<sub>1</sub>: PNS with evidence, UAE 2011 | same | `fig17_phi_1_evidence`, `app_pns_evidence` |

Section 3 and Appendix B are deterministic and are checked against the paper in
[`tests/test_poc.py`](tests/test_poc.py) and [`tests/test_evidence.py`](tests/test_evidence.py).
The Section 4 values in the paper (ATE, Eqs. 55–68, Question 4) are checked digit for
digit against the generated tables in [`tests/test_paper_numbers.py`](tests/test_paper_numbers.py).

## Using the library

```python
import numpy as np
from copula_poc import pns_gaussian, pns_frechet_bounds, bounds_given_rho_range
from copula_poc import pns_evidence_x0, classify_x0, evidence_bounds
from copula_poc.distributions import Pareto

Y1, Y0, y = Pareto(shape=5, scale=9), Pareto(shape=5, scale=6), 10.0
F1, F0 = Y1.cdf(y), Y0.cdf(y)

pns_frechet_bounds(F1, F0)                          # (0.513, 0.590)   Theorem 4
pns_gaussian(F1, F0, rho=np.linspace(-1, 1, 5))     # PNS_rho(y), Eq. (14)
bounds_given_rho_range(pns_gaussian, F1, F0, 0, 1)  # (0.513, 0.545)   Corollary 8

# PNS with evidence (Y = 8, X = 0) for threshold y = 10
F1_y, F0_yobs = Pareto(5, 7).cdf(10.0), Pareto(5, 7).cdf(8.0)
pattern = classify_x0(F1_y, F0_yobs)                # case (i), rho* = -0.0336
evidence_bounds(lambda r: pns_evidence_x0(F1_y, F0_yobs, r), pattern.rho_star)   # (0, 0.168)
```

## Repository layout

```
src/copula_poc/        the library (importable package)
  copula.py            Gaussian copula (Def. 3), Lemma 6 integral form, Frechet copulas
  poc.py               PNS/PN/PS: Frechet bounds, Gaussian-copula models, rho-range bounds
  evidence.py          PNS with evidence: closed forms, rho*, patterns, sharp bounds
  estimation.py        logistic-regression CDFs, bootstrap, ATE, rho root-finding
  data.py              the country-year panel, built from data/raw
  distributions.py     Pareto marginals
  plotting.py          figure styles
scripts/               one script per block of results (see table above) + config.py
tests/                 pytest suite
data/raw/              source data with provenance (see data/README.md)
results/               generated figures and tables
notebooks/exploratory/ the original working notebooks (see notebooks/README.md)
```

## Implementation notes

* **Closed forms.** The paper writes PNS as a one-dimensional integral (Eq. 15) and
  PNS with evidence as an integral of the copula density (Eqs. 35, 43). The library
  evaluates the equivalent closed forms: the bivariate normal CDF through Owen's *T*
  function, and P(Z<sub>1</sub> ≤ s | Z<sub>0</sub> = t) = Φ((s − ρt)/√(1 − ρ²)) for the
  evidence case. The tests check them against direct quadrature of Eqs. (12), (15) and (35).
* **Bootstrap.** 1000 resamples of the country-years. Resamples and fitted CDF models are
  drawn once and reused for every ρ and every intervention (common random numbers), so
  each bootstrap curve is a smooth function of ρ and Question 4 is solved by root-finding.
  Because the ATE model is linear in X, the ATEs of different interventions are then exact
  multiples of each other.
* **Population-level PN and PS** are the unweighted averages of the conditional estimates
  over the sample (Section 4.3).
* **CDF model.** `LogisticRegression` on unstandardised (X, C<sup>1</sup>, C<sup>2</sup>) with
  scikit-learn defaults; use `--standardize` to standardise covariates.

## Data

The panel is rebuilt from the source files on every run. Each crude price in
[`data/raw/opec_crude_prices.csv`](data/raw/opec_crude_prices.csv) cites the OPEC Annual
Report and page it is taken from; see [`data/README.md`](data/README.md).

## Citation

```bibtex
@article{malhotra2026copulapoc,
  title   = {Sensitivity Analysis of Probabilities of Causation Using {G}aussian Copulas},
  author  = {Malhotra, Dherya and Kawakami, Yuta and Tian, Jin},
  year    = {2026},
  note    = {Submitted}
}
```
