# Exploratory notebooks

The notebooks in `exploratory/` are the original working notebooks that led to the paper.
They are kept unchanged to document how the analysis developed and are **not** needed to
reproduce the paper: use `make all` (see the main README).

Their saved outputs have been cleared, and absolute file paths shortened to the file name.
They read data files that are not part of this repository, and the application notebooks
use an earlier version of the dataset that was later corrected against the OPEC and
World Bank sources, so their Section 4 numbers differ from the paper.

| Notebook | What it explored |
|---|---|
| `PoC_Pareto_vs_rho.ipynb` | PNS / PN / PS vs ρ with Pareto marginals (→ Fig. 1) |
| `Pareto_example_Frechet_Bound.ipynb` | Fréchet bounds for the Pareto example |
| `ACE_Pareto_vs_rho.ipynb` | ATE invariance to ρ |
| `PNS_evidence_pareto_vs_rho.ipynb` | PNS with evidence, Pareto examples (→ Figs. 2–5, 10–13) |
| `PNS_data.ipynb` | real-data analysis of ATE, PNS / PN / PS and PNS with evidence |
| `Bootstrap_Frechet_Bound_data.ipynb` | bootstrap Fréchet bounds on data |
| `PNS_evidence_mono_Data.ipynb` | PNS with evidence under monotonicity |
| `PNS_evidence_vs_rho_Data.ipynb`, `PAPER_Application*.ipynb`, `PAPER_PN_Aplication.ipynb`, `MBZ_DATA_POC.ipynb` | earlier versions of the application (oil-price *level* as treatment; inflation as outcome) |
| `Paper_Simulation.ipynb`, `data_add.ipynb` | early data exploration and assembly |
