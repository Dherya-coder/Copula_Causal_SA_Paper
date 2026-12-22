"""Section 4.4.1-4.4.2: ATE and sensitivity analysis of PNS, PN, PS on real data.

Reproduces
    Eq. (54) + Sec. 4.4.1   ATE of four interventions on the oil-price growth rate
    Eq. (55)                PNS / PN / PS under comonotonicity (Corollaries 5A, 10A, 13A)
    Eq. (56)                Frechet-Hoeffding bounds (Theorems 4, 9, 12)
    Eqs. (57)-(58)          bounds when rho >= 0 or rho <= 0 (value at rho = 0)
    Question 4              rho at which mean / 2.5% / 97.5% curves equal 0.30
    Figures 6-8             PNS_rho(4), PN_rho1(4), PS_rho0(4), increase 0% -> +10%
    Figures 14-16           the same for the decrease 0% -> -10%  (Appendix)

Usage
    python scripts/03_application_poc.py [--n-boot 1000] [--seed 42]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config as cfg
from reporting import num_ci, pct_ci, write_table

from copula_poc import data
from copula_poc.estimation import LogisticCDF, PoCBootstrap, ate_bootstrap, bootstrap_indices, summarize
from copula_poc.plotting import application_plot

LABELS = {
    "PNS": (r"$\rho$", r"$\mathrm{{PNS}}_{{\rho}}({y:g})$"),
    "PN": (r"$\rho_1$", r"$\mathrm{{PN}}_{{\rho_1}}({y:g})$"),
    "PS": (r"$\rho_0$", r"$\mathrm{{PS}}_{{\rho_0}}({y:g})$"),
}


def poc_analysis(df, idx, x0, x1, tag, fig_numbers, args):
    y = cfg.OUTCOME_THRESHOLD
    cdf = LogisticCDF(max_iter=cfg.MAX_ITER_POC, standardize=args.standardize)
    bs = PoCBootstrap.fit(df, y, x0, x1, idx, cdf)
    rhos = cfg.RHO_GRID_APP
    curves = bs.curves(rhos)
    frechet = bs.frechet()

    rows, q4 = [], []
    for name, fig in zip(("PNS", "PN", "PS"), fig_numbers):
        c = curves[name]
        xl, yl = LABELS[name]
        application_plot(rhos, c, cfg.FIG_DIR / f"fig{fig:02d}_{name.lower()}_{tag}",
                         xl, yl.format(y=y), name, legend_loc="upper right")
        lb, ub = frechet[name]
        at0 = bs.measure(name)(0.0)
        for label, draws in (("LB = comonotone (Eqs. 55-56)", lb),
                             ("UB = countercomonotone (Eq. 56)", ub),
                             ("rho = 0: UB if rho>=0, LB if rho<=0 (Eqs. 57-58)", at0)):
            s = summarize(draws)
            rows.append({"measure": name, "quantity": label, "estimate": pct_ci(s["mean"], s["lower"], s["upper"])})
        q4.append({"measure": name,
                   **{f"rho ({st})": round(bs.solve_rho(name, cfg.TARGET_POC, st), 3)
                      for st in ("mean", "lower", "upper")}})
    pd.DataFrame({"rho": rhos, **{f"{m}_{k}": curves[m][k] for m in curves for k in curves[m]}}).to_csv(
        cfg.TAB_DIR / f"app_poc_curves_{tag}.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(q4), cdf.n_convergence_warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=cfg.N_BOOT_POC)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--standardize", action="store_true", help="standardise covariates in the logistic CDF model")
    args = ap.parse_args()

    df = data.load_panel()
    idx = bootstrap_indices(len(df), args.n_boot, args.seed)
    print(f"N = {len(df)} country-years, B = {args.n_boot} bootstrap replicates")

    # ATE ---------------------------------------------------------------------
    ate_rows = []
    for label, (a, b) in cfg.ATE_CONTRASTS.items():
        s = summarize(ate_bootstrap(df, a, b, idx))
        full = ate_bootstrap(df, a, b, np.arange(len(df))[None, :])[0]
        ate_rows.append({"intervention": label, "full-sample estimate": round(full, 3),
                         "bootstrap mean (95% percentile CI)": num_ci(s["mean"], s["lower"], s["upper"])})
    write_table(pd.DataFrame(ate_rows), cfg.TAB_DIR / "app_ate", "Section 4.4.1: ATE (linear outcome model)")

    # PNS / PN / PS -----------------------------------------------------------
    for (x0, x1), tag, figs, title in (
        (cfg.INCREASE, "increase", (6, 7, 8), "increase 0% -> +10%"),
        (cfg.DECREASE, "decrease", (14, 15, 16), "decrease 0% -> -10%"),
    ):
        tab, q4, n_warn = poc_analysis(df, idx, x0, x1, tag, figs, args)
        write_table(tab, cfg.TAB_DIR / f"app_poc_bounds_{tag}",
                    f"Section 4.4.2: PoC at y = {cfg.OUTCOME_THRESHOLD:g}, {title}",
                    notes=f"Logistic fits that hit max_iter: {n_warn} of {args.n_boot}.")
        write_table(q4, cfg.TAB_DIR / f"app_q4_rho_{tag}",
                    f"Question 4: rho such that PoC = {cfg.TARGET_POC:.2f} ({title})",
                    notes="NaN: the curve does not reach the target on (-1, 1).")


if __name__ == "__main__":
    main()
