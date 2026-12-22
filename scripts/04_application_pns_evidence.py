"""Section 4.4.3: PNS with evidence for the United Arab Emirates in 2011.

Reproduces
    phi_0 = P(Y_{x'} < 25 <= Y_{x'+10pp} | X = x', Y = y', C = c)      Eqs. (59)-(63), Figure 9
    phi_1 = P(Y_{x'-20pp} < 14 <= Y_{x'} | X = x', Y = y', C = c)      Eqs. (64)-(68), Figure 17
where (x', y', c) are the values observed for the evidence unit.

For each quantity the script reports
    * the estimate under monotonicity (Kawakami et al., 2024)          Eqs. (60), (65)
    * the Gaussian-copula estimate at rho = -0.999 and +0.999          Eqs. (61)-(62), (66)-(67)
    * the extremum of the mean curve and the estimated threshold rho*  Eqs. (63), (68)

Usage
    python scripts/04_application_pns_evidence.py [--n-boot 1000] [--seed 42]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config as cfg
from reporting import pct_ci, write_table

from copula_poc import data
from copula_poc.estimation import EvidenceBootstrap, LogisticCDF, bootstrap_indices, summarize
from copula_poc.plotting import application_plot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=cfg.N_BOOT_EVIDENCE)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--standardize", action="store_true")
    args = ap.parse_args()

    df = data.load_panel()
    unit = df[(df["country"] == cfg.EVIDENCE_UNIT["country"]) & (df["year"] == cfg.EVIDENCE_UNIT["year"])].iloc[0]
    x_obs, y_obs, c = float(unit["X"]), float(unit["Y"]), (float(unit["C1"]), float(unit["C2"]))
    print(f"Evidence unit {cfg.EVIDENCE_UNIT}: X = {x_obs:.4f}, Y = {y_obs:.4f}, C1 = {c[0]:.2f}, C2 = {c[1]:.4f}")

    idx = bootstrap_indices(len(df), args.n_boot, args.seed)
    rhos = cfg.RHO_GRID_APP
    settings = [
        # name, evidence on, (x0, x1), threshold y, figure, extremum, axis labels, legend position
        ("phi_0", "x0", (x_obs, x_obs + cfg.PHI0["shift"]), cfg.PHI0["y"], 9, "max",
         r"$\rho_0^{\mathbf{c}}$", r"$\phi_0$", "lower center"),
        ("phi_1", "x1", (x_obs + cfg.PHI1["shift"], x_obs), cfg.PHI1["y"], 17, "min",
         r"$\rho_1^{\mathbf{c}}$", r"$\phi_1$", "upper center"),
    ]
    rows = []
    for name, on, (x0, x1), y, fig, ext, xl, yl, loc in settings:
        cdf = LogisticCDF(max_iter=cfg.MAX_ITER_EVIDENCE, standardize=args.standardize)
        bs = EvidenceBootstrap.fit(df, on, y, y_obs, x0, x1, c, idx, cdf)
        curve = bs.curve(rhos)
        application_plot(rhos, curve, cfg.FIG_DIR / f"fig{fig:02d}_{name}_evidence", xl, yl,
                         "PNS with evidence", legend_loc=loc)
        pd.DataFrame({"rho": rhos, **curve}).to_csv(cfg.TAB_DIR / f"app_{name}_curve.csv", index=False)

        k = int(np.argmax(curve["mean"]) if ext == "max" else np.argmin(curve["mean"]))
        mono = summarize(bs.monotone_identified())
        thr = bs.thresholds()
        thr = thr[np.isfinite(thr)]
        entries = [
            ("monotonicity (Kawakami et al., 2024)", mono),
            ("rho = -0.999", summarize(bs.pns(-0.999))),
            ("rho = +0.999", summarize(bs.pns(0.999))),
            (f"{ext} of mean curve, rho = {rhos[k]:.3f}", {key: v[k] for key, v in curve.items()}),
        ]
        for label, s in entries:
            rows.append({"quantity": name, "setting": label, "estimate": pct_ci(s["mean"], s["lower"], s["upper"])})
        rows.append({"quantity": name, "setting": "threshold rho* (bootstrap median, 95% CI)",
                     "estimate": f"{np.median(thr):.3f} [{np.percentile(thr, 2.5):.3f}, {np.percentile(thr, 97.5):.3f}]"})

    write_table(pd.DataFrame(rows), cfg.TAB_DIR / "app_pns_evidence",
                f"Section 4.4.3: PNS with evidence, {cfg.EVIDENCE_UNIT['country']} {cfg.EVIDENCE_UNIT['year']}",
                notes=f"x' = {x_obs:.4f}, y' = {y_obs:.4f}, C1 = {c[0]:.2f}, C2 = {c[1]:.4f}; "
                      f"B = {args.n_boot} bootstrap replicates.")


if __name__ == "__main__":
    main()
