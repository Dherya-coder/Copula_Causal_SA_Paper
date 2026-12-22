"""Section 3.1-3.3: sensitivity analysis of PNS, PN and PS with Pareto marginals.

Reproduces
    Figure 1                         PNS_rho(10) as a function of rho
    Section 3.1 example              Frechet bounds of PNS, bounds for rho >= 0, ATE = 3.75
    Section 3.2 / 3.3 examples       same for PN and PS (curves "very similar to Fig. 1")

Outputs
    results/figures/fig01_pns_pareto.{pdf,png}
    results/figures/figS_pn_pareto.{pdf,png}, figS_ps_pareto.{pdf,png}   (supplementary)
    results/tables/sim_pns_pn_ps_bounds.{csv,md}
"""

from __future__ import annotations

import pandas as pd

import config as cfg
from reporting import write_table

from copula_poc import poc
from copula_poc.distributions import Pareto
from copula_poc.plotting import sensitivity_plot


def main() -> None:
    p = cfg.PARETO_POC
    Y1, Y0 = Pareto(p["shape1"], p["scale1"]), Pareto(p["shape0"], p["scale0"])
    y = p["y"]
    F1, F0 = float(Y1.cdf(y)), float(Y0.cdf(y))
    rhos = cfg.RHO_GRID_SIM

    measures = {
        "PNS": (poc.pns_gaussian, poc.pns_frechet_bounds, r"$\rho$", r"$\mathrm{PNS}_{\rho}(y)$", "fig01_pns_pareto"),
        "PN": (poc.pn_gaussian, poc.pn_frechet_bounds, r"$\rho_1$", r"$\mathrm{PN}_{\rho_1}(y)$", "figS_pn_pareto"),
        "PS": (poc.ps_gaussian, poc.ps_frechet_bounds, r"$\rho_0$", r"$\mathrm{PS}_{\rho_0}(y)$", "figS_ps_pareto"),
    }
    paper = {  # values reported in the manuscript, for verification
        "PNS": ((0.513, 0.590), (0.513, 0.545)),
        "PN": ((0.868, 1.000), (0.868, 0.922)),
        "PS": ((0.556, 0.640), (0.556, 0.590)),
    }

    rows = []
    for name, (fn, frechet, xl, yl, fig) in measures.items():
        lb, ub = (float(v) for v in frechet(F1, F0))
        lb_pos, ub_pos = (float(v) for v in poc.bounds_given_rho_range(fn, F1, F0, 0.0, 1.0))
        sensitivity_plot(
            rhos, fn(F1, F0, rhos), cfg.FIG_DIR / fig, xl, yl,
            hlines=[(lb, "Fréchet LB"), (ub, "Fréchet UB")],
        )
        rows.append({
            "measure": name,
            "Frechet bounds": f"[{lb:.3f}, {ub:.3f}]",
            "bounds if rho >= 0": f"[{lb_pos:.3f}, {ub_pos:.3f}]",
            "paper: Frechet": "[{:.3f}, {:.3f}]".format(*paper[name][0]),
            "paper: rho >= 0": "[{:.3f}, {:.3f}]".format(*paper[name][1]),
        })

    ate = Y1.mean() - Y0.mean()
    write_table(
        pd.DataFrame(rows),
        cfg.TAB_DIR / "sim_pns_pn_ps_bounds",
        "Section 3.1-3.3: Pareto example (y = 10)",
        notes=f"ATE = E[Y1] - E[Y0] = {ate:.2f} (paper: 3.75); invariant to rho.",
    )


if __name__ == "__main__":
    main()
