"""Consistent publication-quality figures (static PDF + PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"     # main curve
BAND = "#84b9f3"       # confidence band (same hue, lighter step)
REF = "#666666"        # reference lines (Frechet bounds, thresholds)
TEXT = "#191919"

STYLE = {
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.edgecolor": "#999999",
    "axes.linewidth": 0.8,
    "axes.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "mathtext.fontset": "cm",
}


def application_plot(rhos, curve, path: Path, xlabel: str, ylabel: str, name: str, legend_loc: str = "best"):
    """Bootstrap mean and 95% band against rho, in the style of Figures 6-9 and 14-17."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rhos, curve["mean"], label=f"Estimated Mean {name}")
    ax.fill_between(rhos, curve["lower"], curve["upper"], alpha=0.3, linewidth=0, label="95% CI")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend(loc=legend_loc)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def sensitivity_plot(
    rhos,
    mean,
    path: Path,
    xlabel: str,
    ylabel: str,
    lower=None,
    upper=None,
    hlines: Sequence[tuple] = (),
    vline: Optional[tuple] = None,
    note: Optional[str] = None,
    ylim=None,
):
    """Plot rho -> PoC(rho) with an optional 95% CI band and reference lines.

    ``hlines`` / ``vline`` are (value, label) pairs drawn as dashed grey lines
    and labelled directly on the plot.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        if lower is not None and upper is not None:
            ax.fill_between(rhos, lower, upper, color=BAND, alpha=0.45, linewidth=0, label="95% bootstrap CI")
        ax.plot(rhos, mean, color=SERIES, linewidth=2, label="bootstrap mean" if lower is not None else None)
        for val, lab in hlines:
            ax.axhline(val, color=REF, linestyle="--", linewidth=0.9)
            ax.annotate(lab, xy=(1.0, val), xycoords=("axes fraction", "data"), xytext=(3, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=8, color=REF)
        if vline is not None:
            ax.axvline(vline[0], color=REF, linestyle=":", linewidth=1.0)
            ax.annotate(vline[1], xy=(vline[0], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10),
                        textcoords="offset points", fontsize=8, color=REF)
        ax.set_xlim(-1, 1)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if lower is not None:
            ax.legend(loc="best")
        if note:
            ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=7.5, color=REF, va="bottom")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".png"))
        plt.close(fig)
