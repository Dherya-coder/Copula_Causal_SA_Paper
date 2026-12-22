"""Small helpers to write result tables (CSV + Markdown) in a uniform format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def pct_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    """'5.778% (95% CI: [3.886%, 7.586%])'."""
    return f"{100 * mean:.{digits}f}% (95% CI: [{100 * lo:.{digits}f}%, {100 * hi:.{digits}f}%])"


def num_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} (95% CI: [{lo:.{digits}f}, {hi:.{digits}f}])"


def write_table(df: pd.DataFrame, path: Path, title: str, notes: str = "") -> None:
    """Write ``df`` to ``path.csv`` and ``path.md`` and echo it to stdout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    md = f"## {title}\n\n{df.to_markdown(index=False)}\n"
    if notes:
        md += f"\n{notes.strip()}\n"
    path.with_suffix(".md").write_text(md)
    print(md)
