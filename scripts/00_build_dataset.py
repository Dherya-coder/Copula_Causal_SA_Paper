"""Section 4.1: build the analysis panel from the raw source files.

Merges the OPEC crude prices and the World Bank series in data/raw/ (see
data/README.md), computes the treatment X, and writes

    data/processed/panel.csv          all 231 country-years
    results/tables/data_summary.*     descriptive statistics of the N = 207 complete cases
"""

from __future__ import annotations

import config as cfg
from reporting import write_table

from copula_poc import data


def main() -> None:
    panel = data.build_panel()
    data.PANEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(data.PANEL_FILE, index=False)
    complete = panel.dropna(subset=data.ANALYSIS_VARS)
    print(f"Wrote {data.PANEL_FILE.relative_to(cfg.ROOT)}: {len(panel)} country-years, "
          f"{len(complete)} complete cases ({complete['year'].min()}-{complete['year'].max()})")
    desc = complete[data.ANALYSIS_VARS].describe().T.reset_index().rename(columns={"index": "variable"})
    write_table(desc.round(4), cfg.TAB_DIR / "data_summary", f"Descriptive statistics (N = {len(complete)})",
                notes="\n".join(f"* `{k}`: {v}" for k, v in data.COLUMNS.items()))


if __name__ == "__main__":
    main()
