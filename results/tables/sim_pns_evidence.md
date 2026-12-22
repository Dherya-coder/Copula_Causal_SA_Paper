## Sections 3.4-3.5 / Appendix B: PNS with evidence, Pareto examples

| figure         | evidence   | Y0                       | Y1                       | case                                               |     rho* | bounds         | bounds | rho>=0   | paper rho*   | paper bounds   | paper | rho>=0   |
|:---------------|:-----------|:-------------------------|:-------------------------|:---------------------------------------------------|---------:|:---------------|:------------------|:-------------|:---------------|:-----------------|
| fig02_case_i   | X=0        | Pareto(shape=5, scale=7) | Pareto(shape=5, scale=7) | (i) strictly increasing, then strictly decreasing  |  -0.0336 | [0.000, 0.168] | [0.000, 0.168]    | -0.0351      | [0, 0.168]     | [0, 0.168]       |
| fig03_case_ii  | X=0        | Pareto(shape=5, scale=7) | Pareto(shape=5, scale=9) | (ii) strictly decreasing, then strictly increasing |   0.1414 | [0.590, 1.000] | [0.590, 1.000]    | 0.146        | [0.590, 1]     | [0.590, 1]       |
| fig04_case_iii | X=0        | Pareto(shape=5, scale=6) | Pareto(shape=5, scale=9) | (iii) strictly increasing                          |  -3.1249 | [0.000, 1.000] | [0.590, 1.000]    | -            | [0, 1]         | [0.590, 1]       |
| fig05_case_iv  | X=0        | Pareto(shape=2, scale=7) | Pareto(shape=2, scale=6) | (iv) strictly decreasing                           |  -2.0212 | [0.000, 1.000] | [0.000, 0.360]    | -            | [0, 1]         | [0, 0.360]       |
| fig10_case_i   | X=1        | Pareto(shape=5, scale=6) | Pareto(shape=5, scale=8) | (i) strictly decreasing, then strictly increasing  |   0.6242 | [0.712, 1.000] | [0.712, 1.000]    | 0.624        | [0.712, 1]     | [0.712, 1]       |
| fig11_case_ii  | X=1        | Pareto(shape=1, scale=6) | Pareto(shape=1, scale=4) | (ii) strictly increasing, then strictly decreasing |  -0.3756 | [0.000, 0.266] | [0.000, 0.250]    | -0.376       | [0, 0.266]     | [0, 0.250]       |
| fig12_case_iii | X=1        | Pareto(shape=5, scale=7) | Pareto(shape=5, scale=6) | (iii) strictly decreasing                          | -43.8858 | [0.000, 1.000] | [0.000, 0.487]    | < -1         | [0, 1]         | [0, 0.487]       |
| fig13_case_iv  | X=1        | Pareto(shape=5, scale=7) | Pareto(shape=5, scale=9) | (iv) strictly increasing                           |   7.0699 | [0.000, 1.000] | [0.487, 1.000]    | > 1          | [0, 1]         | [0.487, 1]       |

rho* is computed exactly from Theorems 15 / 18. The manuscript values for Fig. 2 (-0.0351) and Fig. 3 (0.146) were read off a 200-point grid; the exact turning points are -0.0336 and 0.1414. All bounds agree.
