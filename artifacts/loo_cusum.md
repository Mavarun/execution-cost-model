# A leave-one-out divergence alarm for a book whose sleeves do not die together (slice 15)

Seeds 1700-1759, 4 sleeves each; frozen in `loo_eval.LOO_PROTOCOL`. bps/day are book net returns after bar 2,520, out of sample and after costs.

| arm | partial: book post bps/day | partial: dead sleeve bps/day | partial: live sleeves bps/day | partial: dead on | partial: live on | staggered: book post bps/day | control: live on | control: mean sleeve Sharpe |
|---|---|---|---|---|---|---|---|---|
| ungated WF-PARTIAL book | 1.923 | -0.589 | 2.760 | 1.000 | 1.000 | 0.148 | 1.000 | 0.955 |
| CUSUM-IC per sleeve (slice 12 x 4) | 1.658 | -0.215 | 2.282 | 0.247 | 0.838 | 0.358 | 0.842 | 0.864 |
| one CUSUM-IC on the pooled edge (slice 13) | 1.525 | -0.490 | 2.196 | 0.797 | 0.797 | 0.355 | 0.934 | 0.923 |
| LOO divergence AND pooled on the pruned pool (slice 15) | 1.664 | -0.233 | 2.296 | 0.218 | 0.823 | 0.371 | 0.842 | 0.880 |

| gate - ungated | partial post bps/day (one-sided) | staggered post bps/day (one-sided) | control sleeve Sharpe | control cost 95% CI (sleeve Sharpe) |
|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | -0.265 ± 0.035 (p = 1.000, 9/60) | +0.210 ± 0.043 (p = 0.000, 42/60) | -0.091 ± 0.008 (p = 0.000, 4/60) | [0.076, 0.106] |
| one CUSUM-IC on the pooled edge (slice 13) | -0.398 ± 0.032 (p = 1.000, 1/60) | +0.208 ± 0.044 (p = 0.000, 47/60) | -0.032 ± 0.005 (p = 0.000, 3/60) | [0.022, 0.041] |
| LOO divergence AND pooled on the pruned pool (slice 15) | -0.259 ± 0.038 (p = 1.000, 12/60) | +0.223 ± 0.046 (p = 0.000, 46/60) | -0.075 ± 0.007 (p = 0.000, 2/60) | [0.061, 0.090] |

H29 LOO-pruned - pooled, partial (one-sided): +0.139 ± 0.035 (p = 0.000, 41/60) -> **True**.
H30 LOO-pruned - ungated, partial (one-sided): -0.259 ± 0.038 (p = 1.000, 12/60) -> **False**.
H31 LOO-pruned - pooled, staggered: +0.016 ± 0.019 (p = 0.410, 28/60), one-sided 95% lower bound -0.015 (margin -0.05) -> **True**.
H32 LOO-pruned control cost CI [0.061, 0.090] (budget 0.10) -> **True**.

Recommend LOO-pruned over the pooled gate: **True**.
