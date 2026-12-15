# The pooled CUSUM gate when sleeves do not die together (slice 14)

Seeds 1600-1659, 4 sleeves each; frozen in `partial_eval.PARTIAL_PROTOCOL`. bps/day are book net returns after bar 2,520, out of sample and after costs.

| arm | partial: book post bps/day | partial: dead sleeve bps/day | partial: live sleeves bps/day | partial: dead on | partial: live on | staggered: book post bps/day | control: mean sleeve Sharpe | control: book Sharpe |
|---|---|---|---|---|---|---|---|---|
| ungated WF-PARTIAL book | 1.729 | -0.750 | 2.556 | 1.000 | 1.000 | -0.017 | 0.882 | 1.763 |
| CUSUM-IC per sleeve (slice 12 x 4) | 1.546 | -0.202 | 2.128 | 0.239 | 0.839 | 0.242 | 0.801 | 1.619 |
| one CUSUM-IC on the pooled edge (slice 13) | 1.332 | -0.671 | 2.000 | 0.780 | 0.780 | 0.253 | 0.842 | 1.685 |
| hybrid: pooled AND own CUSUM at 4 x ARL | 1.307 | -0.245 | 1.824 | 0.270 | 0.718 | 0.247 | 0.794 | 1.601 |

| gate - ungated | partial post bps/day (one-sided) | staggered post bps/day (one-sided) | control sleeve Sharpe | control cost 95% CI (sleeve Sharpe) |
|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | -0.184 ± 0.041 (p = 1.000, 18/60) | +0.259 ± 0.047 (p = 0.000, 44/60) | -0.081 ± 0.008 (p = 0.000, 6/60) | [0.065, 0.097] |
| one CUSUM-IC on the pooled edge (slice 13) | -0.398 ± 0.037 (p = 1.000, 2/60) | +0.271 ± 0.049 (p = 0.000, 44/60) | -0.040 ± 0.006 (p = 0.000, 7/60) | [0.028, 0.052] |
| hybrid: pooled AND own CUSUM at 4 x ARL | -0.423 ± 0.046 (p = 1.000, 7/60) | +0.264 ± 0.050 (p = 0.000, 46/60) | -0.088 ± 0.009 (p = 0.000, 2/60) | [0.070, 0.105] |

H25 per sleeve - pooled, partial (one-sided): +0.214 ± 0.041 (p = 0.000, 44/60) -> **True**.
H26 hybrid - pooled, partial (one-sided): -0.025 ± 0.027 (p = 0.826, 28/60) -> **False**.
H27 hybrid - pooled, staggered: -0.006 ± 0.015 (p = 0.664, 26/60), one-sided 95% lower bound -0.031 (margin -0.05) -> **True**.
H28 hybrid control cost CI [0.070, 0.105] (budget 0.10) -> **False**.

Recommend the hybrid over the pooled gate: **False**.
