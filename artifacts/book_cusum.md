# One CUSUM on the pooled edge of a 4-sleeve book vs a CUSUM per sleeve (slice 13)

Seeds 1500-1559, 4 sleeves each; frozen in `book_eval.BOOK_PROTOCOL`.

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: book Sharpe | control: mean sleeve Sharpe | control: on after bar 2,520 | control: switches per sleeve |
|---|---|---|---|---|---|---|---|
| ungated WF-PARTIAL book | -0.639 | 1.000 | -1.924 | 1.882 | 0.938 | 1.000 | 0.00 |
| CUSUM-IC per sleeve (slice 12 x 4) | -0.158 | 0.251 | -0.245 | 1.737 | 0.858 | 0.838 | 2.45 |
| one CUSUM-IC on the pooled edge | -0.105 | 0.126 | -0.102 | 1.791 | 0.892 | 0.924 | 2.68 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control sleeve Sharpe | control book Sharpe | control cost 95% CI (sleeve Sharpe) |
|---|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | +0.481 ± 0.050 (p = 0.000, 54/60) | +1.679 ± 0.060 (p = 0.000, 60/60) | -0.080 ± 0.008 (p = 0.000, 4/60) | -0.145 ± 0.015 (p = 0.000, 3/60) | [0.065, 0.095] |
| one CUSUM-IC on the pooled edge | +0.533 ± 0.053 (p = 0.000, 56/60) | +1.822 ± 0.064 (p = 0.000, 60/60) | -0.046 ± 0.007 (p = 0.000, 0/60) | -0.091 ± 0.014 (p = 0.000, 0/60) | [0.032, 0.060] |

Pooled - per sleeve: decay post bps/day +0.052 ± 0.024 (p = 0.017, 34/60) (one-sided); flip post bps/day +0.144 ± 0.014 (p = 0.000, 57/60) (one-sided); control sleeve Sharpe +0.034 ± 0.008 (p = 0.000, 47/60) (two-sided).

H22 (pooled control cost CI upper end < 0.1): **True**; H23 (pooled post-decay gain over ungated): **True**; H24 (pooled post-decay gain over per-sleeve gates): **True**; recommend pooled CUSUM-IC: **True**.
