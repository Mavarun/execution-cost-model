# Slice 15 post-hoc reading (decides nothing; same seeds 1700-1759)

Partial market, book net bps/day after the break minus the ungated book's, split by sleeve:

| arm | dead sleeve part | live sleeves part | total |
|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | +0.093 | -0.358 | -0.265 |
| one CUSUM-IC on the pooled edge (slice 13) | +0.025 | -0.423 | -0.398 |
| LOO divergence AND pooled on the pruned pool (slice 15) | +0.089 | -0.348 | -0.259 |

Bars from the break to the dead sleeve's first off bar (never off = rest of the path):

| arm | median | never off | slower / faster than its own gate | Wilcoxon p |
|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | 322.0 | 0 | - | - |
| one CUSUM-IC on the pooled edge (slice 13) | 556.0 | 3 | - | - |
| LOO divergence AND pooled on the pruned pool (slice 15) | 350.0 | 0 | 36 / 20 | 0.0579 |

LOO ARL sweep (LOO CUSUM at k x 2,520; k = 4 is the frozen value):

| k | partial: LOO - ungated bps/day | p (one-sided) | partial: LOO - pooled | dead on | live on | control cost | CI upper |
|---|---|---|---|---|---|---|---|
| 4 | -0.259 | 1.000 | +0.139 | 0.218 | 0.823 | 0.075 | 0.090 |
| 8 | -0.255 | 1.000 | +0.143 | 0.264 | 0.831 | 0.052 | 0.063 |
| 16 | -0.255 | 1.000 | +0.143 | 0.332 | 0.828 | 0.043 | 0.055 |
| 32 | -0.267 | 1.000 | +0.131 | 0.389 | 0.835 | 0.040 | 0.051 |
