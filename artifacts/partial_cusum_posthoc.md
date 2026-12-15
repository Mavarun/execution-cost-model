# Slice 14 post-hoc reading (decides nothing; same seeds 1600-1659)

Partial market, book net bps/day after the break minus the ungated book's, split by sleeve:

| arm | dead sleeve part | live sleeves part | total |
|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | +0.137 | -0.321 | -0.184 |
| one CUSUM-IC on the pooled edge (slice 13) | +0.020 | -0.417 | -0.398 |
| hybrid: pooled AND own CUSUM at 4 x ARL | +0.126 | -0.549 | -0.423 |

Bars from the break to the dead sleeve's first off bar (never off = rest of the path):

| arm | median | never off | slower / faster than its own gate | Wilcoxon p |
|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | 245.0 | 1 | - | - |
| one CUSUM-IC on the pooled edge (slice 13) | 430.5 | 5 | 40 / 18 | 0.0001 |
| hybrid: pooled AND own CUSUM at 4 x ARL | 309.5 | 1 | 35 / 20 | 0.0430 |

Pooled gate, share of post-break bars a live sleeve is off: partial 0.220, control 0.075.

Hybrid own-ARL sweep (own CUSUM at k x 2,520; k = 4 is the frozen hybrid):

| k | partial: hybrid - pooled bps/day | p (one-sided) | dead on | live on | control cost | CI upper |
|---|---|---|---|---|---|---|
| 1 | -0.068 | 0.991 | 0.212 | 0.687 | 0.109 | 0.129 |
| 2 | -0.062 | 0.974 | 0.228 | 0.699 | 0.105 | 0.125 |
| 4 | -0.025 | 0.826 | 0.270 | 0.718 | 0.088 | 0.105 |
| 8 | -0.014 | 0.694 | 0.303 | 0.727 | 0.077 | 0.096 |
| 16 | -0.002 | 0.533 | 0.358 | 0.731 | 0.070 | 0.087 |
