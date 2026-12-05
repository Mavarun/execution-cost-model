# CUSUM on the signal edge vs on the net PnL (slice 12)

Seeds 1400-1459; frozen in `cusum_eval.IC_PROTOCOL`.

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 | control: switches |
|---|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.589 | 1.000 | -1.840 | 0.901 | 1.000 | 0.0 |
| CUSUM-S0.75 on net PnL (slice 8/10) | -0.173 | 0.283 | -0.230 | 0.810 | 0.789 | 2.0 |
| CUSUM-IC on the signal edge | -0.138 | 0.268 | -0.246 | 0.814 | 0.842 | 2.5 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe | control cost 95% CI |
|---|---|---|---|---|
| CUSUM-S0.75 on net PnL (slice 8/10) | +0.416 ± 0.097 (p = 0.000, 41/60) | +1.609 ± 0.111 (p = 0.000, 58/60) | -0.090 ± 0.016 (p = 0.000, 9/60) | [0.059, 0.122] |
| CUSUM-IC on the signal edge | +0.451 ± 0.091 (p = 0.000, 40/60) | +1.594 ± 0.113 (p = 0.000, 59/60) | -0.086 ± 0.016 (p = 0.000, 5/60) | [0.055, 0.118] |

CUSUM-IC - CUSUM-S0.75: decay post bps/day +0.036 ± 0.051 (p = 0.244, 28/60) (one-sided); control OOS Sharpe +0.004 ± 0.019 (p = 0.829, 23/60) (two-sided).

H19 (control cost CI upper end < 0.1): **False**; H20 (post-decay gain over ungated): **True**; H21 (post-decay gain over CUSUM-S0.75): **False**; recommend CUSUM-IC: **False**.
