# execution-cost-model

Research slice: **spread + slippage + square-root impact** costs applied to a
synthetic predictive signal. Compares **gross vs net Sharpe** and shows a
**turnover cost curve**. Not live PnL.

## Hypotheses

1. **Participation costs** - Half-spread, linear temporary slippage, and
   Almgren-style square-root impact (`eta * sigma * sqrt(participation)`) jointly price
   one-way trading costs as a fraction of notional.
2. **Net < gross** - Once any turnover occurs, net Sharpe is strictly below
   gross Sharpe for positive cost parameters.
3. **Turnover destroys edge** - Faster rebalancing (higher mean `|dw|`) raises
   mean daily cost and lowers net Sharpe along the cost curve.

## Model

| Component | Formula (one-way, return units) |
|-----------|----------------------------------|
| Half-spread | `0.5 * spread_bps / 1e4` |
| Slippage | `participation * slippage_bps / 1e4` |
| Square-root impact | `impact_coeff * sigma_daily * sqrt(participation)` |
| Participation | `|trade| / ADV` |

Gross return: `w_t * r_t`. Cost: `|dw_t| * unit_cost(dw_t)`. Net: gross - cost.

Synthetic path: latent factor drives next-bar returns; a noisy lagged signal is
EWMA-smoothed with `hold_bars` controlling turnover.

Default cost params: `spread_bps=10`, `slippage_bps=5`, `impact_coeff=0.25`, `adv_notional=1`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
# or: pip install -r requirements.txt
```

## Run

```bash
pytest
python scripts/run_cost_slice.py
python scripts/run_cost_slice.py --json --out artifacts/cost_slice.json
python scripts/run_execution_comparison.py          # calibration + schedule comparison tables
python scripts/run_execution_comparison.py --json --out artifacts/execution.json
python scripts/run_execution_comparison.py --no-frontier --no-misspec   # slice-2/3 tables only (fast)
python scripts/run_walkforward_slice.py             # slice 5: walk-forward rebalancing, deflated Sharpe, regime break (~12 s)
python scripts/run_decay_slice.py                   # slice 6 H6: trailing-performance gate under an IC decay (~2 s)
python scripts/run_vol_target_slice.py              # slice 6 H7: train-chosen vol targeting, band vs partial (~4 s)
python scripts/run_clustered_dsr.py                 # slice 6: clustered trial count for the deflated Sharpe (~5 s)
python scripts/run_cusum_slice.py                   # slice 7: CUSUM gate under an IC decay and flip (~2 s)
python scripts/run_shrunk_cusum.py                  # slice 8: CUSUM with a shrunk in-sample reference (~2 s)
python scripts/run_offcap_cusum.py                  # slice 11: shrunk CUSUM with an off-spell cap (~3 s)
python scripts/run_ic_cusum.py                      # slice 12: CUSUM on the signal edge vs on net PnL (~3 s)
python scripts/run_book_cusum.py                    # slice 13: one CUSUM on a 4-sleeve book's pooled edge vs one per sleeve (~10 s)
python scripts/run_partial_cusum.py                 # slice 14: the pooled gate under partial / staggered decays, and a hybrid gate (~15 s; --posthoc ~40 s)
python scripts/run_loo_cusum.py                     # slice 15: leave-one-out divergence alarm with a pruned pooled gate (~10 s; --posthoc ~30 s)
```

## Layout

- `src/execution_cost/costs.py` - cost primitives
- `src/execution_cost/portfolio.py` - synthetic signal + cost application
- `src/execution_cost/sensitivity.py` - turnover / hold-bars sweep
- `src/execution_cost/metrics.py` - Sharpe, turnover helpers
- `src/execution_cost/almgren_chriss.py` - AC optimal trajectory, frontier
- `src/execution_cost/simulator.py` - intraday execution simulator
- `src/execution_cost/schedules.py` - TWAP / VWAP / POV / AC schedules
- `src/execution_cost/shortfall.py` - implementation shortfall decomposition
- `src/execution_cost/calibration.py` - sqrt impact calibration on metaorders
- `src/execution_cost/comparison.py` - calibrated, out-of-sample schedule comparison
- `src/execution_cost/optimal_sqrt.py` - profile-aware mean-variance optimum under the sqrt law (SLSQP)
- `src/execution_cost/frontier.py` - SQRT-OPT vs AC at equal realised risk
- `src/execution_cost/misspecification.py` - true impact exponent != 0.5
- `src/execution_cost/volume_model.py` - fitted profile, day-factor and surge nowcasts
- `src/execution_cost/adaptive.py` - re-optimising sqrt-law policy, nowcast POV
- `src/execution_cost/adaptive_eval.py` - slice-4 harness (normal vs event days)
- `src/execution_cost/alpha.py` - persistent AR(1) alpha market (slice 5)
- `src/execution_cost/rebalance.py` - FULL / PARTIAL / no-trade BAND / PARTIAL+BAND rules
- `src/execution_cost/sharpe_stats.py` - PSR, expected max Sharpe, deflated Sharpe, effective trials, Newey-West
- `src/execution_cost/walkforward.py` - expanding-window rule selection, OOS stitching
- `src/execution_cost/walkforward_eval.py` - slice-5 pre-registered protocol and harness
- `src/execution_cost/decay_gate.py` - slice-6 trailing gate, slice-7 CUSUM gate with an ARL-derived level
- `src/execution_cost/cusum_eval.py` - slice-7 protocol (decay, flip, control) and reference-bias reading; slices 8-12 protocols
- `src/execution_cost/book_eval.py` - slice-13 book of sleeves, pooled-edge vs per-sleeve CUSUM protocol and post-hoc reading
- `src/execution_cost/partial_eval.py` - slice-14 partial / staggered decays, hybrid gate protocol and post-hoc reading
- `src/execution_cost/loo_eval.py` - slice-15 leave-one-out pruned gate protocol and post-hoc reading
- `scripts/run_walkforward_slice.py` - CLI for slice 5
- `scripts/run_adaptive_slice.py` - CLI for slice 4
- `scripts/run_cost_slice.py` - CLI for baseline + cost curve
- `scripts/run_execution_comparison.py` - CLI for the execution slice
- `.github/workflows/tests.yml` - pytest CI (py3.11 / 3.12)
- `tests/` - unit and hypothesis checks

## Slice 2 (2026-10-03): optimal execution - Almgren-Chriss, sqrt impact, IS, schedules

### What was added

| Module | Content |
|---|---|
| `almgren_chriss.py` | AC (2000) optimal trajectory (exact discrete kappa, stable sinh form), E[IS], Var[IS], efficient frontier, Monte Carlo check |
| `simulator.py` | Intraday simulator: 26 bins, U-shaped stochastic volume, ABM mid, **square-root temporary impact on interval participation** (reuses `costs.square_root_impact_cost`), linear permanent impact, common random numbers |
| `schedules.py` | TWAP, VWAP (expected profile), POV (realised volume), AC (sqrt law linearised at the TWAP rate) |
| `shortfall.py` | Perold implementation shortfall: delay / spread / temporary / permanent / timing / opportunity / fees, exact per-path identity, and a model-free split from raw fills |
| `calibration.py` | Square-root law fitted on synthetic metaorders: NLS and binned log-log WLS (statsmodels), permanent impact from post-trade moves, 70/30 out-of-sample scoring |
| `comparison.py` | Calibrate -> schedule -> evaluate on disjoint-seed days; paired differences vs TWAP; calibrated pre-trade estimate vs realised |

### Test design

- **AC correctness**: `lam=0` gives TWAP. The closed form equals an independent tridiagonal solve of `min E + lam V` and beats 200 random feasible perturbations. A 40k-path Monte Carlo matches the analytic mean (within 4 SE) and variance (3%).
- **Calibration** (ground truth: interval-level exponent 0.5, `temp_coeff=0.5`, `perm_coeff=0.25`): 20,000 full-day TWAP buys, `q = Q/ADV` log-uniform in [0.5%, 20%], daily vol in {1, 2, 3, 4}%. Observed slippage is arrival-to-VWAP net of the half-spread, normalised by vol. Analytic target for the metaorder-level temporary coefficient: `0.543` (Jensen effects of volume noise and the U-profile).
- **Comparison**: buy 2 / 5 / 10% of ADV, 4,000 simulated days, eval seed 123 vs calibration seed 0. Costs: 5 bps spread + sqrt temporary + linear permanent, all charged. AC uses the *calibrated* coefficients at urgency `kappa*T` = 1 and 3. POV rate is 1.25 x q.

### Results (`python scripts/run_execution_comparison.py`)

Calibration (train 14k / test 6k orders):

| NLS delta | binned delta (95% CI) | Y raw | Y temporary-only | permanent (95% CI) | OOS binned RMSE sqrt / power / linear |
|---|---|---|---|---|---|
| 0.550 (se 0.047) | 0.519 [0.417, 0.621] | 0.573 | 0.540 (truth 0.543) | 0.232 [0.006, 0.458] (truth 0.25) | 0.029 / 0.031 / 0.056 |

Schedules, buy 5% ADV (bps of arrival notional; paired = same simulated days):

| schedule | mean IS | std | p95 | vs TWAP (paired) | temporary | permanent | completion | pre-trade est. |
|---|---|---|---|---|---|---|---|---|
| TWAP | 29.22 ± 1.78 | 112.3 | 208.8 | 0 | 24.39 | 1.20 | 1.000 | 27.74 |
| VWAP | 28.38 ± 1.72 | 108.5 | 202.8 | **-0.83 ± 0.15** | 23.56 | 1.20 | 1.000 | 26.92 |
| AC(kT=1) | 29.14 ± 1.66 | 105.2 | 196.5 | -0.08 ± 0.13 | 24.34 | 1.20 | 1.000 | 27.70 |
| AC(kT=3) | 31.67 ± 1.21 | **76.2** | **154.1** | +2.45 ± 0.69 | 27.06 | 1.18 | 1.000 | 30.36 |
| POV(6.25%) | 29.13 ± 1.54 | 97.1 | 186.3 | -0.09 ± 0.47 | 24.42 | 1.14 | 0.982 | - |

Spread is 2.50 bps for every completed schedule. The timing component averages about +1 bps here, which is noise (SE ~1.8). At 2% / 10% ADV the VWAP saving vs TWAP is -0.53 / -1.18 bps, and the AC(kT=3) premium is +1.49 / +3.53 bps.

Reading:
- **Timing risk dominates.** The std of IS (~110 bps) is about 4x the mean cost for a full-day order in a 2%-vol stock. Mean-cost rankings are only resolvable with paired (common-random-number) comparisons.
- **VWAP beats TWAP slightly but significantly** under U-shaped volume. Concave impact rewards trading where liquidity is.
- **Urgent AC buys risk reduction.** At kT=3 it pays +2.45 bps of impact to cut IS std by 32% and p95 by 55 bps. That is the AC efficient-frontier trade-off, reproduced under the (non-linear) sqrt simulator.
- **POV** adapts to realised volume and finishes early (lower std). It left 1.8% unfilled on low-volume days, which is charged as opportunity cost.
- **The calibrated pre-trade model is accurate out of sample.** Estimates sit within 0.6 bps (under 1.5%) of the realised spread + temporary + permanent cost at all three sizes. Without netting out permanent impact, the raw sqrt coefficient double-counted about 1.3 bps.

### Weaknesses (honest)

- Everything is a synthetic simulator, and the "true" impact law is the one the simulator implements. Calibration recovering it is a consistency check, not evidence about real markets. There is no real tape, queue dynamics, venue fees or adverse selection.
- **Permanent impact is barely identified.** Its CI spans roughly 0 to 2x the truth, because a full day of price noise sits on the post-trade move. Order-level OOS MSE barely separates sqrt from linear (0.310 vs 0.313); only binned means do.
- AC is solved for *linear* impact and mapped from the sqrt law at the TWAP rate. It does not know the intraday volume profile, which is why AC(kT=1) is not costlier than TWAP. *(Slice 3 adds the nonlinear, profile-aware optimiser.)*
- POV is idealised: it sees current-interval volume without lag. *(Slice 3 adds an implementable lag-1 POV.)*
- Single stock, single day horizon, constant intraday vol, no intraday vol smile, no cross-impact.
- The first-slice limits still apply to the portfolio-level Sharpe analysis (full-sample stats, synthetic factor).

## Slice 15 (2026-12-17): a leave-one-out alarm names the dead sleeve and beats the pooled gate, but still not doing nothing

Slice 14's weakness: after one sleeve of four dies, every gate tested earns less than no gate, because false alarms
on the live sleeves cost more than stopping the dead one saves. "What is needed is an alarm that can tell *which*
sleeve diverged from the others ... A leave-one-out test is the next protocol." Slice 15 runs it on slice 14's book
(same sleeves, markets, costs, WF-PARTIAL and CUSUM ARL 2,520 on a 1,260-bar reference; only the seeds are new).

- `decay_gate.loo_divergence_states`: per sleeve, a two-sided CUSUM on d_j = edge_j minus the mean of the other
  three edges, testing "no divergence" (mean 0) against "sleeve j dead while the others live" (mean minus the
  others' alive edge), alarm level from the Siegmund ARL at 4 x 2,520. A common decay leaves d_j in place.
- `decay_gate.loo_pruned_gate_states`: sleeve j trades while its LOO gate is on *and* slice 13's pooled CUSUM,
  computed on the pool without the LOO-off sleeves (`pruned_pooled_record`), is on.
- One design choice was made on dev seeds 9021-9030 before any fresh seed ran, and is disclosed: d_j is centred at
  0, not at its reference mean. The estimated mean's standard error (~0.028 sd) is as large as the drift the
  alarm is solved for (~0.03), and ref-centring kept a control sleeve on only 0.728 of the time on the dev seeds
  (control cost CI upper 0.208) against 0.857 (0.093).

Frozen in `loo_eval.LOO_PROTOCOL` and pushed before fresh seeds 1700-1759 (asset seeds 17000-17593) ran:

- **H29:** LOO-pruned beats the pooled gate on the partial book (one-sided paired t, 5%).
- **H30:** LOO-pruned beats doing nothing on the partial book (one-sided, 5%). Slice 14 found no gate that does.
- **H31:** LOO-pruned is non-inferior to the pooled gate on the staggered book (one-sided 95% lower bound above
  -0.05 bps/day).
- **H32:** LOO-pruned's control cost in mean sleeve Sharpe has a 95% CI upper end below 0.10.
- LOO-pruned replaces the pooled gate only if H29, H31 and H32 pass; the README may say a gate beats no gate after a
  lone death only if H30 passes. **Expectation** from the dev seeds (optimistic, since the centring was chosen
  there): H29 fails, H30 fails, H31 fails narrowly, H32 passes.

Run: `python scripts/run_loo_cusum.py` (~10 s; `artifacts/loo_cusum.md`). Every bps/day figure is the book's net
return after bar 2,520: out of sample (walk-forward fold choices) and after slice 1's costs.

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

**LOO-pruned is recommended over the pooled gate (H29, H31, H32 pass), but no gate beats doing nothing after a lone
sleeve death (H30 fails).**
- LOO-pruned stops the dead sleeve (on 0.218 of the time vs 0.797 for the pooled gate) and keeps the live sleeves on
  a little more (0.823 vs 0.797). That is +0.139 bps/day over the pooled gate on the partial book.
- It is level with plain per-sleeve gates on the partial book (-0.259 vs -0.265 bps/day against ungated) at a lower
  control cost (CI 0.061-0.090 vs 0.076-0.106), and it keeps the common-decay protection (staggered +0.223).
- Its control cost is still over twice the pooled gate's (0.022-0.041).
- The expectation was wrong on H29 and H31 (it said both fail): 10 dev seeds were too few to read a +0.14 bps/day
  effect. The package default (no gate) is unchanged.

### Post-hoc reading (decides nothing; `python scripts/run_loo_cusum.py --posthoc`, `artifacts/loo_cusum_posthoc.md`)

| arm | dead sleeve part | live sleeves part | total |
|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | +0.093 | -0.358 | -0.265 |
| one CUSUM-IC on the pooled edge (slice 13) | +0.025 | -0.423 | -0.398 |
| LOO divergence AND pooled on the pruned pool (slice 15) | +0.089 | -0.348 | -0.259 |

| arm | median | never off | slower / faster than its own gate | Wilcoxon p |
|---|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | 322.0 | 0 | - | - |
| one CUSUM-IC on the pooled edge (slice 13) | 556.0 | 3 | - | - |
| LOO divergence AND pooled on the pruned pool (slice 15) | 350.0 | 0 | 36 / 20 | 0.0579 |

| k | partial: LOO - ungated bps/day | p (one-sided) | partial: LOO - pooled | dead on | live on | control cost | CI upper |
|---|---|---|---|---|---|---|---|
| 4 | -0.259 | 1.000 | +0.139 | 0.218 | 0.823 | 0.075 | 0.090 |
| 8 | -0.255 | 1.000 | +0.143 | 0.264 | 0.831 | 0.052 | 0.063 |
| 16 | -0.255 | 1.000 | +0.143 | 0.332 | 0.828 | 0.043 | 0.055 |
| 32 | -0.267 | 1.000 | +0.131 | 0.389 | 0.835 | 0.040 | 0.051 |

- **The loss is still on the live sleeves.** LOO-pruned recovers as much on the dead sleeve as per-sleeve gates do
  (+0.089 of a possible +0.147 bps/day of book), but the live sleeves give back -0.348.
- **LOO finds the dead sleeve about as fast as its own gate** (median 350 vs 322 bars, p = 0.058) and much faster
  than the pooled gate (556).
- **No LOO alarm rate beats doing nothing.** Raising the ARL factor from 4 to 32 cuts the control cost from 0.075
  to 0.040 but leaves the partial book 0.255-0.267 bps/day behind ungated, and the live sleeves stay about 0.83 on
  at every k, so their off time is not mainly LOO false alarms (the pooled part's share was not measured
  separately).

### Assumptions and limits

- The sleeves trade one signal family with equal alive edges, so zero-centring is exact here. Sleeves whose edges
  differ by design would need the reference mean, and slice 15 shows that estimate is too noisy at 1,260 bars.
- Independent sleeve noise; a dead sleeve's IC drops to exactly 0; one partial pattern (1 of 4) and one stagger.
- Same synthetic AR(1) alpha and cost model as slices 5-14, 60 seeds; the post-hoc sweep reuses them.

### Weaknesses / next

- Still no gate beats doing nothing after a lone sleeve death: the live sleeves lose about 0.35 bps/day of book to
  off time that no alarm rate removes. The next test should price the exit and re-entry trades themselves (does a
  slower re-entry or a partial de-risk instead of a full stop keep the live sleeves' edge?).
- Correlated sleeves, unequal alive edges and a real multi-asset tape are still untested.

## Slice 14 (2026-12-15): when one sleeve dies, the pooled gate loses money and a hybrid gate does not fix it

Slice 13 recommended one CUSUM on a 4-sleeve book's pooled edge, assuming the signal family dies on every sleeve at
once. Its weakness: "a partial decay is the natural next protocol, since there a pooled gate could switch off live
sleeves or miss the dead one". Slice 14 runs that protocol on slice 13's book (unchanged sleeves, costs, WF-PARTIAL,
CUSUM ARL 2,520 with a 1,260-bar reference). It also tests one remedy fixed in advance:
`decay_gate.hybrid_gate_states`. A sleeve trades only while the pooled gate is on *and* its own IC CUSUM is on. The
own alarm runs at ARL 4 x 2,520, a Bonferroni-style split because the sleeve now has two ways to false-alarm.
Markets:
- **partial:** sleeve 0's IC goes 0.10 -> 0 at bar 2,520, and sleeves 1-3 never decay.
- **staggered:** sleeve k decays at 2,520 + 378k.
- **control:** no sleeve decays.

Everything was frozen in `partial_eval.PARTIAL_PROTOCOL` and pushed before fresh seeds 1600-1659 (asset seeds
16000-16593) ran:

- **H25** (reported): after a partial decay, the pooled gate earns less book net bps/day than per-sleeve gates
  (one-sided paired t, 5%).
- **H26:** the hybrid beats the pooled gate on the partial book (one-sided, 5%).
- **H27:** the hybrid is non-inferior to the pooled gate on the staggered book (one-sided 95% lower bound above
  -0.05 bps/day).
- **H28:** the hybrid's control cost in mean sleeve Sharpe has a 95% CI upper end below 0.10 (slice 13's budget).
- The hybrid replaces the pooled gate only if H26, H27 and H28 all pass. **Expectation** from dev seeds 9011-9020
  (run once, nothing tuned): H25 passes, H26 fails, H27 passes, H28 is a coin flip, so the hybrid is not
  recommended.

Run: `python scripts/run_partial_cusum.py` (~15 s; `artifacts/partial_cusum.md`). Every bps/day figure is the book's
net return after bar 2,520: out of sample (walk-forward fold choices) and after slice 1's costs.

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

**The hybrid is not recommended (H26 and H28 fail), and slice 13's pooled gate is wrong for a partial decay.**
- The expectation held on all four hypotheses.
- After one sleeve dies, every gate earns less than no gate at all. The pooled gate costs 0.398 bps/day against the
  ungated book (better on only 2 of 60 seeds), and per-sleeve gates cost 0.184.
- The pooled gate keeps the dead sleeve on 0.780 of the time, and it switches the live sleeves off 0.220 of the time.
- The hybrid does stop the dead sleeve (on 0.270 of the time), but its extra alarms cut the live sleeves to 0.718 on.
- On the staggered book all three gates are level (+0.259 to +0.271 bps/day over ungated). There the hybrid is
  non-inferior to the pooled gate, but it misses the control budget (CI upper 0.105).
- Slice 13's recommendation stands only for books whose sleeves die together. The package default (no gate) is
  unchanged.

### Post-hoc reading (decides nothing; `python scripts/run_partial_cusum.py --posthoc`, `artifacts/partial_cusum_posthoc.md`)

| arm | dead sleeve part | live sleeves part | total |
|---|---|---|---|
| CUSUM-IC per sleeve (slice 12 x 4) | +0.137 | -0.321 | -0.184 |
| one CUSUM-IC on the pooled edge (slice 13) | +0.020 | -0.417 | -0.398 |
| hybrid: pooled AND own CUSUM at 4 x ARL | +0.126 | -0.549 | -0.423 |

| k | partial: hybrid - pooled bps/day | p (one-sided) | dead on | live on | control cost | CI upper |
|---|---|---|---|---|---|---|
| 1 | -0.068 | 0.991 | 0.212 | 0.687 | 0.109 | 0.129 |
| 2 | -0.062 | 0.974 | 0.228 | 0.699 | 0.105 | 0.125 |
| 4 | -0.025 | 0.826 | 0.270 | 0.718 | 0.088 | 0.105 |
| 8 | -0.014 | 0.694 | 0.303 | 0.727 | 0.077 | 0.096 |
| 16 | -0.002 | 0.533 | 0.358 | 0.731 | 0.070 | 0.087 |

- **The loss is on the live sleeves.** Against the ungated book, each gate's gain on the dead sleeve (at most +0.137
  bps/day of book) is smaller than what its false alarms cost the three live sleeves (-0.321 to -0.549). The dead
  sleeve is a quarter of the book and earns -0.750 bps/day ungated.
- **The pooled gate finds the dead sleeve late.** Its median delay is 430.5 bars, against 245 for the sleeve's own
  gate. It is slower on 40 seeds (Wilcoxon p < 0.001) and never switches off on 5. Meanwhile the dead sleeve drags
  the pooled edge down, so the gate's off time on live sleeves nearly triples (0.075 on control, 0.220 after a partial
  decay).
- **No own-ARL factor rescues the hybrid.** Over k = 1 to 16, the hybrid stays behind the pooled gate on the partial
  book (-0.068 to -0.002), and only k >= 8 meets the control budget.

### Assumptions and limits

- The sleeves' noise is independent, and a dead sleeve's IC drops to exactly 0. A slow fade or a flip on one sleeve
  is not tested.
- One partial pattern (1 of 4 dead) and one stagger (378 bars). Each sleeve trades at unit notional with its own
  costs.
- Same synthetic AR(1) alpha and cost model as slices 5-13, with 60 seeds. The post-hoc sweep reuses those seeds.

### Weaknesses / next

- No gate tested here beats doing nothing when only one sleeve of four dies. The cost of false alarms on live
  sleeves dominates, so what is needed is an alarm that can tell *which* sleeve diverged from the others, not a
  stricter per-sleeve alarm. A leave-one-out test is the next protocol: each sleeve's edge minus the mean of the
  others. Slice 15 ran it: it beats the pooled gate but still not doing nothing.
- Correlated sleeves and a real multi-asset tape are still untested.

## Slice 13 (2026-12-10): one CUSUM on the edge pooled across a 4-sleeve book - faster, cheaper, recommended

Slice 12's post-hoc reading said the IC CUSUM is slow because one asset's alive edge is tiny (a per-bar Sharpe
below 0.1 against an ARL of 2,520 bars), and named the next step: pool several edges. Slice 13 builds a book of 4
sleeves per seed. Each sleeve is slice 12's market, costs and WF-PARTIAL strategy unchanged, on its own asset seed
(`10 * seed + k`), with equal capital. The signal family decays (or flips) at bar 2,520 on all four at once.
`decay_gate.pooled_ic_record` averages the four per-bar edges; one CUSUM on it (same ARL target and reference
window, no shrink) switches every sleeve. The comparator is slice 12's gate run on each sleeve separately. Frozen in
`book_eval.BOOK_PROTOCOL` and pushed before fresh seeds 1500-1559 (asset seeds 15000-15593) ran:

- **H22:** the pooled gate's control cost, in mean sleeve OOS net Sharpe (the single-asset units of slices
  10-12), has a 95% CI upper end below 0.10.
- **H23:** it beats the ungated book on post-decay net bps/day (one-sided paired t, 5%).
- **H24** (reported, the speed claim): it beats the per-sleeve gates on post-decay net bps/day (one-sided, 5%).
- Recommended only if H22 and H23 pass. **Expectation** from dev seeds 9001-9010: all three pass (dev pooled
  control cost 0.021, per-sleeve 0.113).

Run: `python scripts/run_book_cusum.py` (~10 s; `artifacts/book_cusum.md`).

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

**All three pass; the pooled gate is recommended for a book whose sleeves share one signal family.** It costs
0.046 sleeve Sharpe on the control (CI 0.032-0.060), well inside the CI-bounded budget (slice 12's single-asset
gate missed it; the per-sleeve gates here clear it narrowly, CI upper 0.095), and it earns +0.533 bps/day after a decay over the ungated book (p < 0.001). Against the per-sleeve gates
it gains +0.052 bps/day after a decay (p = 0.017) and +0.144 after a flip, and it costs 0.034 less Sharpe on the
control. The expectation held, though the dev seeds understated the pooled control cost (0.021 vs 0.046). In
book Sharpe the pooled gate still costs 0.091 of 1.882. The package default (no gate) is unchanged: the gate is an
opt-in overlay (`pooled_ic_record` + `cusum_gate_states`).

### Post-hoc reading (decides nothing; `book_eval.pooled_reading`)

| K sleeves | control cost (sleeve Sharpe) | CI upper end | post-decay gain over ungated (bps/day) | decay: on post |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.079 | 0.110 | 0.372 | 0.246 |
| 2 | 0.070 | 0.094 | 0.489 | 0.171 |
| 4 | 0.046 | 0.060 | 0.533 | 0.126 |
| 8 | 0.025 | 0.032 | 0.530 | 0.080 |

- **The gain is the drift, as designed.** The pooled edge's alive per-bar Sharpe is 2.00x a single sleeve's
  (sqrt(4)), so after the decay the pooled gate switches off a median 136 bars after the break against 266 for the
  median sleeve's own gate (faster on 54 seeds, slower on 6, Wilcoxon p < 0.001).
- **More sleeves cut the control cost steadily; the decay gain saturates by K = 4.** K = 1 is slice 12's gate on
  these seeds and misses the budget again (CI upper 0.110).

### Assumptions and limits

- The sleeves' noise is independent and the family dies at the same bar on every sleeve. Correlated sleeves give
  less than sqrt(K); a decay that hits one sleeve only is diluted by the others and detected later, or never.
- Each sleeve trades at unit notional with its own costs, so pooling changes no trade size; one shared gate also
  means all sleeves exit together, which a real book would have to pay for in market impact if the sleeves
  shared liquidity.
- Same synthetic AR(1) alpha, one break shape at a known bar, 60 seeds; the K sweep is post-hoc on the same seeds.

### Weaknesses

- Not tested: correlated sleeves, staggered or partial decays (one sleeve dying while the others live), and a
  real multi-asset tape. A partial decay is the natural next protocol, since there a pooled gate could switch off
  live sleeves or miss the dead one. Slice 14 ran it: after a partial decay the pooled gate loses money.
- Book Sharpe cost (0.091) is still about 5% of the ungated book; whether that is worth +0.53 bps/day after a
  decay depends on how often families die, which this synthetic study cannot say.

## Slice 12 (2026-12-05): a CUSUM on the signal's edge instead of the net PnL - not faster, not recommended

Slice 11's post-hoc reading named the binding constraint: the CUSUM's detection delay at an ARL of 2,520 bars, so a
faster detector of the decay itself, not another re-entry rule, would have to change. Slices 7-11 all watched the
shadow net PnL: the edge of a smoothed, costed position, with an alive reference taken from the first fold's
in-sample net (optimistic, hence slice 8's shrink). Slice 12 watches a different statistic. `decay_gate.ic_record`
is the per-bar edge of the unsmoothed desired position, `target[t] * r[t] / vol[t]`. It has the same timing, no gate
feedback and no selection bias in its reference, and its mean is proportional to the IC. The CUSUM, ARL target and
reference window are unchanged, and there is no shrink. Frozen in `cusum_eval.IC_PROTOCOL` before fresh seeds
1400-1459 ran:

- **H19:** CUSUM-IC's control cost, as the upper end of its 95% CI, is below 0.10 Sharpe (slice 11's budget rule).
- **H20:** it beats ungated on post-decay net bps/day (one-sided paired t, 5%).
- **H21** (reported): it beats CUSUM-S0.75 on post-decay net bps/day (one-sided paired t, 5%).
- Recommended only if H19 and H20 pass. **Expectation** from dev seeds 1-10: H19 fails (dev cost 0.144), H20
  passes, H21 borderline.

Run: `python scripts/run_ic_cusum.py` (~3 s; `artifacts/ic_cusum.md`).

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

**H20 passes, H19 and H21 fail; CUSUM-IC is not recommended.** It protects against the decay as well as the PnL gate
(+0.451 bps/day over ungated, p < 0.001), but its control cost is 0.086 Sharpe with a CI of 0.055-0.118, over the
budget. Against CUSUM-S0.75 it gains +0.036 bps/day after the decay (p = 0.244) and is level on control. The
two statistics give almost the same gate. The expectation held, though the dev seeds overstated the control cost
(0.144 vs 0.086). The package default (no gate) is unchanged, and no gate tested so far passes the CI-bounded
budget.

### Post-hoc reading (decides nothing; `cusum_eval.ic_vs_pnl_reading`)

| statistic | reference per-bar Sharpe | OOS per-bar Sharpe (control) | reference above OOS | per-bar Sharpe after the break (decay) | off-sum drift after the break |
| --- | ---: | ---: | ---: | ---: | ---: |
| net PnL, shrink 0.75 | 0.054 | 0.058 | 21/60 | -0.013 | 0.038 |
| signal edge (ic_record) | 0.083 | 0.086 | 32/60 | +0.004 | 0.045 |

- **The edge is the cleaner statistic,** about 1.5x the per-bar Sharpe. Its reference is unbiased (above the OOS
  level on 32/60 seeds), as the design meant.
- **Costs give the PnL gate an extra push that cancels this.** After the break the costed PnL turns negative
  while the edge only falls to about zero. The off-sum's drift after the break is therefore only 1.2x larger on
  the edge. Paired detection delays do not differ: the IC gate is faster on 29 seeds and slower on 25
  (Wilcoxon p = 0.35). The PnL gate was already off at the break, after an earlier false alarm, on 13 seeds and the
  IC gate on 7. The two gates agree on 83% of control bars.
- So swapping the input buys little at this ARL. The delay comes from the alive edge being small: a daily
  Sharpe below 0.1 per bar, against an ARL of 2,520 bars. A faster detector would need either a shorter ARL (more
  control cost) or a statistic with a larger alive-to-dead gap, for example several signals' edges pooled.

### Weaknesses

- One statistic swap, the same synthetic AR(1) alpha, one break shape at a known bar. A single-asset edge is
  the noisiest case; pooling edges across assets or signals, the natural next step, was tested in slice 13 (above).
- The detection-delay comparison is post-hoc and censored by gates already off at the break.

## Slice 11 (2026-11-24): an off-spell cap fixes the control cost but loses the decay protection

Slice 10 recommended CUSUM-S0.75 on a point estimate whose 95% CI (0.060-0.133) straddles the 0.10 budget, and named
its weakness: a budget rule should bound the CI, not the mean. Its control cost comes from false off-spells of a
median 440 bars. Slice 9 shortened them by lowering the re-entry level and lost the decay protection. Slice 11 caps
an off-spell instead: `CusumGateParams.max_off` = 126 (about a quarter of the median spell, fixed a priori). After
126 bars off, the gate switches on with both sums reset and has to re-detect at the full h, so the bar for switching
on on evidence never drops. Frozen in `cusum_eval.OFFCAP_PROTOCOL` before fresh seeds 1300-1359 ran:

- **H16:** the capped gate's control cost, as the upper end of its 95% CI, is below 0.10 Sharpe.
- **H17:** it beats ungated on post-decay net bps/day (one-sided paired t, 5%).
- **H18** (reported): it keeps at least half the uncapped gate's post-decay gain on the same seeds.
- Recommended over CUSUM-S0.75 only if H16 and H17 pass. Dev runs on seeds 1-5 passed both, so the
  **expectation** was H16 and H17 pass (H17 narrowly).

Run: `python scripts/run_offcap_cusum.py` (~3 s; `artifacts/offcap_cusum.md`).

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 | control: switches |
|---|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.481 | 1.000 | -1.679 | 0.958 | 1.000 | 0.0 |
| CUSUM-S0.75 (slice 8/10) | -0.197 | 0.264 | -0.296 | 0.873 | 0.815 | 1.9 |
| CUSUM-S0.75-C126 | -0.419 | 0.839 | -1.305 | 0.935 | 0.958 | 2.4 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe | control cost 95% CI |
|---|---|---|---|---|
| CUSUM-S0.75 (slice 8/10) | +0.283 ± 0.095 (p = 0.002, 37/60) | +1.383 ± 0.124 (p = 0.000, 56/60) | -0.085 ± 0.015 (p = 0.000, 2/60) | [0.054, 0.115] |
| CUSUM-S0.75-C126 | +0.061 ± 0.043 (p = 0.081, 33/60) | +0.374 ± 0.059 (p = 0.000, 49/60) | -0.023 ± 0.008 (p = 0.007, 14/60) | [0.007, 0.039] |

**H16 passes, H17 and H18 fail; the cap is not recommended.** The control cost falls to 0.023 Sharpe (CI 0.007-0.039),
but the post-decay gain is +0.061 bps/day (p = 0.081, 33/60), about a fifth of the uncapped gate's +0.283. The
expectation was wrong on H17: five dev seeds were too few. On these seeds the uncapped CUSUM-S0.75 also misses a
CI-bounded budget (CI 0.054-0.115), so under slice 11's stricter rule no gate tested so far is recommended. The package
default (no gate) is unchanged.

### Post-hoc reading (decides nothing; `cusum_eval.capped_redetection`)

- **The cap trades one failure for the other, like slice 9.** After a real decay the capped gate re-enters 3.17 times
  per seed (0.68 uncapped), and each false on-spell lasts a median 428 bars before the full-h CUSUM fires again. With
  126 bars off for every ~430 on, it is on 84% of post-decay bars. The same re-detection delay that makes false
  off-spells long makes false on-spells long.
- So neither a lower re-entry level nor a cap can fix both: the CUSUM's detection delay at an ARL of 2,520 bars is the
  binding constraint. A faster detector of the decay itself, not a re-entry rule, is what would need to change.

### Weaknesses

- One cap (126), the same synthetic AR(1) alpha and one break shape at a known bar.

## Slice 10 (2026-11-20): the shrunk gate on 60 fresh seeds passes, narrowly

Slice 9 found two 20-seed estimates of slice 8's gate (CUSUM-S0.75) control cost that disagree: 0.172 and 0.051 Sharpe.
Slice 10 re-runs slice 8's arms unchanged on 60 fresh seeds (1200-1259), three times the power, and decides on those
seeds alone (`cusum_eval.POOLED_PROTOCOL`, frozen before the run). H14: the control costs less than 0.10 Sharpe. H15:
post-decay gain over ungated (one-sided, 5%). The gate is recommended only if both pass. `CusumGateParams` defaults
do not change in this slice either way.

Run: `python scripts/run_pooled_cusum.py` (~3 s; `artifacts/pooled_cusum.md`).

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 |
|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.691 | 1.000 | -1.966 | 0.919 | 1.000 |
| CUSUM (slice 7) | -0.155 | 0.206 | -0.263 | 0.790 | 0.673 |
| CUSUM-S0.75 (slice 8) | -0.170 | 0.261 | -0.301 | 0.823 | 0.771 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe |
|---|---|---|---|
| CUSUM (slice 7) | +0.535 ± 0.102 (p = 0.000, 44/60) | +1.703 ± 0.118 (p = 0.000, 57/60) | -0.129 ± 0.019 (p = 0.000, 5/60) |
| CUSUM-S0.75 (slice 8) | +0.521 ± 0.097 (p = 0.000, 39/60) | +1.665 ± 0.119 (p = 0.000, 56/60) | -0.096 ± 0.018 (p = 0.000, 5/60) |

**H14 and H15 pass, so the protocol recommends CUSUM-S0.75, but only narrowly.** The control cost is 0.096 Sharpe, and its
95% CI (0.060-0.133) contains the 0.10 budget. The post-decay gain is +0.521 bps/day (p < 0.001, 39/60). The
recommended setting is `CusumGateParams(shrink=0.75)`. The package default (no gate) is unchanged.

### Post-hoc reading (decides nothing; `cusum_eval.control_cost_by_seed_set`)

| seed set | control cost (Sharpe) | seeds |
| --- | ---: | ---: |
| slice 8 (1000-1019) | 0.172 ± 0.039 | 20 |
| slice 9 (1100-1119) | 0.051 ± 0.017 | 20 |
| slice 10 (1200-1259) | 0.096 ± 0.018 | 60 |
| all 100 | 0.102 ± 0.014 | 100 |

- Across all 100 seeds that have tested this gate, the cost is 0.102, just over the budget. The three
  sets differ more than chance would explain (one-way ANOVA p = 0.024). The slice-10 pass therefore depends
  on which 60 seeds were drawn: the honest reading is "at the budget", not "under it".
- On the slice-10 seeds the gate is off 18% of control bars: 71 false alarms, a
  median off-spell of 440 bars. Slice 9 showed that lowering the re-entry level trades this
  for losing the decay protection.

### Weaknesses

- A point-estimate budget rule with a CI that straddles it. A future rule should bound the CI, not the mean.
- The same synthetic AR(1) alpha and one break shape at a known bar.

## Slice 9 (2026-11-20): a faster re-entry level for the shrunk CUSUM gate

Slice 8's post-hoc reading found the control cost came from off-spells of about 500 bars, because switching back
on needed the same level h. Slice 9 changes only that: `CusumGateParams.on_frac` = 0.25, so the gate re-enters at
0.25 x h. Shrink stays at 0.75. The value was fixed a priori from slice 8's reading (spells about 4x shorter, so a
~6% off share) before any slice-9 seed was run (`cusum_eval.REENTRY_PROTOCOL`, seeds 1100-1119, pinned disjoint from
every earlier protocol). H12: the control costs less than 0.10 net Sharpe. H13: the gate still beats ungated after a
decay (one-sided, 5%). Recommended only if both pass.

Run: `python scripts/run_reentry_cusum.py` (~2 s; `artifacts/reentry_cusum.md`).

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 | control: switches |
|---|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.669 | 1.000 | -1.903 | 0.930 | 1.000 | 0.0 |
| CUSUM-S0.75 (slice 8) | -0.317 | 0.320 | -0.378 | 0.879 | 0.857 | 1.1 |
| CUSUM-S0.75-R0.25 | -0.643 | 0.833 | -1.262 | 0.916 | 0.980 | 1.6 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe |
|---|---|---|---|
| CUSUM-S0.75 (slice 8) | +0.352 ± 0.212 (p = 0.057, 13/20) | +1.526 ± 0.262 (p = 0.000, 20/20) | -0.051 ± 0.017 (p = 0.009, 1/20) |
| CUSUM-S0.75-R0.25 | +0.026 ± 0.095 (p = 0.393, 8/20) | +0.641 ± 0.216 (p = 0.004, 14/20) | -0.014 ± 0.005 (p = 0.018, 1/20) |

**H12 passes, H13 fails; fast re-entry is not recommended and the gate stays off.** The control cost falls to 0.014
Sharpe, but the decay protection is gone. The post-decay gain is +0.026 bps/day (p = 0.393, 8/20), and the gate is on
for 83% of post-decay bars, against 32% for slice 8's gate on the same seeds. The flip gain shrinks from +1.526 to
+0.641 bps/day.

### Post-hoc reading (decides nothing; `cusum_eval.decay_reentries`, `control_off_spells`)

- **Asymmetric levels move the problem rather than solve it.** After a real decay, the fast gate switches back on
  63 times across the 20 seeds (3.15 per seed, against 0.55 at full h). Each false on-spell lasts a median 437 bars,
  because switching back off still needs the full h. A gate that is quick to forgive is slow to notice again.
- **Slice 8's control cost depends heavily on the seeds.** On these seeds the slice-8 gate (CUSUM-S0.75) costs only
  0.051 Sharpe, inside the budget. Its false alarms fall to 13 (one per 5,815 OOS bars, against 37 on slice 8's
  seeds 1000-1019), and its off share is 10% (25% there). Slice 8's H10 failure stands as tested, but the two 20-seed
  estimates of the same gate's cost differ by 0.12 Sharpe (0.172 ± 0.039 vs 0.051 ± 0.017), more than their standard
  errors suggest. A future gate decision needs more control seeds or a pooled estimate, not another single 20-seed run.
- The next idea worth pre-registering is a re-entry that does not lower the bar to switch on, such as a cap on the
  off-spell length with a re-check. It is not tried here.

### Weaknesses

- on_frac 0.25 was a single a-priori value. Nothing between 0.25 and 1 was tried, and the post-hoc reading suggests
  that no single level fixes both failure modes.
- The same synthetic AR(1) alpha, one break shape at a known bar, 20 seeds.

## Slice 8 (2026-11-19): shrinking the CUSUM's optimistic reference

Slice 7's post-hoc reading found the CUSUM's alive reference (the first fold's in-sample net) overstated the OOS
level by about a third. Slice 8 changes only that: `CusumGateParams.shrink` = 0.75, fixed from slice 7's OOS/reference
ratio before any slice-8 seed was run (`cusum_eval.SHRINK_PROTOCOL`, seeds 1000-1019, disjoint from every earlier
protocol). H10: the shrunk gate costs less than 0.10 net Sharpe on the no-break control. H11: it still beats ungated
after a decay (one-sided, 5%). Recommended only if both pass.

**Correction to slice 7:** its seeds (900-919) were described as fresh, but slice 6's vol-target study (H7) had
already used them for the same no-break market. No CUSUM setting was chosen from that study, so slice 7's tests stand,
but the "fresh" claim was wrong. A test now pins slice 8's seeds against every earlier protocol.

Run: `python scripts/run_shrunk_cusum.py` (~2 s; `artifacts/shrunk_cusum.md`).

| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 |
|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.571 | 1.000 | -1.665 | 0.878 | 1.000 |
| CUSUM (slice 7) | -0.213 | 0.189 | -0.225 | 0.665 | 0.641 |
| CUSUM-S0.75 | -0.247 | 0.217 | -0.216 | 0.706 | 0.698 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe |
|---|---|---|---|
| CUSUM (slice 7) | +0.358 ± 0.150 (p = 0.014, 13/20) | +1.440 ± 0.166 (p = 0.000, 19/20) | -0.213 ± 0.044 (p = 0.000, 2/20) |
| CUSUM-S0.75 | +0.324 ± 0.140 (p = 0.016, 13/20) | +1.449 ± 0.169 (p = 0.000, 19/20) | -0.172 ± 0.039 (p = 0.000, 2/20) |

**H10 fails, H11 passes; the shrunk gate is not recommended and ships off.** Shrinking cuts the control cost from
0.213 to 0.172 Sharpe, still well over the 0.10 budget, and keeps the post-decay gain (+0.324 bps/day,
p = 0.016). The slice-7 gate reproduces on these seeds (control cost 0.213).

### Post-hoc reading (decides nothing; `cusum_eval.control_off_spells`)

On the control, shrinking does what it was meant to: false alarms fall from 50 to 37 (one per 1,512 -> 2,043
OOS bars, near the 2,520 target). But each false alarm keeps the gate off for a mean 506 bars (median 345),
because switching back on needs the same level h while the on-sum climbs only by (true level - midpoint) per bar.
So the gate is still off 25% of the time when nothing is wrong. Fixing the reference alone cannot meet the
budget; a faster re-entry rule (a lower on-level, or a cap on off-spells) is the next thing to pre-register.

### Weaknesses

- Shrink 0.75 was set from one post-hoc ratio on 20 seeds; it was not tuned on these seeds, but nothing else was tried.
- Off-spells that are still open at the end are cut there, so spell lengths are a lower bound.
- The same synthetic AR(1) alpha, one break shape at a known bar, 20 seeds.

## Slice 7 (2026-11-19): a sequential CUSUM gate, and an alpha that flips sign

Slice 6 named two next steps: a sequential gate that needs more evidence to switch back on than a trailing mean,
and an alpha whose IC flips sign instead of fading to zero. Both are tested here under a protocol frozen in
`cusum_eval.CUSUM_PROTOCOL` and committed before any of its seeds (900-919; not fresh after all, see slice 8) was run.

### What was added

- `decay_gate.cusum_gate_states`: a two-sided Page CUSUM on the shadow net return, testing "alive" (the
  reference mean) against "dead" (zero). Separate off and on sums give hysteresis; each switch resets both.
- `decay_gate.siegmund_h`: the alarm level comes from Siegmund's ARL approximation with a target of 2,520 bars
  between false alarms while alive. At this market's daily alpha Sharpe (~0.07) the per-bar drift is ~0.035,
  and a textbook h = 5 would false-alarm within about 44 bars; the target needs h ~31.
- `cusum_eval`: the slice-6 decay (IC 0.10 -> 0 at bar 2,520), a **flip** (IC 0.10 -> -0.05) and a no-break
  control; WF-PARTIAL; arms ungated, slice 6's G252 (reference) and the CUSUM gate. H8: CUSUM beats ungated on
  post-decay net bps (one-sided paired t, 5%); H9: the same on the flip; recommended only if H8 passes and the
  control costs under 0.10 net Sharpe.

### Results (`python scripts/run_cusum_slice.py`, ~2 s; `artifacts/cusum_slice.md`; 20 seeds)

| arm | decay: post bps/day | decay: on post | flip: post bps/day | flip: on post | control: OOS net Sharpe | control: on post |
|---|---|---|---|---|---|---|
| ungated WF-PARTIAL | -0.822 | 1.000 | -2.073 | 1.000 | 0.863 | 1.000 |
| G252 (slice 6) | -0.390 | 0.407 | -0.465 | 0.248 | 0.767 | 0.810 |
| CUSUM (ARL 2,520) | -0.254 | 0.190 | -0.211 | 0.080 | 0.659 | 0.701 |

| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe |
|---|---|---|---|
| G252 | +0.432 ± 0.180 (p = 0.014, 16/20) | +1.609 ± 0.229 (p = 0.000, 19/20) | -0.096 ± 0.023 (p = 0.001, 2/20) |
| CUSUM | +0.568 ± 0.200 (p = 0.005, 14/20) | +1.863 ± 0.246 (p = 0.000, 19/20) | -0.204 ± 0.055 (p = 0.002, 1/20) |

Reading:

- **H8 and H9 pass, but the gate is not recommended and ships off.** It cuts the post-decay loss and most of
  the flip loss, and switches off a median 266.5 bars after a decay and 164 after a flip. But on the market where
  nothing breaks it gives up **0.204** net Sharpe, twice the 0.10 budget, because it is off on
  30% of bars when the alpha is alive.
- **The flip is where any gate pays.** Ungated loses 2.07 bps/day after a flip; both gates recover
  most of it on 19 of 20 seeds.
- **Seeds matter.** On these seeds slice 6's G252 also helps after a decay (p = 0.014), where on slice 6's seeds it
  did not (one-sided p = 0.83). Its control cost (0.096) is again right at the budget.

### Post-hoc reading (decides nothing; `cusum_eval.reference_bias`)

The CUSUM's alive reference is the 1,260 shadow bars before the first OOS bar, which are the first fold's
*in-sample* net returns of the rule chosen on them. They overstate what the alpha earns out of sample
(3.07 vs 2.35 bps/day on the control, higher on 13 of 20 seeds). So while the alpha is alive
the off-sum drifts away from its alarm at a median 0.015 per bar, not the 0.035 the level was solved for.
By the same formula that cuts the median false-alarm ARL from 2,520 to about 1,441 bars, and seeds with a
worse reference do much worse. An out-of-sample reference (or shrinking the in-sample mean toward zero) is the
obvious fix, and it needs its own pre-registration because these seeds are spent.

### Weaknesses (honest)

- One break shape per market, at a known bar, instant and total. A slow fade is still untested.
- The ARL target (2,520 bars) was picked once, a priori; a longer one trades control cost for detection delay
  and was not swept.
- The reference is estimated from 1,260 bars with an in-sample bias (above), so the gate is less conservative
  than designed. This is the main reason it fails.
- Synthetic AR(1) alpha and slice-1 costs only; 20 seeds, and the slice-6 vs slice-7 G252 contrast shows how
  much seed sets can move these tests.

## Slice 6 (2026-11-06): an alpha that dies, train-chosen equal risk, clustered trial count

Slice 5 left three weaknesses: an **IC decay to zero** was untested, its equal-risk check levered **on the evaluation days**, and the right **trial count** for the deflated Sharpe sat somewhere between 42 and 1.3. Each test below was frozen in code (`DECAY_PROTOCOL`, `VT_PROTOCOL`, `clustered_dsr.MAX_DISTANCE`) and committed before its seeds were run. All three come back negative or null, and nothing in the recommended rule changes.

### What was added

| Module | Content |
|---|---|
| `decay_gate.py` | Causal overlay on a walk-forward record: flat when the trailing mean of the **shadow** (ungated) net return over `lookback` bars is negative. The chosen rule trades toward the gated target, so exits and re-entries pay the full cost model. |
| `decay_eval.py` | H6: IC 0.10 -> 0 at bar 2,520 (rho unchanged), WF-PARTIAL, gates G252 (primary), G126, G504; seeds 800-819 plus a no-decay control. |
| `vol_target.py`, `vol_target_eval.py` | H7: every fold's leverage solved on its own training window to 10% annualised net vol (costs re-charged on levered trades); WF-PB vs WF-PARTIAL on fresh seeds 900-919. |
| `sharpe_stats.clustered_trials`, `clustered_dsr.py` | Average-linkage clusters on `1 - corr`, cut at 0.5; DSR on slice 5's seeds. |

### H6: a trailing-performance gate does not save a dying alpha (`artifacts/decay_slice.md`)

Post-decay bars `[2520, 5040)`, means over 20 seeds (bps/day of capital):

| arm | decay: post net | decay: post cost | decay: share on | control: OOS net Sharpe |
|---|---|---|---|---|
| ungated WF-PARTIAL | -0.269 | 0.567 | 1.000 | 1.058 |
| G252 (primary) | -0.377 | 0.295 | 0.501 | 0.955 |
| G126 | -0.221 | 0.295 | 0.486 | 0.925 |
| G504 | -0.275 | 0.280 | 0.497 | 1.025 |

**H6 fails**: G252 - ungated = -0.108 ± 0.111 bps/day (one-sided p = 0.83, 7 / 20 seeds), and with no decay it costs **0.104** Sharpe (p < 0.001, 3 / 20), over the 0.10 budget. The gate does halve post-decay costs (0.57 -> 0.30 bps/day), but a dead alpha's trailing mean is positive about half the time, so the gate is on for 50% of the dead years and spends what it saved on exits and re-entries. Losing the alpha still costs only about 0.27 bps/day ungated, because WF-PARTIAL already trades slowly. In the healthy market the gate is off 15-17% of the time and gives up 0.56 bps/day.

### H7: band vs partial at train-chosen equal risk (`artifacts/vol_target_slice.md`)

| selector | vol-targeted net Sharpe | unlevered net Sharpe | realised vol / 10% | mean leverage |
|---|---|---|---|---|
| WF-PARTIAL | 0.837 | 0.863 | 0.996 | 1.46 |
| WF-BAND | 0.691 | 0.845 | 1.008 | 4.09 |
| WF-PB | 0.829 | 0.879 | 1.002 | 2.62 |

**H7 fails**: WF-PB - WF-PARTIAL = -0.008 ± 0.016 Sharpe (p = 0.62, 8 / 20 seeds). The pure band loses **0.146 ± 0.038** (p = 0.001, 5 / 20). This is slice 5's post-hoc result with leverage a trader could have used. Unlevered, PB is ahead by 0.016, but it needs 1.8x PARTIAL's leverage to reach the same risk and pays the superlinear impact on it. Training-window targeting holds OOS risk within 1% of target in a stationary market. **PARTIAL stays the recommended rule.**

### Clustered trial count (`artifacts/clustered_dsr.md`)

| trial count | mean trials | signal seeds DSR > 0.95 | null seeds DSR < 0.95 |
|---|---|---|---|
| raw 42 | 42.0 | 4 / 20 | 20 / 20 |
| participation ratio | 1.0 (rounded) | 20 / 20 | 19 / 20 |
| clustered, cut 0.5 | 1.0 | 20 / 20 | 19 / 20 |

At the pre-set cut every seed's 42 rules form **one cluster**, so the clustered count lands on the participation ratio instead of between the two. It meets the null bar (19 / 20), but it adds no information here: the grid really is one bet.

### Weaknesses (honest)

- The gate is a single trailing-mean rule. A sequential test (CUSUM or a Bayesian IC posterior) that needs more evidence to switch back on is the natural next step. It would need its own pre-registration, because these seeds are spent.
- The decay is instant and total, at a known bar. A slow IC fade, or an IC that flips sign, is untested.
- Vol targeting was tested only in a stationary, constant-vol market, so it holds risk by construction. A vol-regime market is where train-chosen leverage could miss.
- The clustering cut (0.5) was picked once. Cuts above about 0.9 would split the grid, and the count then depends on the cut, which is the arbitrariness DSR is meant to remove.

## Slice 5 (2026-11-01): cost-aware rebalancing chosen walk-forward, with deflated Sharpe

Slice 1 left two weaknesses at the portfolio level: the turnover knob was picked on **full-sample** Sharpe (no out-of-sample test, no multiple-testing correction), and its factor was i.i.d., so slowing down could only throw edge away. This slice asks a standard portfolio-construction question under the slice-1 cost model: **does a no-trade band beat plain partial adjustment once both are tuned walk-forward?**

### What was added

| Module | Content |
|---|---|
| `alpha.py` | AR(1) latent alpha (`rho` 0.90, half-life 6.6 days), IC 0.10 to the next return, noisy signal (noise sd 0.5), target position `tanh(signal)`, 1% daily vol, 20 years of daily bars. |
| `rebalance.py` | `FULL`; `PARTIAL(a)` (`w += a (x - w)`, identical to slice 1's EWMA knob); `BAND(b)` (no trade inside `|x - w| <= b`, else trade to the nearest edge); `PARTIAL+BAND(a, b)` (close a fraction `a` of the excess beyond the band; nests both). Every rule's only state is the held position. Costs: the full slice-1 model (half-spread, linear slippage, sqrt impact on `|dw| / ADV`). |
| `sharpe_stats.py` | Sharpe SE under skew / kurtosis, probabilistic Sharpe, expected max Sharpe of N trials, deflated Sharpe (Bailey & Lopez de Prado), Newey-West mean test (statsmodels). |
| `walkforward.py` | Expanding window: 5 training years, then 15 annual folds; at each fold the rule with the best **training net Sharpe** trades the next year from the position actually held. |
| `walkforward_eval.py` | The pre-registered protocol (grids, seeds, hypotheses, decision rules) frozen in `PROTOCOL` and committed before any evaluation seed was scored. 42 candidate rules; selectors WF-PARTIAL (baseline), WF-BAND, WF-PB, WF-ALL. |

### Test design

- Generator: AR(1) variance 1 and lag-1 autocorrelation `rho`; factor-to-next-return correlation equals IC; targets use only the previous signal; IC 0 is a null.
- Rules: `PARTIAL` equals slice 1's EWMA; every trade of `BAND` lands on a band edge; wider bands trade strictly less; `PARTIAL+BAND` nests both; causality (changing later targets never changes earlier positions); a run split at any bar and continued from the held position equals one pass; cost accounting matches slice 1 exactly.
- Statistics: Sharpe SE and expected max of 50 null trials match Monte Carlo (5% / 6%); DSR equals PSR for one trial; HAC SE widens under autocorrelation.
- Walk-forward: folds cover exactly the bars after the training window; scrambling returns after a fold start cannot change that fold's choice; each choice is the training argmax; a one-rule walk-forward equals the fixed rule; costs at fold boundaries are charged from the held position.

### Results (`python scripts/run_walkforward_slice.py`, 20 evaluation seeds x 3,780 OOS days)

OOS means across seeds (annualised; cost in bps/day of capital):

| selector | gross Sharpe | net Sharpe (sd across seeds) | cost | turnover | mean abs weight | null (IC 0) net Sharpe |
|---|---|---|---|---|---|---|
| FULL (trade to target) | 1.44 | **-1.16** (0.36) | 10.93 | 0.382 | 0.589 | -2.62 |
| WF-PARTIAL (baseline) | 1.34 | 1.02 (0.31) | 0.94 | 0.069 | 0.388 | -0.11 |
| WF-BAND | 1.26 | 0.92 (0.34) | 0.51 | 0.026 | 0.199 | -0.23 |
| WF-PB | 1.32 | 1.03 (0.29) | 0.61 | 0.041 | 0.283 | -0.11 |
| WF-ALL (all 42) | 1.31 | 1.02 (0.29) | 0.61 | 0.041 | 0.283 | -0.11 |

Pre-registered hypotheses (paired across the 20 seeds):

| | test | result | verdict |
|---|---|---|---|
| H1 (primary) | WF-PB > WF-PARTIAL net Sharpe, one-sided | +0.015 ± 0.018, p = 0.21, 11/20 seeds | **FAIL** - PARTIAL stays the recommended rule |
| H2 | WF-BAND vs WF-PARTIAL, two-sided | **-0.096 ± 0.041**, p = 0.031, 4/20 | the band alone is *worse* |
| H3 | full-sample best of 42 > WF-ALL OOS | +0.053 ± 0.028, p = 0.035 | pass, but small |
| H4 | null: WF-ALL OOS <= 0 and DSR < 0.95 on >= 19/20 | WF-ALL -0.11 ± 0.05; DSR < 0.95 on 20/20 | pass |

Sensitivity (secondary, same seeds; PB - PARTIAL and BAND - PARTIAL in net Sharpe, ± SE, seeds won):

| setting | FULL | WF-PARTIAL | WF-PB | PB - PARTIAL | BAND - PARTIAL |
|---|---|---|---|---|---|
| costs x0.5 | 0.12 | 1.19 | 1.19 | -0.005 ± 0.011 (8/20) | -0.074 ± 0.027 (5/20) |
| costs x2 | -3.50 | 0.77 | 0.83 | **+0.053 ± 0.022** (14/20) | +0.015 ± 0.030 (9/20) |
| IC 0.05 | -1.84 | 0.39 | 0.41 | +0.020 ± 0.017 (10/20) | -0.021 ± 0.033 (7/20) |
| rho 0.70 (half-life 1.9 d) | -2.15 | 0.53 | 0.68 | **+0.150 ± 0.032** (17/20) | +0.082 ± 0.044 (14/20) |
| rho 0.97 (half-life 22.8 d) | -0.80 | 1.28 | 1.26 | -0.020 ± 0.017 (7/20) | -0.120 ± 0.036 (4/20) |

Reading:
- **Costs decide everything.** Trading to the target every day has gross Sharpe 1.44 and net -1.16 (11 bps/day of cost). Any walk-forward-tuned slow-down recovers net Sharpe ~1.0 at a cost of 0.5-0.9 bps/day.
- **The no-trade band is not a free upgrade (H1 failed, H2 reversed).** A band is the optimum for *proportional* costs (the half-spread). Under the slice-1 model the total cost of a trade is `|dw| (c0 + c1 |dw| + c2 sqrt|dw|)`, superlinear in trade size because of slippage and sqrt impact, and superlinear costs reward splitting trades, which is what partial adjustment does (Garleanu-Pedersen). A pure band trades in lumps, carries a large tracking error to the target (mean |w| halves) and loses 0.10 Sharpe to partial adjustment. Adding partial adjustment inside the band only ties PARTIAL (+0.015, not significant). The band earns its keep only when trading is expensive relative to alpha decay: fast alpha (half-life 1.9 d, +0.15, 17/20) and doubled costs (+0.05, 14/20). Those are secondary cells, not a pre-registered claim.
- **Mean P&L and Sharpe disagree, and Sharpe is the pre-registered metric.** The raw daily net-return gap WF-PB - WF-PARTIAL is -0.78 bps/day (Newey-West t -11.9) because WF-PB holds about 0.28 vs 0.39 of gross exposure; per unit of risk it is level (see the equal-risk check below).
- **Full-sample tuning overstates only modestly here** (+0.05 Sharpe vs walk-forward), because the grid is smooth and the market is stationary. Note that the full-sample winner applied to the same OOS years scores 1.12 vs walk-forward's 1.02: that 0.10 is the look-ahead value of knowing the best setting.
- **Deflation works on the null and is conservative on the real signal.** With IC 0 every seed's best of 42 has DSR < 0.95 (20/20) and walk-forward loses money (-0.11), so no fake edge. With IC 0.10 only 4/20 seeds reach DSR > 0.95 even though the true net Sharpe is about 1: 20 years of a 1-Sharpe strategy picked from 42 correlated trials is weak evidence under DSR, partly because the trial variance includes the clearly dominated FULL rule.

### H5: regime break, rolling vs expanding window (pre-registered after H1-H4, before any regime seed)

The alpha half-life drops from 22.8 to 1.9 days (rho 0.97 -> 0.70) at bar 2,520, half-way through the OOS years. WF-ALL selects either on the expanding window or on a rolling 3-year window; scored on the post-break bars, seeds 700-719.

| market | expanding | rolling 3y | rolling - expanding | p | seeds won |
|---|---|---|---|---|---|
| break | 0.50 | 0.48 | -0.016 ± 0.037 | 0.66 (one-sided) | 10 / 20 |
| no break (control, rho 0.90) | 0.95 | 0.84 | **-0.117 ± 0.049** | 0.027 | 7 / 20 |

**H5 fails.** Even with a real break, forgetting the old regime does not pay: post-break net Sharpe roughly halves (about 1.0 before the break -> 0.5 after) whichever window is used, and with no break the rolling window costs 0.12 Sharpe (noisier selection on 3 years). In the last fold the rolling window does move toward slower, wider rules (PARTIAL+BAND a = 0.1, b = 0.7 on 7 / 20 seeds), but the net Sharpe surface over the grid is flat enough that the switch earns nothing. The default stays expanding.

### Post-hoc: equal realised risk (added after the pre-registered run)

Sharpe is scale-free only if leverage is free, and here it is not: costs grow faster than linearly in trade size. `equal_risk_comparison` levers every position of the candidate by `k`, recomputes all costs on the levered trades, and bisects `k` until the candidate's OOS net-return std equals WF-PARTIAL's (on the evaluation days, as in slice 3's equal-risk frontier).

| pair | mean leverage | net Sharpe diff at equal risk | p | seeds won | net P&L diff (bps/day) |
|---|---|---|---|---|---|
| WF-PB vs WF-PARTIAL | 1.43 | -0.021 ± 0.018 | 0.25 | 8 / 20 | -0.07 |
| WF-BAND vs WF-PARTIAL | 2.19 | **-0.208 ± 0.042** | < 0.001 | 2 / 20 | -0.61 |

At the same risk the band's small edge in unlevered Sharpe disappears (PB +0.015 -> -0.021), and the pure band falls further behind, because levering a lumpy trade path pays the superlinear impact. This confirms the H1 verdict: partial adjustment stays the recommended rule.

### Post-hoc: effective number of trials (added after the pre-registered run)

The 42 rules are all smoothings of one signal, so their net returns are highly correlated. `sharpe_stats.effective_trials` takes the eigenvalue participation ratio of the trial correlation matrix, `(sum l)^2 / sum l^2`.

| | N = 42 (pre-registered) | N_eff (post-hoc) |
|---|---|---|
| trials | 42 | **1.31** (IC 0.10), 1.32 (null) |
| expected-max benchmark, annualised | 0.99 | 0.00 |
| IC-0.10 seeds with DSR > 0.95 | 4 / 20 | 20 / 20 |
| null seeds with DSR < 0.95 | 20 / 20 | 19 / 20 (null seed 615: 0.958) |

The two corrections bracket the truth. The raw count over-deflates, so a real 1-Sharpe edge looks unproven on 16 of 20 paths. The participation ratio says the grid is about one bet; that removes the multiple-testing penalty, recognises every real path and lets 1 of 20 null paths through, which is the nominal 5% rate. Neither is the right answer for a grid whose trials are one dominant factor plus small differences. A clustering-based count is the next step.

### Weaknesses (honest)

- Single synthetic asset; the cost model is slice 1's (participation in units of ADV, no fees, no borrow). Only one kind of regime break was tested (a persistence drop at known size). An IC decay to zero, which is the break that matters most for live alphas, is untested.
- The pre-registered DSR uses the raw count of 42 highly correlated trials and over-deflates; the post-hoc participation-ratio count (1.3) removes the penalty and admits the nominal 5% of null paths. A clustered trial count sits between them and is untested.
- Selection is on unlevered net Sharpe. The equal-risk check levers ex post on the evaluation days; a walk-forward volatility target chosen on training data only is untested.
- 20 seeds give ~0.02 SE on paired Sharpe differences; the favourable PB cells (fast alpha, high costs) are post-hoc sensitivities and would need their own pre-registration.

## Slice 4 (2026-10-17): adaptive re-optimisation, fitted volume nowcasts, event days

Slice 3 listed three weaknesses: schedules were **static** (no re-optimisation on realised volume), POV-lag1 used **one naive forecast** rather than a fitted volume model, and a **wrong volume profile** (event days) was untested. This slice tests all three.

### What was added

| Module | Content |
|---|---|
| `simulator.py` | `EventParams`: 15% of days get an unplanned volume surge (4x, decaying 0.6 per interval, 4 intervals, random start). Events use their own random stream, so a seed's normal days are identical with and without events. `execute` also runs *adaptive policies* that see only the volumes realised before each interval. |
| `volume_model.py` | Fitted intraday profile (mean daily share on training days; no planner sees the simulator's profile), a **day-factor nowcast** from today's volume so far, shrunk toward 1 with `k0` pseudo-intervals (`k0` chosen on training days by log-forecast MSE), and a **surge nowcast** adding an AR(1) term on the last interval's log surprise (`phi` by least squares on training days). |
| `adaptive.py` | `AdaptiveSqrtOpt`: every interval, re-solve the slice-3 mean-variance sqrt-law problem for the shares left over the intervals left, with volume = fitted profile x nowcast day factor, and trade the first leg. Uses the scaling `argmin w(R, D) = argmin w(R D, 1)` to precompute first-leg fractions on a log grid. `NowcastPOV`: POV sized on a nowcast forecast. |
| `adaptive_eval.py` | Harness: impact calibrated on metaorders (seed 0), volume model fitted on 500 training days (seed 7, events at the same rate), evaluation on 4,000 fresh days (seed 123), common random numbers, 5 bps spread + sqrt temporary + linear permanent impact charged, IS in bps by all / normal / event days, paired differences, realised `E + lam Var`. |
| `scripts/run_adaptive_slice.py` | Grid q in {2, 5, 10}% ADV x kT in {1, 3}; sensitivity to day-volume noise (0.2 / 0.5) and surge size (4x / 8x). Writes `artifacts/adaptive_slice.{json,md}`. |

### Test design

- Events: normal days byte-identical with and without events; surge multipliers exact inside the window and 1 outside; event share matches `prob`.
- No look-ahead: a policy's trades up to interval `j` do not change when later volumes change; forecasts at `j` ignore volumes at `j` and later.
- Adaptive correctness: the first leg at interval 0 equals the static optimum's; on a noise-free day the adaptive policy **replays the static schedule** (mean-variance with known volume is time consistent); it speeds up on heavy days and slows on thin ones; it always completes.
- Volume model: fitted profile within 3% of the true U-shape; nowcast exact on noise-free days; `phi` is larger when surges exist; nowcasts beat lag-1 out of sample.
- Harness: disjoint seeds enforced; `REPLAN` (re-optimise with day factor fixed at 1) equals static (control, |diff| < 0.02 bps); reproducible.

### Results (`python scripts/run_adaptive_slice.py`, 4,000 days, 566 event days)

Forecast log RMSE on evaluation days: lag-1 **0.441**, day-factor nowcast **0.352**, + surge AR(1) **0.347** (event days 0.522 / 0.496 / 0.471). Fitted `k0` = 4, `phi` = 0.15.

Paired differences in bps (± SE, same days):

| q | kT | ADAPTIVE - SQRT-OPT (all / event) | utility | NOWCAST-POV - POV-lag1 (all / event) | SURGE-POV - NOWCAST-POV (all / event) |
|---|---|---|---|---|---|
| 2% | 1 | -0.01 ± 0.02 / -0.03 ± 0.05 | -0.03% | -0.24 ± 0.16 / -0.40 ± 0.64 | -0.07 ± 0.03 / -0.17 ± 0.09 |
| 5% | 1 | -0.01 ± 0.02 / -0.03 ± 0.05 | -0.03% | **-0.39 ± 0.16** / -0.95 ± 0.65 | **-0.11 ± 0.03** / -0.22 ± 0.09 |
| 5% | 3 | -0.02 ± 0.02 / -0.01 ± 0.05 | -0.05% | -0.39 ± 0.16 / -0.95 ± 0.65 | -0.11 ± 0.03 / -0.22 ± 0.09 |
| 10% | 1 | -0.01 ± 0.02 / -0.03 ± 0.05 | -0.02% | **-0.55 ± 0.17** / -1.55 ± 0.65 | **-0.16 ± 0.03** / -0.28 ± 0.09 |
| 10% | 3 | -0.02 ± 0.02 / -0.00 ± 0.05 | -0.08% | -0.55 ± 0.17 / -1.55 ± 0.65 | -0.16 ± 0.03 / -0.28 ± 0.09 |

(POV rows do not depend on kT.) Sensitivity at q = 5%, kT = 3:

| day-volume noise | surge | ADAPTIVE - SQRT-OPT (all / event) | utility | std ADAPTIVE / static |
|---|---|---|---|---|
| 0.2 (default) | 4x | -0.02 ± 0.02 / -0.01 ± 0.05 | -0.05% | 46.2 / 46.2 |
| 0.2 | 8x | -0.00 ± 0.01 / -0.02 ± 0.05 | -0.06% | 46.5 / 46.6 |
| 0.5 | 4x | **-0.52 ± 0.07** / -0.47 ± 0.18 | -0.38% | 47.8 / 47.2 |
| 0.5 | 8x | **-0.48 ± 0.07** / -0.48 ± 0.18 | -0.40% | 48.0 / 47.5 |

Reading:
- **Re-optimising on realised volume is worth ~0.01 bps at the default day-volume noise (20%)**, within 1 SE at every size and urgency, even on event days. Under the sqrt law, the optimal schedule hardly moves when the whole day's volume scales by D: temporary cost scales as D^-0.5 and only `sqrt(R D)` enters the trade-off. A negative result for "adaptive beats static" in this market.
- **It starts to pay when day volume is very uncertain**: at 50% day-volume noise the adaptive policy saves 0.5 bps (7 SE) and lowers realised `E + lam Var` by 0.4%, with slightly *higher* IS std (it trades faster on heavy days).
- **The fitted volume model is the real gain for POV**: the day-factor nowcast cuts forecast error 20% and POV cost 0.24 / 0.39 / 0.55 bps at 2 / 5 / 10% ADV (1.5-3.2 SE), and lifts completion 0.987 -> 0.997. The surge term adds 0.07-0.16 bps (2-5 SE). POV still costs 1.2-1.9 bps more than static SQRT-OPT at kT = 1.
- **Event days do not break the static schedules here**: static SQRT-OPT is no worse on event days (extra volume lowers participation). They hurt POV-lag1 most (+3.1 bps vs static at 5% ADV on event days, vs +1.5 on normal days), because a surge inflates its next-interval forecast after the surge has decayed.

### Weaknesses (honest)

- Same simulator as slices 2-3: the planner's cost model has the simulator's functional form, so real adaptive gains (queue dynamics, price-volume feedback) are untested. Event days are a parametric surge, not real news-day tape.
- The adaptive policy re-optimises on volume only. It ignores the realised price path; with arithmetic Brownian prices and mean-variance utility that is close to optimal, but a price-adaptive (aggressive-in-the-money) policy is untested.
- The adaptive policy uses the day-factor nowcast, not the surge nowcast, because the precomputed grid assumes a uniform scaling of the remaining profile. A per-path re-solve with the surge shape is the obvious next step.
- One seed triple (0 / 7 / 123); 566 event days give event-split SEs of 0.05-0.65 bps. The 50%-noise result is a single sensitivity cell.
- `k0` and `phi` are fitted once on 500 training days; there is no rolling refit across regimes.

## Slice 3 (2026-10-07): profile-aware sqrt-law optimum, equal-risk frontiers, exponent misspecification

### What was added

| Module | Content |
|---|---|
| `optimal_sqrt.py` | Mean-variance optimal static schedule in the simulator's own cost model: `min T(n) + P(n) + lam V(n)` over `n_j >= 0, sum n_j = X`, with `T = Y sigma_p sum n_j (n_j / v_j)^delta` on the expected U-profile `v_j`, permanent `P = (G sigma_p / 2 ADV)(X^2 - sum n_j^2)` and timing variance `V = (sigma_p^2 / N) sum r_j^2`. SLSQP with the analytic gradient, started from VWAP, KKT residual returned. `lam` has the same units as AC, so the same `lam` means the same risk aversion. |
| `simulator.py` | `POV(rate, lag=1)`: sizes interval `j` on the previous interval's realised volume rescaled by the profile (`V_{j-1} u_j / u_{j-1}`), so it is implementable; `lag=0` is the old idealised POV. |
| `comparison.py` | Adds `SQRT-OPT(kT=1, 3)` at AC's `lam` (calibrated coefficients) and `POV-lag1` to the out-of-sample table. |
| `frontier.py` | Equal-risk comparison: bisect SQRT-OPT's `lam` until its *realised* IS std on the evaluation days equals AC's, then report the paired mean saving (same days). Also the realised `E + lam Var` at AC's own `lam`. |
| `misspecification.py` | The simulator's true exponent is set to 0.35 / 0.5 / 0.65 / 0.8; metaorders are regenerated in that market and recalibrated. SQRT-OPT (plans with 0.5) and POWER-OPT (plans with the NLS estimate) are compared with AC at equal risk. The planner exponent is always an explicit argument, so no planner sees the true exponent. |

### Test design

- **Optimiser correctness**: with `lam = 0, G = 0` the KKT condition gives `n_j ∝ v_j` and the solver returns VWAP exactly; on a flat profile it returns TWAP; the analytic gradient matches finite differences; the closed-form permanent cost equals the interval sum; the KKT residual is ~0 and flags a non-optimal schedule; on its own model it beats TWAP, VWAP, the linearised AC schedule and random feasible perturbations; raising `lam` front-loads and trades expected cost for variance.
- **Evaluation**: unchanged from slice 2 - calibration seed 0, evaluation seed 123 (4,000 days), every cost charged (5 bps spread, sqrt temporary, linear permanent), paired differences on common random numbers.
- **Equal risk**: the bisection hits AC's realised std to 1e-6 relative; when even the risk-neutral SQRT-OPT is less risky than AC (AC kT=0.5), the row is flagged "lower risk" rather than forced.

### Results (`python scripts/run_execution_comparison.py`)

Same `lam` as AC, buy 5% ADV (bps; paired vs TWAP on the same days):

| schedule | mean IS | std | p95 | vs TWAP (paired) | temporary | pre-trade est. |
|---|---|---|---|---|---|---|
| AC(kT=1) | 29.14 | 105.2 | 196.5 | -0.08 ± 0.13 | 24.34 | 27.70 |
| SQRT-OPT(kT=1) | 29.27 | **88.0** | 170.0 | +0.06 ± 0.42 | 24.61 | 27.95 |
| AC(kT=3) | 31.67 | 76.2 | 154.1 | +2.45 ± 0.69 | 27.06 | 30.36 |
| SQRT-OPT(kT=3) | 39.78 | **45.7** | 114.8 | +10.56 ± 1.18 | 35.69 | 38.76 |
| POV(6.25%), idealised | 29.13 | 97.1 | 186.3 | -0.09 ± 0.47 | 24.42 | - |
| POV-lag1(6.25%) | 30.83 | 96.4 | 185.4 | **+1.61 ± 0.44** | 26.15 | - |

At the same `lam` the two models sit at *different* frontier points, so this table alone does not say which schedule is better. Equal realised risk does:

| buy | AC kT | AC std | AC mean | SQRT-OPT mean | saving at equal risk (paired) | realised E + lam Var, AC -> SQRT-OPT |
|---|---|---|---|---|---|---|
| 2% | 1 | 105.2 | 19.47 | 19.00 | +0.47 ± 0.15 | -5% |
| 2% | 4 | 65.5 | 22.42 | 21.79 | +0.62 ± 0.15 | -23% |
| 5% | 1 | 105.2 | 29.14 | 28.39 | +0.75 ± 0.16 | -5% |
| 5% | 3 | 76.2 | 31.67 | 30.80 | +0.87 ± 0.15 | -19% |
| 5% | 4 | 65.5 | 33.92 | 32.98 | +0.95 ± 0.15 | -23% |
| 10% | 1 | 105.3 | 40.42 | 39.35 | +1.07 ± 0.16 | -5% |
| 10% | 4 | 65.6 | 47.27 | 45.96 | +1.31 ± 0.15 | -23% |

AC(kT=0.5) is dominated outright: the risk-neutral SQRT-OPT has both lower std (108.5 vs 110.4) and lower cost (+0.50 / +0.79 / +1.12 bps at 2 / 5 / 10%).

Exponent misspecification, buy 5% ADV, saving vs AC at equal realised risk:

| true delta | NLS delta_hat | kT | SQRT-OPT saving | POWER-OPT saving | SQRT - POWER |
|---|---|---|---|---|---|
| 0.35 | 0.380 ± 0.029 | 1 / 3 | +0.73 / +0.94 | +0.73 / +0.95 | 0.000 / +0.005 |
| 0.50 | 0.550 ± 0.047 | 1 / 3 | +0.75 / +0.87 | +0.75 / +0.87 | 0.000 / -0.001 |
| 0.65 | 0.727 ± 0.076 | 1 / 3 | +0.70 / +0.73 | +0.70 / +0.72 | 0.000 / -0.003 |
| 0.80 | 0.911 ± 0.118 | 1 / 3 | +0.61 / +0.57 | +0.61 / +0.57 | 0.000 / -0.001 |

(Savings SE ~0.15 bps throughout.)

Reading:
- **At equal risk the profile-aware optimum is cheaper than AC by 0.47-1.31 bps (3-8.5 SE), growing with order size and urgency.** The saving is about the size of the VWAP-vs-TWAP saving (0.53 / 0.83 / 1.18 bps), so most of it comes from *where* in the day it trades (the U-profile), not from the concavity of impact.
- **The exponent barely matters for the schedule.** Planning with the estimated exponent instead of 0.5 changes cost by at most 0.005 bps across true exponents 0.35-0.8, even though NLS over-estimates the exponent by 0.03-0.11. The saving vs AC survives every misspecification tested.
- **Same `lam` is not the same urgency.** AC's linearised impact over-charges fast trading, so at a given `lam` it under-reacts; SQRT-OPT at AC's `lam` cuts std 16% (kT=1) or 40% (kT=3) and pays for it in impact. Matching on realised risk needs SQRT-OPT's `lam` 4.6-7.9x smaller (5% ADV).
- **Implementable POV costs 1.1-2.4 bps more than the idealised one** (paired vs TWAP +0.98 / +1.61 / +2.32 vs -0.09 / -0.09 / -0.10 at 2 / 5 / 10%). Profile-scaled previous-interval volume is a noisy forecast (interval noise 30%), and participation errors are charged through the concave impact. The idealised POV's apparent parity with TWAP was look-ahead.
- **Pre-trade estimates stay accurate for SQRT-OPT** (within 0.75 bps of realised spread + temporary + permanent at every size and urgency).

### Weaknesses (honest)

- The "truth" is still the simulator's own model, and the planner's cost model is that same functional form; real books have queue dynamics, resilience and adverse selection, which would shrink or reverse a ~1 bps edge.
- Static schedules only: no re-optimisation on realised volume or price (an adaptive / dynamic-programming policy is the natural next slice). POV-lag1 uses one naive forecast, not a fitted volume model.
- Equal-risk savings are ~5 SE with 4,000 paired days; a single seed pair. The kT grid is coarse (0.5-4).
- The misspecification study varies only the exponent; a wrong volume profile (e.g. event days) is the more likely real-world failure and is untested.
- NLS exponent estimates are biased upwards at every true exponent; the binned estimator was not used for planning.

## Weaknesses / next slices (slice 1)

- Synthetic factor model only - no real tape, venue fees, or overnight gaps.
- ADV and vol treated as constants; no intraday schedule or liquidity regime.
- Impact is temporary in the PnL path (charged on trade) without permanent
  price trajectory feedback.
- Single-name weight path; no multi-asset capacity or cross-impact.
- Sharpe uses full-sample stats (no purged CV / deflated Sharpe). *(Slice 5 adds walk-forward selection and the deflated Sharpe.)*

## References

- Almgren, R., Chriss, N. (2000). Optimal execution of portfolio transactions. *Journal of Risk* 3(2).
- Almgren, R., Thum, C., Hauptmann, E., Li, H. (2005). Direct estimation of equity market impact. *Risk* 18(7).
- Tóth, B. et al. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. *Physical Review X* 1, 021006.
- Perold, A. F. (1988). The implementation shortfall: paper versus reality. *Journal of Portfolio Management* 14(3).
