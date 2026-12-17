"""Slice 15 harness: a leave-one-out divergence alarm for the book whose sleeves do not die together.

Slice 14's weakness: after one sleeve of four dies, every gate tested (per-sleeve, pooled, hybrid) earns
less than no gate, because false alarms on the live sleeves cost more than stopping the dead one saves;
"what is needed is an alarm that can tell *which* sleeve diverged from the others ... A leave-one-out test
is the next protocol". This slice runs it (``decay_gate.loo_pruned_gate_states``): sleeve j is on while
its LOO divergence CUSUM (edge_j minus the mean of the others' edges, ARL ``LOO_ARL_FACTOR`` x 2,520) is on
AND slice 13's pooled CUSUM, computed on the pool *without* LOO-off sleeves, is on.

Book, markets, costs, metrics: slice 14's unchanged (``partial_eval``: 4 sleeves, partial = sleeve 0 dies
at bar 2,520, staggered = sleeve k dies at 2,520 + 378k, control = none dies; WF-PARTIAL walk-forward,
CUSUM ARL 2,520 on a 1,260-bar reference). Only the seeds are new: fresh seeds 1700-1759 (asset seeds
17000-17593), dev seeds 9021-9030 (asset seeds 90210-90303). All returns out of sample and net of costs.
"""

from __future__ import annotations

import numpy as np

from execution_cost.cusum_eval import CUSUM_PROTOCOL
from execution_cost.decay_gate import (
    CusumGateParams, cusum_gate_states, gated_walk_forward_states, ic_record, loo_pruned_gate_states, pooled_ic_record,
)
from execution_cost.metrics import annualized_sharpe
from execution_cost.partial_eval import FIRST_BREAK, K, MARKETS, _sleeve, sleeve_plan
from execution_cost.walkforward_eval import paired_seed_test

LOO_ARL_FACTOR = K
ARMS = ("ungated", "CUSUM-IC/sleeve", "CUSUM-IC/pooled", "LOO-pruned")
SEEDS = tuple(range(1700, 1760))
DEV_SEEDS = tuple(range(9021, 9031))
LOO_PROTOCOL = {
    "seeds": SEEDS,
    "dev_seeds": DEV_SEEDS,
    "loo_arl_factor": LOO_ARL_FACTOR,
    "loo_center": "zero",
    "alpha_level": 0.05,
    "max_control_sharpe_loss": 0.10,
    "noninferiority_bps": 0.05,
    "hypotheses": {
        "H29": "LOO-pruned beats slice 13's pooled gate on the partial market: book net bps/day after bar 2,520 "
               "(one-sided paired t, 5%).",
        "H30": "LOO-pruned beats doing nothing on the partial market: book net bps/day after bar 2,520 above the "
               "ungated book's (one-sided paired t, 5%). Slice 14 found no gate that does.",
        "H31": "LOO-pruned keeps the pooled gate's protection on the staggered market: the one-sided 95% lower bound "
               "on LOO-pruned minus pooled book net bps/day after bar 2,520 is above -0.05.",
        "H32": "LOO-pruned's control cost in mean sleeve OOS net Sharpe (ungated minus LOO-pruned) has a 95% CI upper "
               "end below 0.10 (slice 13's budget).",
        "decision": "LOO-pruned replaces the pooled gate as the recommended overlay only if H29, H31 and H32 pass; the "
                    "README may say a gate beats no gate after a lone sleeve death only if H30 passes. The package "
                    "default (no gate) does not change in this slice.",
        "expectation": "From dev seeds 9021-9030 (the zero centring chosen on them, ARL factor fixed at K before they "
                       "ran, so these numbers are optimistic): H29 fails (LOO-pruned minus pooled -0.002 bps/day, "
                       "p = 0.509, 5/10), H30 fails (-0.281 vs ungated, p = 0.993, 2/10), H31 fails narrowly (lower "
                       "bound -0.075), H32 passes (CI 0.033-0.093). LOO stops the dead sleeve (on 0.221 of the time "
                       "vs 0.80 for pooled) but the live sleeves are still off 0.20 of the time, so the overlay is "
                       "expected not to be recommended and no gate is expected to beat doing nothing.",
    },
}


def asset_seeds(seed: int) -> list[int]:
    return [10 * int(seed) + j for j in range(K)]


def loo_seed(seed: int, market: str, arl_factor: float | None = None) -> dict:
    plan = sleeve_plan(market)
    sleeves = [_sleeve(a, m, sw) for a, (m, sw) in zip(asset_seeds(seed), plan)]
    s0s = {wf.fold_starts[0] for *_, wf in sleeves}
    if len(s0s) != 1:
        raise RuntimeError("sleeves must share the first OOS bar")
    s0 = s0s.pop()
    c = CUSUM_PROTOCOL["cusum"]
    gp = CusumGateParams(arl0=c["arl0"], ref_bars=c["ref_bars"])
    recs = [ic_record(p) for p, *_ in sleeves]
    pooled_on = cusum_gate_states(pooled_ic_record([p for p, *_ in sleeves]), s0, gp)
    loo_on = loo_pruned_gate_states(recs, s0, gp, float(arl_factor or LOO_ARL_FACTOR))
    nets: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    states: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    for j, (path, costs, runs, wf) in enumerate(sleeves):
        arm_on = {"CUSUM-IC/sleeve": cusum_gate_states(recs[j], s0, gp), "CUSUM-IC/pooled": pooled_on,
                  "LOO-pruned": loo_on[j]}
        nets["ungated"].append(wf.net)
        states["ungated"].append(np.ones(wf.net.size))
        for arm, on in arm_on.items():
            nets[arm].append(gated_walk_forward_states(path, wf, runs, costs, on).net)
            states[arm].append(on)
    oos = sleeves[0][3].oos_index
    post = oos >= FIRST_BREAK
    out = {}
    for arm in ARMS:
        mat, st = np.vstack(nets[arm]), np.vstack(states[arm])
        book = mat.mean(axis=0)
        out[arm] = {"post_bps": float(book[post].mean() * 1e4), "book_sharpe": annualized_sharpe(book),
                    "sleeve_sharpe": float(np.mean([annualized_sharpe(n) for n in mat])),
                    "dead_post_bps": float(mat[0, post].mean() * 1e4), "live_post_bps": float(mat[1:, post].mean() * 1e4),
                    "dead_on_post": float(st[0, post].mean()), "live_on_post": float(st[1:, post].mean())}
        off = np.flatnonzero(st[0, post] == 0.0)
        out[arm]["dead_first_off"] = int(off[0]) if off.size else None
    return out


def run_loo_study(seeds=None, arl_factor: float | None = None) -> dict:
    p = LOO_PROTOCOL
    seeds = tuple(seeds if seeds is not None else p["seeds"])
    rows = {m: [loo_seed(s, m, arl_factor) for s in seeds] for m in MARKETS}

    def arr(m, arm, key):
        return np.array([r[arm][key] for r in rows[m]], dtype=float)

    keys = ("post_bps", "book_sharpe", "sleeve_sharpe", "dead_post_bps", "live_post_bps", "dead_on_post", "live_on_post")
    means = {m: {a: {kk: float(np.mean(arr(m, a, kk))) for kk in keys} for a in ARMS} for m in MARKETS}
    gated = ("CUSUM-IC/sleeve", "CUSUM-IC/pooled", "LOO-pruned")
    vs_pooled = paired_seed_test(arr("partial", "LOO-pruned", "post_bps"), arr("partial", "CUSUM-IC/pooled", "post_bps"),
                                 alternative="greater")
    vs_ungated = {m: {a: paired_seed_test(arr(m, a, "post_bps"), arr(m, "ungated", "post_bps"), alternative="greater")
                      for a in gated} for m in ("partial", "staggered")}
    st = paired_seed_test(arr("staggered", "LOO-pruned", "post_bps"), arr("staggered", "CUSUM-IC/pooled", "post_bps"))
    st_lo = float(st["mean"] - 1.645 * st["se"])
    control = {a: paired_seed_test(arr("control", a, "sleeve_sharpe"), arr("control", "ungated", "sleeve_sharpe"))
               for a in gated}
    cis = {a: [float(-(t["mean"] + 1.96 * t["se"])), float(-(t["mean"] - 1.96 * t["se"]))] for a, t in control.items()}
    out = {"seeds": list(seeds), "means": means, "vs_pooled_partial": vs_pooled, "vs_ungated": vs_ungated,
           "staggered_loo_minus_pooled": st, "staggered_lower_bound": st_lo, "control": control, "control_cost_ci": cis}
    vu = vs_ungated["partial"]["LOO-pruned"]
    out["H29"] = bool(vs_pooled["p"] < p["alpha_level"] and vs_pooled["mean"] > 0)
    out["H30"] = bool(vu["p"] < p["alpha_level"] and vu["mean"] > 0)
    out["H31"] = bool(st_lo > -p["noninferiority_bps"])
    out["H32"] = bool(cis["LOO-pruned"][1] < p["max_control_sharpe_loss"])
    out["recommend_loo"] = bool(out["H29"] and out["H31"] and out["H32"])
    return out


def loo_reading(seeds=None, arl_factors=(4, 8, 16, 32)) -> dict:
    """Post-hoc slice-15 reading (decides nothing; written after the verdicts, same fresh seeds).

    * Loss split on the partial book: each gate's post-break bps/day minus the ungated book's, split into
      the dead sleeve's part (1/K of its difference) and the live sleeves' part.
    * Detection of the dead sleeve: bars from the break to its first off bar (never off = rest of path),
      median per gate and paired against the sleeve's own CUSUM.
    * LOO ARL sweep (``arl_factors``; 4 is the frozen value): partial gain over ungated and over pooled,
      dead / live on, and control cost with its CI upper end. Does any alarm rate make the overlay beat
      doing nothing?
    """
    from scipy import stats

    seeds = tuple(seeds if seeds is not None else LOO_PROTOCOL["seeds"])
    part = [loo_seed(s, "partial") for s in seeds]
    gated = ("CUSUM-IC/sleeve", "CUSUM-IC/pooled", "LOO-pruned")
    split = {}
    for a in gated:
        dead = np.array([(r[a]["dead_post_bps"] - r["ungated"]["dead_post_bps"]) / K for r in part])
        live = np.array([(r[a]["live_post_bps"] - r["ungated"]["live_post_bps"]) * (K - 1) / K for r in part])
        split[a] = {"dead_part": float(dead.mean()), "live_part": float(live.mean()), "total": float((dead + live).mean())}
    rest = 5040 - FIRST_BREAK
    delays = {a: np.array([r[a]["dead_first_off"] if r[a]["dead_first_off"] is not None else rest for r in part],
                          dtype=float) for a in gated}
    delay = {a: {"median": float(np.median(d)), "never_off": int((d == rest).sum())} for a, d in delays.items()}
    d = delays["LOO-pruned"] - delays["CUSUM-IC/sleeve"]
    delay["LOO-pruned"].update({"vs_own_slower": int((d > 0).sum()), "vs_own_faster": int((d < 0).sum()),
                                "wilcoxon_p": float(stats.wilcoxon(delays["LOO-pruned"], delays["CUSUM-IC/sleeve"]).pvalue)
                                if np.any(d) else 1.0})
    sweep = {}
    for f in arl_factors:
        pk = [loo_seed(s, "partial", arl_factor=f) for s in seeds]
        ck = [loo_seed(s, "control", arl_factor=f) for s in seeds]
        loo_p = np.array([r["LOO-pruned"]["post_bps"] for r in pk])
        vs_u = paired_seed_test(loo_p, np.array([r["ungated"]["post_bps"] for r in pk]), alternative="greater")
        vs_p = paired_seed_test(loo_p, np.array([r["CUSUM-IC/pooled"]["post_bps"] for r in pk]), alternative="greater")
        cost = paired_seed_test(np.array([r["LOO-pruned"]["sleeve_sharpe"] for r in ck]),
                                np.array([r["ungated"]["sleeve_sharpe"] for r in ck]))
        sweep[str(f)] = {"vs_ungated_bps": vs_u["mean"], "vs_ungated_p": vs_u["p"], "vs_pooled_bps": vs_p["mean"],
                         "dead_on": float(np.mean([r["LOO-pruned"]["dead_on_post"] for r in pk])),
                         "live_on": float(np.mean([r["LOO-pruned"]["live_on_post"] for r in pk])),
                         "control_cost": float(-cost["mean"]),
                         "control_cost_ci_hi": float(-(cost["mean"] - 1.96 * cost["se"]))}
    return {"n": len(seeds), "loss_split": split, "dead_delay": delay, "arl_sweep": sweep}
