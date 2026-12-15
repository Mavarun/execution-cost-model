"""Slice 14 harness: the pooled CUSUM gate when the sleeves do not die together.

Slice 13 recommended one CUSUM on the pooled edge of a 4-sleeve book, under the assumption that the
signal family dies at the same bar on every sleeve. Its weakness: "a partial decay is the natural next
protocol, since there a pooled gate could switch off live sleeves or miss the dead one". This slice
runs that protocol, and tests one remedy fixed in advance (``decay_gate.hybrid_gate_states``).

Book: slice 13's book unchanged (4 sleeves per seed, asset seeds ``10 * seed + k``, slice 12's market,
costs and WF-PARTIAL chosen walk-forward, equal capital, CUSUM ARL 2,520 with a 1,260-bar reference, no
shrink). Markets (what happens to the signal family; the IC goes from 0.10 to 0 at a sleeve's break):

* ``partial``: sleeve 0 decays at bar 2,520; sleeves 1-3 never decay.
* ``staggered``: sleeve k decays at bar 2,520 + k * ``STAGGER`` (2,520 / 2,898 / 3,276 / 3,654).
* ``control``: no sleeve decays (the control cost).

Arms: ``ungated``; ``CUSUM-IC/sleeve`` (slice 12's gate on each sleeve); ``CUSUM-IC/pooled`` (slice 13's
recommendation); ``hybrid`` (pooled AND the sleeve's own CUSUM at ARL 4 x 2,520).

Metrics: book net bps/day after the first break (bar 2,520); on ``partial`` also the dead sleeve's and the
mean live sleeve's net bps/day after the break; the control cost in mean sleeve OOS net Sharpe (slices
10-13's units). All returns are out of sample (walk-forward fold choices) and net of slice 1's costs.

Frozen in :data:`PARTIAL_PROTOCOL` before fresh seeds 1600-1659 (asset seeds 16000-16593) ran.
"""

from __future__ import annotations

import numpy as np

from execution_cost.cusum_eval import CUSUM_PROTOCOL, _path
from execution_cost.decay_gate import (
    CusumGateParams, cusum_gate_states, gated_walk_forward_states, hybrid_gate_states, ic_record, pooled_ic_record,
)
from execution_cost.metrics import annualized_sharpe
from execution_cost.walkforward import run_rules, walk_forward
from execution_cost.walkforward_eval import PROTOCOL, candidate_rules, cost_params, paired_seed_test

K = 4
STAGGER = 378
FIRST_BREAK = CUSUM_PROTOCOL["switch_at"]
PARTIAL_PROTOCOL = {
    "k_sleeves": K,
    "stagger": STAGGER,
    "seeds": tuple(range(1600, 1660)),
    "dev_seeds": tuple(range(9011, 9021)),
    "alpha_level": 0.05,
    "max_control_sharpe_loss": 0.10,
    "noninferiority_bps": 0.05,
    "hybrid_own_arl_factor": K,
    "hypotheses": {
        "H25": "The weakness is real: on the partial market, CUSUM-IC/pooled earns less book net bps/day after the "
               "break than CUSUM-IC/sleeve (one-sided paired t, 5%). Reported; it decides nothing.",
        "H26": "The hybrid fixes it: on the partial market, hybrid beats CUSUM-IC/pooled on book net bps/day after "
               "the break (one-sided paired t, 5%).",
        "H27": "The hybrid keeps the pooled gate's common-decay protection: on the staggered market the lower end of "
               "the one-sided 95% bound on hybrid minus pooled book net bps/day after bar 2,520 is above -0.05.",
        "H28": "The hybrid's control cost in mean sleeve OOS net Sharpe (ungated minus hybrid) has a 95% CI upper "
               "end below 0.10 (slice 13's budget).",
        "decision": "The hybrid replaces the pooled gate as the recommended overlay only if H26, H27 and H28 all "
                    "pass; otherwise slice 13's pooled gate stays the recommendation, with the partial-decay result "
                    "as a stated limit. The package default (no gate) does not change in this slice.",
        "expectation": "From dev seeds 9011-9020 (run once with all four arms after the hybrid's ARL split was fixed; "
                       "nothing tuned on them): H25 passes (dev per-sleeve minus pooled +0.216 bps/day, p = 0.010, "
                       "9/10: the pooled gate keeps the dead sleeve on 0.75 of the time and switches the live ones off "
                       "as often), H26 fails (dev hybrid minus pooled -0.027: it stops the dead sleeve, 0.25 on, but "
                       "its own alarms cost the live sleeves more), H27 passes (dev lower bound +0.016), H28 is a coin "
                       "flip (dev CI upper 0.102), so the hybrid is expected not to be recommended.",
    },
}
ARMS = ("ungated", "CUSUM-IC/sleeve", "CUSUM-IC/pooled", "hybrid")
MARKETS = ("partial", "staggered", "control")


def asset_seeds(seed: int) -> list[int]:
    return [10 * int(seed) + j for j in range(K)]


def sleeve_plan(market: str) -> list[tuple[str, int | None]]:
    """(``cusum_eval`` market, break bar) per sleeve."""
    if market == "partial":
        return [("decay", FIRST_BREAK)] + [("control", None)] * (K - 1)
    if market == "staggered":
        return [("decay", FIRST_BREAK + j * STAGGER) for j in range(K)]
    if market == "control":
        return [("control", None)] * K
    raise ValueError(f"unknown market {market!r}")


def _sleeve(asset_seed: int, market: str, switch_at: int | None):
    path, _ = _path(asset_seed, market, None, switch_at)
    costs = cost_params()
    rules = candidate_rules()[CUSUM_PROTOCOL["selector"]]
    runs = run_rules(path, rules, costs)
    wf = walk_forward(path, rules, costs, min_train=PROTOCOL["min_train"], test_len=PROTOCOL["test_len"], runs=runs)
    return path, costs, runs, wf


def partial_seed(seed: int, market: str) -> dict:
    plan = sleeve_plan(market)
    sleeves = [_sleeve(a, m, sw) for a, (m, sw) in zip(asset_seeds(seed), plan)]
    s0s = {wf.fold_starts[0] for *_, wf in sleeves}
    if len(s0s) != 1:
        raise RuntimeError("sleeves must share the first OOS bar")
    s0 = s0s.pop()
    c = CUSUM_PROTOCOL["cusum"]
    gp = CusumGateParams(arl0=c["arl0"], ref_bars=c["ref_bars"])
    pooled_on = cusum_gate_states(pooled_ic_record([p for p, *_ in sleeves]), s0, gp)
    nets: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    states: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    for path, costs, runs, wf in sleeves:
        rec = ic_record(path)
        arm_on = {"CUSUM-IC/sleeve": cusum_gate_states(rec, s0, gp), "CUSUM-IC/pooled": pooled_on,
                  "hybrid": hybrid_gate_states(rec, pooled_on, s0, gp, PARTIAL_PROTOCOL["hybrid_own_arl_factor"])}
        nets["ungated"].append(wf.net)
        states["ungated"].append(np.ones(wf.net.size))
        for arm, on in arm_on.items():
            nets[arm].append(gated_walk_forward_states(path, wf, runs, costs, on).net)
            states[arm].append(on)
    oos = sleeves[0][3].oos_index
    post = oos >= FIRST_BREAK
    out = {}
    for arm in ARMS:
        mat = np.vstack(nets[arm])
        st = np.vstack(states[arm])
        book = mat.mean(axis=0)
        out[arm] = {"post_bps": float(book[post].mean() * 1e4), "book_sharpe": annualized_sharpe(book),
                    "sleeve_sharpe": float(np.mean([annualized_sharpe(n) for n in mat])),
                    "dead_post_bps": float(mat[0, post].mean() * 1e4),
                    "live_post_bps": float(mat[1:, post].mean() * 1e4),
                    "dead_on_post": float(st[0, post].mean()), "live_on_post": float(st[1:, post].mean()),
                    "share_on_pre": float(st[:, ~post].mean())}
    return out


def run_partial_study(seeds=None) -> dict:
    p = PARTIAL_PROTOCOL
    seeds = tuple(seeds if seeds is not None else p["seeds"])
    rows = {m: [partial_seed(s, m) for s in seeds] for m in MARKETS}

    def arr(m, arm, key):
        return np.array([r[arm][key] for r in rows[m]], dtype=float)

    keys = ("post_bps", "book_sharpe", "sleeve_sharpe", "dead_post_bps", "live_post_bps", "dead_on_post",
            "live_on_post", "share_on_pre")
    means = {m: {a: {kk: float(np.mean(arr(m, a, kk))) for kk in keys} for a in ARMS} for m in MARKETS}
    h25 = paired_seed_test(arr("partial", "CUSUM-IC/sleeve", "post_bps"), arr("partial", "CUSUM-IC/pooled", "post_bps"),
                           alternative="greater")
    h26 = paired_seed_test(arr("partial", "hybrid", "post_bps"), arr("partial", "CUSUM-IC/pooled", "post_bps"),
                           alternative="greater")
    st = paired_seed_test(arr("staggered", "hybrid", "post_bps"), arr("staggered", "CUSUM-IC/pooled", "post_bps"))
    st_lo = float(st["mean"] - 1.645 * st["se"])
    gated = ("CUSUM-IC/sleeve", "CUSUM-IC/pooled", "hybrid")
    control = {a: paired_seed_test(arr("control", a, "sleeve_sharpe"), arr("control", "ungated", "sleeve_sharpe"))
               for a in gated}
    cis = {a: [float(-(t["mean"] + 1.96 * t["se"])), float(-(t["mean"] - 1.96 * t["se"]))] for a, t in control.items()}
    vs_ungated = {m: {a: paired_seed_test(arr(m, a, "post_bps"), arr(m, "ungated", "post_bps"), alternative="greater")
                      for a in gated} for m in ("partial", "staggered")}
    out = {"seeds": list(seeds), "means": means, "H25_test": h25, "H26_test": h26, "staggered_hybrid_minus_pooled": st,
           "staggered_lower_bound": st_lo, "control": control, "control_cost_ci": cis, "vs_ungated": vs_ungated}
    out["H25"] = bool(h25["p"] < p["alpha_level"] and h25["mean"] > 0)
    out["H26"] = bool(h26["p"] < p["alpha_level"] and h26["mean"] > 0)
    out["H27"] = bool(st_lo > -p["noninferiority_bps"])
    out["H28"] = bool(cis["hybrid"][1] < p["max_control_sharpe_loss"])
    out["recommend_hybrid"] = bool(out["H26"] and out["H27"] and out["H28"])
    return out
