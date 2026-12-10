"""Slice 13 harness: one CUSUM on the edge pooled across a book of sleeves, vs a CUSUM per sleeve.

Slice 12's CUSUM on a single asset's signal edge (``ic_record``) protected against a decay as well as
the PnL gate but missed the CI-bounded control budget, and its post-hoc reading traced the slow
detection to the small alive edge of one asset. This slice tests the step it named: a book of
``K_SLEEVES`` sleeves that trade one signal family on independent assets, where the family dies (or
flips) at the same bar on all of them, gated by one CUSUM on the pooled edge.

Book. Sleeve ``k`` of seed ``s`` is slice 12's market and strategy unchanged (slice-5 alpha, slice-1
costs, WF-PARTIAL chosen walk-forward) on asset seed ``10 * s + k``. Each sleeve trades at unit
notional with its own costs; the book's daily net return is the equal-weight mean of the sleeve
nets (equal capital per sleeve). Gates are overlays as in slices 7-12: when a sleeve's state is off,
its walk-forward rule trades toward zero and pays the full cost model.

Arms (CUSUM, ARL target and 1,260-bar reference window as in slices 7-12; no shrink, as in slice 12):

* ``ungated``: every sleeve always on.
* ``CUSUM-IC/sleeve``: slice 12's gate run separately on each sleeve's own edge.
* ``CUSUM-IC/pooled``: one gate on ``pooled_ic_record`` of the K sleeves, applied to all of them.

Frozen in :data:`BOOK_PROTOCOL` before fresh seeds 1500-1559 (asset seeds 15000-15593) ran.
"""

from __future__ import annotations

import numpy as np

from execution_cost.cusum_eval import CUSUM_PROTOCOL, _wf_for
from execution_cost.decay_gate import (
    CusumGateParams, cusum_gate_states, gated_walk_forward_states, ic_record, pooled_ic_record,
)
from execution_cost.metrics import annualized_sharpe
from execution_cost.walkforward_eval import paired_seed_test

# Dev seeds 9001-9010 (asset seeds 90010-90103) were run once with all three arms to write the
# expectation below; nothing was tuned on them (K, the CUSUM settings and the budget were fixed first).
BOOK_PROTOCOL = {
    "k_sleeves": 4,
    "seeds": tuple(range(1500, 1560)),
    "dev_seeds": tuple(range(9001, 9011)),
    "alpha_level": 0.05,
    "max_control_sharpe_loss": 0.10,
    "hypotheses": {
        "H22": "CUSUM-IC/pooled's control cost, in mean sleeve OOS net Sharpe (ungated minus gated, so in the "
               "same single-asset units as slices 10-12), has a 95% CI upper end below 0.10.",
        "H23": "CUSUM-IC/pooled beats ungated on post-decay book net bps/day (one-sided paired t, 5%).",
        "H24": "CUSUM-IC/pooled beats CUSUM-IC/sleeve on post-decay book net bps/day (one-sided paired t, 5%): "
               "the speed claim.",
        "decision": "CUSUM-IC/pooled is recommended only if H22 and H23 pass. H24 is reported either way; the "
                    "package default (no gate) does not change in this slice.",
        "expectation": "From dev seeds 9001-9010: H22 passes (dev control cost 0.021 in sleeve Sharpe, CI upper "
                       "0.040, vs 0.113 for per-sleeve gates), H23 passes (dev post-decay +0.51 bps/day over "
                       "ungated), H24 passes (dev +0.15 bps/day over per-sleeve gates, p = 0.009 on 10 seeds), so "
                       "pooled is expected to be recommended; the per-sleeve arm is expected to miss the budget "
                       "like slice 12.",
    },
}
BOOK_ARMS = ("ungated", "CUSUM-IC/sleeve", "CUSUM-IC/pooled")


def asset_seeds(seed: int, k: int | None = None) -> list[int]:
    return [10 * int(seed) + j for j in range(int(k or BOOK_PROTOCOL["k_sleeves"]))]


def book_seed(seed: int, market: str = "decay", k: int | None = None) -> dict:
    sleeves = [_wf_for(a, market) for a in asset_seeds(seed, k)]
    s0s = {wf.fold_starts[0] for _, _, _, _, wf in sleeves}
    sws = {sw for _, sw, _, _, _ in sleeves}
    if len(s0s) != 1 or len(sws) != 1:
        raise RuntimeError("sleeves must share the first OOS bar and the break bar")
    s0, sw = s0s.pop(), sws.pop()
    c = CUSUM_PROTOCOL["cusum"]
    gp = CusumGateParams(arl0=c["arl0"], ref_bars=c["ref_bars"])
    pooled_on = cusum_gate_states(pooled_ic_record([p for p, *_ in sleeves]), s0, gp)
    nets: dict[str, list[np.ndarray]] = {a: [] for a in BOOK_ARMS}
    states: dict[str, list[np.ndarray]] = {a: [] for a in BOOK_ARMS}
    for path, _, costs, runs, wf in sleeves:
        own_on = cusum_gate_states(ic_record(path), s0, gp)
        nets["ungated"].append(wf.net)
        states["ungated"].append(np.ones(wf.net.size))
        for arm, on in (("CUSUM-IC/sleeve", own_on), ("CUSUM-IC/pooled", pooled_on)):
            nets[arm].append(gated_walk_forward_states(path, wf, runs, costs, on).net)
            states[arm].append(on)
    post = sleeves[0][4].oos_index >= sw
    out = {}
    for arm in BOOK_ARMS:
        book = np.mean(np.vstack(nets[arm]), axis=0)
        st = np.vstack(states[arm])
        first_off = []
        for row in st:
            off = np.flatnonzero(row[post] == 0.0)
            first_off.append(int(off[0]) if off.size else None)
        out[arm] = {"post_bps": float(book[post].mean() * 1e4), "book_sharpe": annualized_sharpe(book),
                    "sleeve_sharpe": float(np.mean([annualized_sharpe(n) for n in nets[arm]])),
                    "share_on_pre": float(st[:, ~post].mean()), "share_on_post": float(st[:, post].mean()),
                    "switches": float(np.abs(np.diff(st, axis=1)).sum(axis=1).mean()),
                    "first_off_after_switch": first_off}
    return out


def run_book_study(seeds=None, k: int | None = None) -> dict:
    p = BOOK_PROTOCOL
    seeds = tuple(seeds if seeds is not None else p["seeds"])
    markets = tuple(CUSUM_PROTOCOL["markets"])
    rows = {m: [book_seed(s, m, k) for s in seeds] for m in markets}

    def arr(m, arm, key):
        return np.array([r[arm][key] for r in rows[m]], dtype=float)

    keys = ("post_bps", "book_sharpe", "sleeve_sharpe", "share_on_pre", "share_on_post", "switches")
    means = {m: {a: {kk: float(np.mean(arr(m, a, kk))) for kk in keys} for a in BOOK_ARMS} for m in markets}
    gated = ("CUSUM-IC/sleeve", "CUSUM-IC/pooled")
    tests = {a: {"decay_post_bps": paired_seed_test(arr("decay", a, "post_bps"), arr("decay", "ungated", "post_bps"),
                                                    alternative="greater"),
                 "flip_post_bps": paired_seed_test(arr("flip", a, "post_bps"), arr("flip", "ungated", "post_bps"),
                                                   alternative="greater"),
                 "control_sleeve_sharpe": paired_seed_test(arr("control", a, "sleeve_sharpe"),
                                                           arr("control", "ungated", "sleeve_sharpe")),
                 "control_book_sharpe": paired_seed_test(arr("control", a, "book_sharpe"),
                                                         arr("control", "ungated", "book_sharpe"))}
             for a in gated}
    cis = {a: [float(-(t["control_sleeve_sharpe"]["mean"] + 1.96 * t["control_sleeve_sharpe"]["se"])),
               float(-(t["control_sleeve_sharpe"]["mean"] - 1.96 * t["control_sleeve_sharpe"]["se"]))]
           for a, t in tests.items()}
    head = {"decay_post_bps": paired_seed_test(arr("decay", "CUSUM-IC/pooled", "post_bps"),
                                               arr("decay", "CUSUM-IC/sleeve", "post_bps"), alternative="greater"),
            "flip_post_bps": paired_seed_test(arr("flip", "CUSUM-IC/pooled", "post_bps"),
                                              arr("flip", "CUSUM-IC/sleeve", "post_bps"), alternative="greater"),
            "control_sleeve_sharpe": paired_seed_test(arr("control", "CUSUM-IC/pooled", "sleeve_sharpe"),
                                                      arr("control", "CUSUM-IC/sleeve", "sleeve_sharpe"))}
    t = tests["CUSUM-IC/pooled"]
    h22 = bool(cis["CUSUM-IC/pooled"][1] < p["max_control_sharpe_loss"])
    h23 = bool(t["decay_post_bps"]["p"] < p["alpha_level"] and t["decay_post_bps"]["mean"] > 0)
    h24 = bool(head["decay_post_bps"]["p"] < p["alpha_level"] and head["decay_post_bps"]["mean"] > 0)
    return {"seeds": list(seeds), "k": int(k or p["k_sleeves"]), "means": means, "tests": tests,
            "pooled_vs_sleeve": head, "control_cost_ci": cis, "H22": h22, "H23": h23, "H24": h24,
            "recommend": bool(h22 and h23)}


def pooled_reading(seeds=None, ks=(1, 2, 4, 8)) -> dict:
    """Post-hoc slice-13 reading (decides nothing): where the pooled gate's gain comes from, and how it moves with K.

    * Detection after the decay: bars from the break to the first off bar, pooled gate vs the median
      sleeve's own gate, paired by seed (a gate never off counts as the rest of the path; 0 means
      already off at the break after an earlier false alarm).
    * Alive edge: the per-bar Sharpe of the reference window (the 1,260 bars before the first OOS bar)
      for the pooled edge vs the mean single-sleeve edge, on the control seeds.
    * K sweep on the same seeds: pooled control cost (mean sleeve Sharpe) and post-decay gain over the
      ungated book for K in ``ks``. K = 1 is slice 12's single-asset gate.
    """
    from scipy import stats

    p = BOOK_PROTOCOL
    seeds = tuple(seeds if seeds is not None else p["seeds"])
    big = 10**6
    pooled_d, sleeve_d = [], []
    for s in seeds:
        r = book_seed(s, "decay")
        pf = r["CUSUM-IC/pooled"]["first_off_after_switch"][0]
        sf = [x if x is not None else big for x in r["CUSUM-IC/sleeve"]["first_off_after_switch"]]
        pooled_d.append(pf if pf is not None else big)
        sleeve_d.append(float(np.median(sf)))
    a, b = np.array(pooled_d, dtype=float), np.array(sleeve_d, dtype=float)
    c = CUSUM_PROTOCOL["cusum"]
    ratio = []
    for s in seeds:
        sleeves = [_wf_for(x, "control") for x in asset_seeds(s)]
        s0 = sleeves[0][4].fold_starts[0]
        win = slice(s0 - c["ref_bars"], s0)
        one = [ic_record(pp)[win] for pp, *_ in sleeves]
        pool = pooled_ic_record([pp for pp, *_ in sleeves])[win]
        sr1 = float(np.mean([x.mean() / x.std(ddof=1) for x in one]))
        ratio.append((pool.mean() / pool.std(ddof=1)) / sr1 if sr1 > 0 else np.nan)
    sweep = {}
    for k in ks:
        o = run_book_study(seeds, k=k)
        t = o["tests"]["CUSUM-IC/pooled"]
        sweep[str(k)] = {"control_cost": float(-t["control_sleeve_sharpe"]["mean"]),
                         "control_cost_ci_hi": float(o["control_cost_ci"]["CUSUM-IC/pooled"][1]),
                         "decay_gain_bps": float(t["decay_post_bps"]["mean"]),
                         "decay_on_post": float(o["means"]["decay"]["CUSUM-IC/pooled"]["share_on_post"])}
    return {"n": len(seeds),
            "delay": {"pooled_median": float(np.median(a[a < big])), "sleeve_median": float(np.median(b[b < big])),
                      "pooled_faster": int((a < b).sum()), "pooled_slower": int((a > b).sum()),
                      "pooled_off_at_break": int((a == 0).sum()), "sleeve_median_off_at_break": int((b == 0).sum()),
                      "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0},
            "alive_sharpe_ratio_median": float(np.nanmedian(ratio)), "k_sweep": sweep}
