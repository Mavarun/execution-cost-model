"""Slice 12's frozen protocol: fresh seeds, the two gate arms, and the decision rule."""

import numpy as np

from execution_cost.cusum_eval import (
    CUSUM_PROTOCOL, IC_ARMS, IC_PROTOCOL, OFFCAP_PROTOCOL, POOLED_PROTOCOL, REENTRY_PROTOCOL, SHRINK_PROTOCOL, ic_seed,
    run_ic_study,
)


def test_frozen_and_fresh():
    p = IC_PROTOCOL
    assert p["seeds"] == tuple(range(1400, 1460)) and p["shrink_pnl"] == 0.75 and p["shrink_ic"] == 1.0
    assert p["max_control_sharpe_loss"] == 0.10 and p["alpha_level"] == 0.05
    used = (set(CUSUM_PROTOCOL["seeds"]) | set(SHRINK_PROTOCOL["seeds"]) | set(REENTRY_PROTOCOL["seeds"])
            | set(POOLED_PROTOCOL["seeds"]) | set(OFFCAP_PROTOCOL["seeds"]))
    assert not used & set(p["seeds"]) and not set(range(1, 11)) & set(p["seeds"])
    assert IC_ARMS == ("ungated", "CUSUM-S", "CUSUM-IC")
    assert set(p["hypotheses"]) == {"H19", "H20", "H21", "decision", "expectation"}


def test_one_seed_runs_every_arm():
    r = ic_seed(3, "decay")
    assert set(r) == set(IC_ARMS) and r["ungated"]["share_on_post"] == 1.0
    assert r["ungated"]["first_off_after_switch"] is None


def test_rules_on_a_dev_run():
    o = run_ic_study(seeds=range(1, 4))
    lo, hi = o["control_cost_ci"]["CUSUM-IC"]
    assert lo < hi and o["H19"] == bool(hi < 0.10)
    t = o["tests"]["CUSUM-IC"]["decay_post_bps"]
    assert o["H20"] == bool(t["p"] < 0.05 and t["mean"] > 0)
    h = o["ic_vs_pnl"]["decay_post_bps"]
    assert o["H21"] == bool(h["p"] < 0.05 and h["mean"] > 0)
    assert o["recommend"] == bool(o["H19"] and o["H20"])
    assert np.isfinite(o["means"]["control"]["CUSUM-IC"]["oos_sharpe"])
