"""Slice 15 protocol is frozen: seeds, arms, hypotheses, the written expectation, and fresh seeds."""

import numpy as np

from execution_cost.book_eval import BOOK_PROTOCOL
from execution_cost.loo_eval import ARMS, LOO_PROTOCOL, asset_seeds, loo_seed
from execution_cost.partial_eval import PARTIAL_PROTOCOL


def test_frozen_protocol():
    p = LOO_PROTOCOL
    assert p["seeds"] == tuple(range(1700, 1760)) and p["dev_seeds"] == tuple(range(9021, 9031))
    assert (p["loo_arl_factor"], p["loo_center"]) == (4, "zero")
    assert (p["alpha_level"], p["max_control_sharpe_loss"], p["noninferiority_bps"]) == (0.05, 0.10, 0.05)
    assert set(p["hypotheses"]) == {"H29", "H30", "H31", "H32", "decision", "expectation"}
    assert "expected not to be recommended" in p["hypotheses"]["expectation"]
    assert ARMS == ("ungated", "CUSUM-IC/sleeve", "CUSUM-IC/pooled", "LOO-pruned")


def test_seeds_are_fresh():
    fresh = {a for s in LOO_PROTOCOL["seeds"] + LOO_PROTOCOL["dev_seeds"] for a in asset_seeds(s)}
    used = {10 * s + k for s in BOOK_PROTOCOL["seeds"] + BOOK_PROTOCOL["dev_seeds"] for k in range(8)}
    used |= {10 * s + k for s in PARTIAL_PROTOCOL["seeds"] + PARTIAL_PROTOCOL["dev_seeds"] for k in range(4)}
    used |= set(range(0, 2000))  # every earlier slice's direct path seeds
    assert not fresh & used
    assert min(a for s in LOO_PROTOCOL["seeds"] for a in asset_seeds(s)) == 17000


def test_one_dev_seed_plumbing():
    r = loo_seed(9021, "partial")
    assert set(r) == set(ARMS)
    assert r["ungated"]["dead_on_post"] == 1.0
    assert r["CUSUM-IC/pooled"]["dead_on_post"] == r["CUSUM-IC/pooled"]["live_on_post"]
    assert 0.0 <= r["LOO-pruned"]["dead_on_post"] <= 1.0 and np.isfinite(r["LOO-pruned"]["post_bps"])
