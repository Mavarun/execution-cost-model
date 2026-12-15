"""Slice 14 protocol is frozen: seeds, markets, arms, hypotheses and the written expectation."""

import numpy as np

from execution_cost.book_eval import BOOK_PROTOCOL
from execution_cost.cusum_eval import CUSUM_PROTOCOL
from execution_cost.partial_eval import ARMS, MARKETS, PARTIAL_PROTOCOL, asset_seeds, partial_seed, sleeve_plan


def test_frozen_protocol():
    p = PARTIAL_PROTOCOL
    assert p["seeds"] == tuple(range(1600, 1660)) and p["dev_seeds"] == tuple(range(9011, 9021))
    assert (p["k_sleeves"], p["stagger"], p["hybrid_own_arl_factor"]) == (4, 378, 4)
    assert (p["alpha_level"], p["max_control_sharpe_loss"], p["noninferiority_bps"]) == (0.05, 0.10, 0.05)
    assert set(p["hypotheses"]) == {"H25", "H26", "H27", "H28", "decision", "expectation"}
    assert "not to be recommended" in p["hypotheses"]["expectation"]
    assert ARMS == ("ungated", "CUSUM-IC/sleeve", "CUSUM-IC/pooled", "hybrid")
    assert MARKETS == ("partial", "staggered", "control")


def test_seeds_are_fresh():
    fresh = {a for s in PARTIAL_PROTOCOL["seeds"] for a in asset_seeds(s)}
    used = {10 * s + k for s in BOOK_PROTOCOL["seeds"] + BOOK_PROTOCOL["dev_seeds"] for k in range(8)}
    used |= {10 * s + k for s in PARTIAL_PROTOCOL["dev_seeds"] for k in range(4)}
    assert not fresh & used
    assert min(fresh) == 16000 and max(fresh) == 16593


def test_sleeve_plans():
    assert sleeve_plan("partial") == [("decay", 2520), ("control", None), ("control", None), ("control", None)]
    assert sleeve_plan("staggered") == [("decay", 2520), ("decay", 2898), ("decay", 3276), ("decay", 3654)]
    assert sleeve_plan("control") == [("control", None)] * 4
    assert CUSUM_PROTOCOL["switch_at"] == 2520 and CUSUM_PROTOCOL["markets"]["decay"]["ic"] == 0.0


def test_one_dev_seed_plumbing():
    r = partial_seed(9011, "partial")
    assert set(r) == set(ARMS)
    assert r["ungated"]["dead_on_post"] == 1.0 and r["CUSUM-IC/pooled"]["dead_on_post"] == r["CUSUM-IC/pooled"]["live_on_post"]
    assert r["hybrid"]["dead_on_post"] <= r["CUSUM-IC/pooled"]["dead_on_post"] + 1e-12
    assert np.isfinite(r["hybrid"]["post_bps"])
