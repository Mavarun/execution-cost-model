"""Slice 13 book harness: frozen protocol, fresh asset seeds, and the arms' plumbing on a short run."""

import numpy as np

from execution_cost import book_eval as B
from execution_cost import cusum_eval as CE


def test_protocol_frozen():
    p = B.BOOK_PROTOCOL
    assert p["k_sleeves"] == 4 and p["seeds"] == tuple(range(1500, 1560))
    assert (p["alpha_level"], p["max_control_sharpe_loss"]) == (0.05, 0.10)
    assert set(p["hypotheses"]) == {"H22", "H23", "H24", "decision", "expectation"}


def test_asset_seeds_are_fresh():
    test = {a for s in B.BOOK_PROTOCOL["seeds"] for a in B.asset_seeds(s)}
    dev = {a for s in B.BOOK_PROTOCOL["dev_seeds"] for a in B.asset_seeds(s)}
    assert len(test) == 240 and min(test) == 15000 and max(test) == 15593 and not test & dev
    used = set(CE.IC_PROTOCOL["seeds"]) | set(CE.CUSUM_PROTOCOL["seeds"]) | set(range(0, 1500))
    assert not test & used


def test_book_seed_arms_on_dev_seed():
    r = B.book_seed(9001, "control")
    assert set(r) == set(B.BOOK_ARMS)
    u, s, p = (r[a] for a in B.BOOK_ARMS)
    assert u["share_on_pre"] == u["share_on_post"] == 1.0 and u["switches"] == 0.0
    assert all(0.0 <= x["share_on_post"] <= 1.0 for x in (s, p))
    # pooled arm: one state for every sleeve, so the first-off bar is the same in each sleeve
    assert len(set(p["first_off_after_switch"])) == 1 and len(p["first_off_after_switch"]) == 4


def test_k1_pooled_equals_per_sleeve():
    r = B.book_seed(9002, "decay", k=1)
    a, b = r["CUSUM-IC/sleeve"], r["CUSUM-IC/pooled"]
    assert np.isclose(a["post_bps"], b["post_bps"]) and np.isclose(a["book_sharpe"], b["book_sharpe"])
