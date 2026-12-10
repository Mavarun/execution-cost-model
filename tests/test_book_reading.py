"""Slice 13 post-hoc reading (decides nothing): plumbing on a few seeds; README numbers are pinned in test_readme_slice13."""

from execution_cost.book_eval import pooled_reading


def test_reading_shape_on_three_seeds():
    r = pooled_reading(seeds=(1500, 1501, 1502), ks=(1, 4))
    d = r["delay"]
    assert r["n"] == 3 and d["pooled_faster"] + d["pooled_slower"] <= 3
    assert 1.5 < r["alive_sharpe_ratio_median"] < 2.5  # about sqrt(4)
    assert set(r["k_sweep"]) == {"1", "4"}
    for v in r["k_sweep"].values():
        assert 0.0 <= v["decay_on_post"] <= 1.0
