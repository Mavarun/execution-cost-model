"""Slice 12's post-hoc reading (decides nothing): the edge statistic is cleaner, but costs make the PnL fall further."""

from execution_cost.cusum_eval import ic_vs_pnl_reading


def test_reading_on_the_evaluation_seeds():
    r = ic_vs_pnl_reading()
    pnl, ic = r["pnl"], r["ic"]
    assert r["n"] == 60
    # the signal edge carries a higher per-bar Sharpe than the shrunk net PnL reference ...
    assert ic["ref_sr"] > 1.4 * pnl["ref_sr"] and ic["oos_sr"] > pnl["oos_sr"]
    # ... but after the break the costed PnL goes negative while the edge only goes to zero,
    assert pnl["dead_sr"] < 0 < ic["dead_sr"] < 0.01
    # so the off-sum's post-break drift is only modestly larger on the edge, and the paired delays do not differ
    assert 1.0 < ic["post_drift"] / pnl["post_drift"] < 1.3
    d = r["delay_paired"]
    assert d["wilcoxon_p"] > 0.2 and abs(d["ic_faster"] - d["ic_slower"]) < 10
    assert d["pnl_off_at_break"] > d["ic_off_at_break"] > 0
    assert 0.75 < r["control_agreement"] < 0.9


def test_small_run_shapes():
    r = ic_vs_pnl_reading(seeds=range(1, 3))
    assert set(r) == {"pnl", "ic", "delay_paired", "control_agreement", "n"} and r["n"] == 2
    for k in ("pnl", "ic"):
        assert set(r[k]) == {"ref_sr", "oos_sr", "ref_above_oos", "dead_sr", "post_drift", "median_delay", "never_off"}
