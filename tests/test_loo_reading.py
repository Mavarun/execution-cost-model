"""Slice-15 post-hoc reading: plumbing on two dev seeds (the committed markdown is the full-seed run)."""

from pathlib import Path

from execution_cost.loo_eval import loo_reading

ROOT = Path(__file__).resolve().parents[1]


def test_reading_plumbing_on_dev_seeds():
    o = loo_reading(seeds=(9021, 9022), arl_factors=(4, 16))
    assert o["n"] == 2 and set(o["arl_sweep"]) == {"4", "16"}
    for r in o["loss_split"].values():
        assert abs(r["dead_part"] + r["live_part"] - r["total"]) < 1e-9
    assert o["dead_delay"]["LOO-pruned"]["median"] >= 0
    assert o["arl_sweep"]["16"]["control_cost"] <= o["arl_sweep"]["4"]["control_cost"] + 0.05


def test_committed_posthoc_says_no_alarm_rate_beats_doing_nothing():
    md = (ROOT / "artifacts" / "loo_cusum_posthoc.md").read_text(encoding="utf-8")
    rows = [ln for ln in md.splitlines() if ln.startswith(("| 4 |", "| 8 |", "| 16 |", "| 32 |"))]
    assert len(rows) == 4 and all(ln.split("|")[2].strip().startswith("-") for ln in rows)
    assert "| LOO divergence AND pooled on the pruned pool (slice 15) | +0.089 | -0.348 | -0.259 |" in md
