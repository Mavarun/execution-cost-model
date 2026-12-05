"""Every slice-12 number in the README comes from the committed artifact or a recomputation."""

from pathlib import Path

from execution_cost.cusum_eval import ic_vs_pnl_reading, run_ic_study

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SEC = README[README.index("## Slice 12 (2026-12-05)"): README.index("## Slice 11 (2026-11-24)")]
MD = (ROOT / "artifacts" / "ic_cusum.md").read_text(encoding="utf-8")


def test_run_line_and_artifact_tables():
    assert "python scripts/run_ic_cusum.py" in README
    for line in MD.splitlines():
        if line.startswith(("| ", "CUSUM-IC - ", "H19")) and "---" not in line:
            assert line in SEC, line


def test_prose():
    o = run_ic_study()
    t = o["tests"]["CUSUM-IC"]
    lo, hi = o["control_cost_ci"]["CUSUM-IC"]
    assert f"(+{t['decay_post_bps']['mean']:.3f} bps/day over ungated, p < 0.001)" in SEC
    assert f"control cost is {-t['control_sharpe']['mean']:.3f} Sharpe with a CI of {lo:.3f}-{hi:.3f}" in SEC
    h = o["ic_vs_pnl"]["decay_post_bps"]
    assert f"+{h['mean']:.3f} bps/day after the decay (p = {h['p']:.3f})" in SEC
    assert not o["H19"] and o["H20"] and not o["H21"] and not o["recommend"]


def test_posthoc_table_and_prose():
    r = ic_vs_pnl_reading()
    for key, name in (("pnl", "net PnL, shrink 0.75"), ("ic", "signal edge (ic_record)")):
        x = r[key]
        dead = f"{x['dead_sr']:+.3f}" if x["dead_sr"] >= 0 else f"{x['dead_sr']:.3f}"
        line = (f"| {name} | {x['ref_sr']:.3f} | {x['oos_sr']:.3f} | {x['ref_above_oos']}/60 | {dead} | "
                f"{x['post_drift']:.3f} |")
        assert line in SEC, line
    d = r["delay_paired"]
    assert f"faster on {d['ic_faster']} seeds and slower on {d['ic_slower']}" in SEC
    assert f"(Wilcoxon p = {d['wilcoxon_p']:.2f})" in SEC
    assert f"on {d['pnl_off_at_break']} seeds and the\n  IC gate on {d['ic_off_at_break']}" in SEC
    assert f"agree on {r['control_agreement']:.0%} of control bars" in SEC
    assert f"about {r['ic']['ref_sr'] / r['pnl']['ref_sr']:.1f}x the per-bar Sharpe" in SEC
    assert f"only {r['ic']['post_drift'] / r['pnl']['post_drift']:.1f}x larger" in SEC
