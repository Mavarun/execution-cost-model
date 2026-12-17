"""Every slice-15 number in the README comes from the committed artifacts or the frozen protocol."""

from pathlib import Path

from execution_cost.loo_eval import LOO_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SEC = README[README.index("## Slice 15 (2026-12-17)"): README.index("## Slice 14 (2026-12-15)")]
FLAT = " ".join(SEC.split())
MD = (ROOT / "artifacts" / "loo_cusum.md").read_text(encoding="utf-8")
POST = (ROOT / "artifacts" / "loo_cusum_posthoc.md").read_text(encoding="utf-8")


def test_run_line_layout_order():
    assert "python scripts/run_loo_cusum.py" in README and "`src/execution_cost/loo_eval.py`" in README
    assert README.index("## Slice 15 (2026-12-17)") < README.index("## Slice 14 (2026-12-15)")
    assert "Slice 15 ran it: it beats the pooled gate but still not doing nothing." in README


def test_artifact_tables_and_verdicts_copied():
    for line in MD.splitlines():
        if line.startswith(("| ", "H29", "H3")) and "---" not in line:
            assert line in SEC, line
    assert "-> **True**" in MD.split("H29")[1].splitlines()[0]
    assert "-> **False**" in MD.split("H30")[1].splitlines()[0]
    assert "Recommend LOO-pruned over the pooled gate: **True**." in MD


def test_posthoc_tables_copied():
    for line in POST.splitlines():
        if line.startswith("| ") and "---" not in line:
            assert line in SEC, line


def test_prose_numbers():
    p = LOO_PROTOCOL
    assert p["seeds"][0] == 1700 and p["seeds"][-1] == 1759 and "fresh seeds 1700-1759 (asset seeds 17000-17593)" in FLAT
    for s in ("on 0.218 of the time vs 0.797", "+0.139 bps/day over the pooled gate", "-0.259 vs -0.265",
              "CI 0.061-0.090 vs 0.076-0.106", "staggered +0.223", "(0.022-0.041)", "median 350 vs 322 bars, p = 0.058",
              "pooled gate (556)", "from 0.075 to 0.040", "0.255-0.267 bps/day behind ungated", "+0.089 of a possible +0.147",
              "0.728 of the time on the dev seeds (control cost CI upper 0.208) against 0.857 (0.093)"):
        assert s in FLAT, s
