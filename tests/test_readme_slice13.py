"""Every slice-13 number in the README comes from the committed artifact or a recomputation."""

from pathlib import Path

import pytest

from execution_cost.book_eval import BOOK_PROTOCOL, pooled_reading

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SEC = README[README.index("## Slice 13 (2026-12-10)"): README.index("## Slice 12 (2026-12-05)")]
FLAT = " ".join(SEC.split())
MD = (ROOT / "artifacts" / "book_cusum.md").read_text(encoding="utf-8")


def _num(line: str, i: int) -> float:
    return float(line.split("|")[i].strip().split()[0])


def test_run_line_layout_and_artifact_tables():
    assert "python scripts/run_book_cusum.py" in README and "`src/execution_cost/book_eval.py`" in README
    for line in MD.splitlines():
        if line.startswith(("| ", "Pooled - ", "H22")) and "---" not in line:
            assert line in SEC, line
    assert README.index("## Slice 13 (2026-12-10)") < README.index("## Slice 12 (2026-12-05)")


def test_prose_matches_artifact():
    rows = {l.split("|")[1].strip(): l for l in MD.splitlines() if l.startswith("| ")}
    pooled = rows["one CUSUM-IC on the pooled edge"]
    sleeve = rows["CUSUM-IC per sleeve (slice 12 x 4)"]
    assert pooled.count("|") == 7  # the gate - ungated row (the later of the two rows with this label)
    cost = -_num(pooled, 4)
    assert f"It costs {cost:.3f} sleeve Sharpe on the control (CI 0.032-0.060)" in FLAT and "[0.032, 0.060]" in pooled
    assert f"+{_num(pooled, 2):.3f} bps/day after a decay over the ungated book" in FLAT
    assert "clear it narrowly, CI upper 0.095" in FLAT and "[0.065, 0.095]" in sleeve
    assert "In book Sharpe the pooled gate still costs 0.091 of 1.882" in FLAT
    assert "dev pooled control cost 0.021" in FLAT and "0.021 in sleeve Sharpe" in BOOK_PROTOCOL["hypotheses"]["expectation"]


@pytest.fixture(scope="module")
def reading():
    return pooled_reading()


def test_posthoc_table_and_prose(reading):
    for k, v in reading["k_sweep"].items():
        line = (f"| {k} | {v['control_cost']:.3f} | {v['control_cost_ci_hi']:.3f} | {v['decay_gain_bps']:.3f} | "
                f"{v['decay_on_post']:.3f} |")
        assert line in SEC, line
    d = reading["delay"]
    assert f"alive per-bar Sharpe is {reading['alive_sharpe_ratio_median']:.2f}x a single sleeve's" in FLAT
    assert (f"a median {d['pooled_median']:.0f} bars after the break against {round(d['sleeve_median'])} for the "
            f"median sleeve's own gate (faster on {d['pooled_faster']} seeds, slower on {d['pooled_slower']}, "
            f"Wilcoxon p < 0.001)") in FLAT and d["wilcoxon_p"] < 0.001
    assert f"misses the budget again (CI upper {reading['k_sweep']['1']['control_cost_ci_hi']:.3f})" in FLAT
