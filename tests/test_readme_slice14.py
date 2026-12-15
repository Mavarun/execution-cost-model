"""Every slice-14 number in the README comes from the committed artifacts or the frozen protocol."""

from pathlib import Path

from execution_cost.partial_eval import PARTIAL_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SEC = README[README.index("## Slice 14 (2026-12-15)"): README.index("## Slice 13 (2026-12-10)")]
FLAT = " ".join(SEC.split())
MD = (ROOT / "artifacts" / "partial_cusum.md").read_text(encoding="utf-8")
POST = (ROOT / "artifacts" / "partial_cusum_posthoc.md").read_text(encoding="utf-8")


def _rows(text: str, label: str) -> list[str]:
    return [l for l in text.splitlines() if l.startswith(f"| {label}")]


def test_run_line_layout_order():
    assert "python scripts/run_partial_cusum.py" in README and "`src/execution_cost/partial_eval.py`" in README
    assert README.index("## Slice 14 (2026-12-15)") < README.index("## Slice 13 (2026-12-10)")
    assert "Slice 14 ran it: after a partial decay the pooled gate loses money." in README


def test_artifact_tables_and_verdicts_copied():
    for line in MD.splitlines():
        if line.startswith(("| ", "H2")) and "---" not in line:
            assert line in SEC, line
    assert "-> **False**" in MD.split("H26")[1].splitlines()[0]
    assert "-> **False**" in MD.split("H28")[1].splitlines()[0]


def test_posthoc_tables_copied():
    sweep_rows = [l for l in POST.splitlines() if l.startswith("| ") and l.split("|")[1].strip().isdigit()]
    split_rows = [l for l in POST.splitlines() if l.startswith("| ") and l.count("|") == 5 and "arm" not in l]
    assert len(sweep_rows) == 5 and len(split_rows) == 3
    for line in sweep_rows + split_rows:
        assert line in SEC, line


def test_prose_numbers():
    ung, sleeve, pooled, hybrid = (_rows(MD, l)[0] for l in ("ungated", "CUSUM-IC per", "one CUSUM", "hybrid"))
    cell = lambda line, i: line.split("|")[i].strip()  # noqa: E731
    assert f"keeps the dead sleeve on {cell(pooled, 5)} of the time" in FLAT
    assert f"(on {cell(hybrid, 5)} of the time)" in FLAT and f"live sleeves to {cell(hybrid, 6)} on" in FLAT
    assert f"earns {cell(ung, 3)} bps/day ungated" in FLAT
    diffs = {l: _rows(MD, l)[1] for l in ("CUSUM-IC per", "one CUSUM", "hybrid")}
    assert diffs["one CUSUM"].split("|")[2].split()[0] == "-0.398" and "2/60" in diffs["one CUSUM"]
    assert "costs 0.398 bps/day against the ungated book (better on only 2 of 60 seeds)" in FLAT
    assert diffs["CUSUM-IC per"].split("|")[2].split()[0] == "-0.184"
    stag = sorted(float(d.split("|")[3].split()[0]) for d in diffs.values())
    assert f"+{stag[0]:.3f} to +{stag[-1]:.3f} bps/day over ungated" in FLAT
    assert "Its median delay is 430.5 bars, against 245 for" in FLAT and "| 430.5 | 5 | 40 / 18 | 0.0001 |" in POST
    assert "partial 0.220, control 0.075" in POST and "(0.075 on control, 0.220 after a partial decay)" in FLAT


def test_protocol_numbers():
    p = PARTIAL_PROTOCOL
    assert f"seeds {p['seeds'][0]}-{p['seeds'][-1]}" in FLAT
    assert f"dev seeds {p['dev_seeds'][0]}-{p['dev_seeds'][-1]}" in FLAT
    assert f"2,520 + {p['stagger']}k" in FLAT and f"ARL {p['hybrid_own_arl_factor']} x 2,520" in FLAT
