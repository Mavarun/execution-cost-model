"""The slice-12 script reproduces its committed markdown, and the decision is the pre-registered one."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_script_reproduces_the_committed_markdown(tmp_path):
    spec = importlib.util.spec_from_file_location("ic", ROOT / "scripts" / "run_ic_cusum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(tmp_path / "ic_cusum.json")]) == 0
    fresh = (tmp_path / "ic_cusum.md").read_text(encoding="utf-8")
    assert fresh == (ROOT / "artifacts" / "ic_cusum.md").read_text(encoding="utf-8")
    assert "H19 (control cost CI upper end < 0.1): **False**; H20 (post-decay gain over ungated): **True**" in fresh
    assert "H21 (post-decay gain over CUSUM-S0.75): **False**; recommend CUSUM-IC: **False**" in fresh
