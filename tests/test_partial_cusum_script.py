"""The slice-14 script reproduces its committed markdown, and the decision is the pre-registered one."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_script_reproduces_the_committed_markdown(tmp_path):
    spec = importlib.util.spec_from_file_location("partial", ROOT / "scripts" / "run_partial_cusum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(tmp_path / "partial_cusum.json")]) == 0
    fresh = (tmp_path / "partial_cusum.md").read_text(encoding="utf-8")
    assert fresh == (ROOT / "artifacts" / "partial_cusum.md").read_text(encoding="utf-8")
    assert "-> **True**.\nH26" in fresh and "(p = 0.826, 28/60) -> **False**." in fresh
    assert "(margin -0.05) -> **True**." in fresh and "(budget 0.10) -> **False**." in fresh
    assert "Recommend the hybrid over the pooled gate: **False**." in fresh
