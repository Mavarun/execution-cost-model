"""The slice-15 script reproduces its committed markdown, and the decision is the pre-registered one."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_script_reproduces_the_committed_markdown(tmp_path):
    spec = importlib.util.spec_from_file_location("loo", ROOT / "scripts" / "run_loo_cusum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(tmp_path / "loo_cusum.json")]) == 0
    fresh = (tmp_path / "loo_cusum.md").read_text(encoding="utf-8")
    assert fresh == (ROOT / "artifacts" / "loo_cusum.md").read_text(encoding="utf-8")
    assert "(p = 0.000, 41/60) -> **True**.\nH30" in fresh and "(p = 1.000, 12/60) -> **False**.\nH31" in fresh
    assert "(margin -0.05) -> **True**." in fresh and "(budget 0.10) -> **True**." in fresh
    assert "Recommend LOO-pruned over the pooled gate: **True**." in fresh
