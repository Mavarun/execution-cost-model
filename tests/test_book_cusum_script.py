"""The slice-13 script reproduces its committed markdown, and the decision is the pre-registered one."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_script_reproduces_the_committed_markdown(tmp_path):
    spec = importlib.util.spec_from_file_location("book", ROOT / "scripts" / "run_book_cusum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--out", str(tmp_path / "book_cusum.json")]) == 0
    fresh = (tmp_path / "book_cusum.md").read_text(encoding="utf-8")
    assert fresh == (ROOT / "artifacts" / "book_cusum.md").read_text(encoding="utf-8")
    assert "H22 (pooled control cost CI upper end < 0.1): **True**; H23 (pooled post-decay gain over ungated): **True**" in fresh
    assert "H24 (pooled post-decay gain over per-sleeve gates): **True**; recommend pooled CUSUM-IC: **True**" in fresh
