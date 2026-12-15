"""Slice 14 post-hoc reading: plumbing on 2 seeds, and the committed markdown reproduces (selects nothing)."""

import importlib.util
from pathlib import Path

from execution_cost.partial_eval import partial_reading

ROOT = Path(__file__).resolve().parents[1]


def test_reading_plumbing_on_two_seeds():
    o = partial_reading(seeds=(1600, 1601), own_ks=(4,))
    assert o["n"] == 2 and set(o["own_k_sweep"]) == {"4"}
    for r in o["loss_split"].values():
        assert abs(r["dead_part"] + r["live_part"] - r["total"]) < 1e-12


def test_committed_posthoc_markdown_reproduces(tmp_path):
    spec = importlib.util.spec_from_file_location("partial_ph", ROOT / "scripts" / "run_partial_cusum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--posthoc", "--out", str(tmp_path / "partial_cusum.json")]) == 0
    fresh = (tmp_path / "partial_cusum_posthoc.md").read_text(encoding="utf-8")
    assert fresh == (ROOT / "artifacts" / "partial_cusum_posthoc.md").read_text(encoding="utf-8")
    assert "partial 0.220, control 0.075" in fresh
