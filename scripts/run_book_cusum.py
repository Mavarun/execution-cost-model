#!/usr/bin/env python3
"""Slice 13: one CUSUM on the edge pooled across a 4-sleeve book vs a CUSUM per sleeve, frozen protocol, 60 fresh seeds.

Writes artifacts/book_cusum.{json,md}; the json is gitignored, the markdown is committed and a test
checks that a fresh run reproduces it. ~25 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from execution_cost.book_eval import BOOK_ARMS, run_book_study  # noqa: E402

LABELS = {"ungated": "ungated WF-PARTIAL book", "CUSUM-IC/sleeve": "CUSUM-IC per sleeve (slice 12 x 4)",
          "CUSUM-IC/pooled": "one CUSUM-IC on the pooled edge"}


def _cell(t: dict) -> str:
    return f"{t['mean']:+.3f} ± {t['se']:.3f} (p = {t['p']:.3f}, {t['wins']}/{t['n']})"


def render(o: dict) -> str:
    m = o["means"]
    lines = ["# One CUSUM on the pooled edge of a 4-sleeve book vs a CUSUM per sleeve (slice 13)", "",
             f"Seeds {o['seeds'][0]}-{o['seeds'][-1]}, {o['k']} sleeves each; frozen in `book_eval.BOOK_PROTOCOL`.", "",
             "| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: book Sharpe | control: mean sleeve Sharpe | control: on after bar 2,520 | control: switches per sleeve |",
             "|---|---|---|---|---|---|---|---|"]
    for a in BOOK_ARMS:
        lines.append(f"| {LABELS[a]} | {m['decay'][a]['post_bps']:.3f} | {m['decay'][a]['share_on_post']:.3f} | "
                     f"{m['flip'][a]['post_bps']:.3f} | {m['control'][a]['book_sharpe']:.3f} | "
                     f"{m['control'][a]['sleeve_sharpe']:.3f} | {m['control'][a]['share_on_post']:.3f} | "
                     f"{m['control'][a]['switches']:.2f} |")
    lines += ["", "| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control sleeve Sharpe | control book Sharpe | control cost 95% CI (sleeve Sharpe) |",
              "|---|---|---|---|---|---|"]
    for a in ("CUSUM-IC/sleeve", "CUSUM-IC/pooled"):
        t = o["tests"][a]
        lo, hi = o["control_cost_ci"][a]
        lines.append(f"| {LABELS[a]} | {_cell(t['decay_post_bps'])} | {_cell(t['flip_post_bps'])} | "
                     f"{_cell(t['control_sleeve_sharpe'])} | {_cell(t['control_book_sharpe'])} | [{lo:.3f}, {hi:.3f}] |")
    h = o["pooled_vs_sleeve"]
    lines += ["", f"Pooled - per sleeve: decay post bps/day {_cell(h['decay_post_bps'])} (one-sided); flip post bps/day "
              f"{_cell(h['flip_post_bps'])} (one-sided); control sleeve Sharpe {_cell(h['control_sleeve_sharpe'])} (two-sided).", "",
              f"H22 (pooled control cost CI upper end < 0.1): **{o['H22']}**; H23 (pooled post-decay gain over ungated): "
              f"**{o['H23']}**; H24 (pooled post-decay gain over per-sleeve gates): **{o['H24']}**; recommend pooled "
              f"CUSUM-IC: **{o['recommend']}**."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "book_cusum.json")
    a = ap.parse_args(argv)
    o = run_book_study()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(o, indent=2) + "\n", encoding="utf-8")
    md = render(o)
    a.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
