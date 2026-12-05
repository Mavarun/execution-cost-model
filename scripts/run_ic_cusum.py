#!/usr/bin/env python3
"""Slice 12: a CUSUM on the signal's edge (ic_record) vs the shrunk PnL CUSUM, frozen protocol, 60 fresh seeds.

Writes artifacts/ic_cusum.{json,md}; the json is gitignored, the markdown is committed and a test
checks that a fresh run reproduces it. ~3 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from execution_cost.cusum_eval import IC_ARMS, run_ic_study  # noqa: E402

LABELS = {"ungated": "ungated WF-PARTIAL", "CUSUM-S": "CUSUM-S0.75 on net PnL (slice 8/10)",
          "CUSUM-IC": "CUSUM-IC on the signal edge"}


def _cell(t: dict) -> str:
    return f"{t['mean']:+.3f} ± {t['se']:.3f} (p = {t['p']:.3f}, {t['wins']}/{t['n']})"


def render(o: dict) -> str:
    m = o["means"]
    lines = ["# CUSUM on the signal edge vs on the net PnL (slice 12)", "",
             f"Seeds {o['seeds'][0]}-{o['seeds'][-1]}; frozen in `cusum_eval.IC_PROTOCOL`.", "",
             "| arm | decay: post bps/day | decay: on post | flip: post bps/day | control: OOS net Sharpe | control: on after bar 2,520 | control: switches |",
             "|---|---|---|---|---|---|---|"]
    for a in IC_ARMS:
        lines.append(f"| {LABELS[a]} | {m['decay'][a]['post_bps']:.3f} | {m['decay'][a]['share_on_post']:.3f} | "
                     f"{m['flip'][a]['post_bps']:.3f} | {m['control'][a]['oos_sharpe']:.3f} | "
                     f"{m['control'][a]['share_on_post']:.3f} | {m['control'][a]['switches']:.1f} |")
    lines += ["", "| gate - ungated | decay post bps/day (one-sided) | flip post bps/day (one-sided) | control OOS Sharpe | control cost 95% CI |",
              "|---|---|---|---|---|"]
    for a in ("CUSUM-S", "CUSUM-IC"):
        t = o["tests"][a]
        lo, hi = o["control_cost_ci"][a]
        lines.append(f"| {LABELS[a]} | {_cell(t['decay_post_bps'])} | {_cell(t['flip_post_bps'])} | "
                     f"{_cell(t['control_sharpe'])} | [{lo:.3f}, {hi:.3f}] |")
    h = o["ic_vs_pnl"]
    lines += ["", f"CUSUM-IC - CUSUM-S0.75: decay post bps/day {_cell(h['decay_post_bps'])} (one-sided); "
              f"control OOS Sharpe {_cell(h['control_sharpe'])} (two-sided).", "",
              f"H19 (control cost CI upper end < 0.1): **{o['H19']}**; H20 (post-decay gain over ungated): "
              f"**{o['H20']}**; H21 (post-decay gain over CUSUM-S0.75): **{o['H21']}**; recommend CUSUM-IC: "
              f"**{o['recommend']}**."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "ic_cusum.json")
    a = ap.parse_args(argv)
    o = run_ic_study()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(o, indent=2) + "\n", encoding="utf-8")
    md = render(o)
    a.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
