#!/usr/bin/env python3
"""Slice 14: the pooled CUSUM gate under partial and staggered decays, and the hybrid gate, 60 fresh seeds.

Writes artifacts/partial_cusum.{json,md}; the json is gitignored, the markdown is committed and a test
checks that a fresh run reproduces it. ~30 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from execution_cost.partial_eval import ARMS, partial_reading, run_partial_study  # noqa: E402

LABELS = {"ungated": "ungated WF-PARTIAL book", "CUSUM-IC/sleeve": "CUSUM-IC per sleeve (slice 12 x 4)",
          "CUSUM-IC/pooled": "one CUSUM-IC on the pooled edge (slice 13)",
          "hybrid": "hybrid: pooled AND own CUSUM at 4 x ARL"}


def _cell(t: dict) -> str:
    return f"{t['mean']:+.3f} ± {t['se']:.3f} (p = {t['p']:.3f}, {t['wins']}/{t['n']})"


def render(o: dict) -> str:
    m = o["means"]
    lines = ["# The pooled CUSUM gate when sleeves do not die together (slice 14)", "",
             f"Seeds {o['seeds'][0]}-{o['seeds'][-1]}, 4 sleeves each; frozen in `partial_eval.PARTIAL_PROTOCOL`. "
             "bps/day are book net returns after bar 2,520, out of sample and after costs.", "",
             "| arm | partial: book post bps/day | partial: dead sleeve bps/day | partial: live sleeves bps/day | "
             "partial: dead on | partial: live on | staggered: book post bps/day | control: mean sleeve Sharpe | control: book Sharpe |",
             "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        p, s, c = m["partial"][a], m["staggered"][a], m["control"][a]
        lines.append(f"| {LABELS[a]} | {p['post_bps']:.3f} | {p['dead_post_bps']:.3f} | {p['live_post_bps']:.3f} | "
                     f"{p['dead_on_post']:.3f} | {p['live_on_post']:.3f} | {s['post_bps']:.3f} | "
                     f"{c['sleeve_sharpe']:.3f} | {c['book_sharpe']:.3f} |")
    lines += ["", "| gate - ungated | partial post bps/day (one-sided) | staggered post bps/day (one-sided) | "
              "control sleeve Sharpe | control cost 95% CI (sleeve Sharpe) |", "|---|---|---|---|---|"]
    for a in ("CUSUM-IC/sleeve", "CUSUM-IC/pooled", "hybrid"):
        lo, hi = o["control_cost_ci"][a]
        lines.append(f"| {LABELS[a]} | {_cell(o['vs_ungated']['partial'][a])} | {_cell(o['vs_ungated']['staggered'][a])} | "
                     f"{_cell(o['control'][a])} | [{lo:.3f}, {hi:.3f}] |")
    lines += ["",
              f"H25 per sleeve - pooled, partial (one-sided): {_cell(o['H25_test'])} -> **{o['H25']}**.",
              f"H26 hybrid - pooled, partial (one-sided): {_cell(o['H26_test'])} -> **{o['H26']}**.",
              f"H27 hybrid - pooled, staggered: {_cell(o['staggered_hybrid_minus_pooled'])}, one-sided 95% lower bound "
              f"{o['staggered_lower_bound']:+.3f} (margin -0.05) -> **{o['H27']}**.",
              f"H28 hybrid control cost CI [{o['control_cost_ci']['hybrid'][0]:.3f}, {o['control_cost_ci']['hybrid'][1]:.3f}] "
              f"(budget 0.10) -> **{o['H28']}**.", "",
              f"Recommend the hybrid over the pooled gate: **{o['recommend_hybrid']}**."]
    return "\n".join(lines) + "\n"


def render_posthoc(o: dict) -> str:
    lines = ["# Slice 14 post-hoc reading (decides nothing; same seeds 1600-1659)", "",
             "Partial market, book net bps/day after the break minus the ungated book's, split by sleeve:", "",
             "| arm | dead sleeve part | live sleeves part | total |", "|---|---|---|---|"]
    for a, r in o["loss_split"].items():
        lines.append(f"| {LABELS[a]} | {r['dead_part']:+.3f} | {r['live_part']:+.3f} | {r['total']:+.3f} |")
    lines += ["", "Bars from the break to the dead sleeve's first off bar (never off = rest of the path):", "",
              "| arm | median | never off | slower / faster than its own gate | Wilcoxon p |", "|---|---|---|---|---|"]
    for a, r in o["dead_delay"].items():
        cmp_ = f"{r['vs_own_slower']} / {r['vs_own_faster']}" if "vs_own_slower" in r else "-"
        pv = f"{r['wilcoxon_p']:.4f}" if "wilcoxon_p" in r else "-"
        lines.append(f"| {LABELS[a]} | {r['median']:.1f} | {r['never_off']} | {cmp_} | {pv} |")
    lo = o["pooled_live_off"]
    lines += ["", f"Pooled gate, share of post-break bars a live sleeve is off: partial {lo['partial']:.3f}, "
              f"control {lo['control']:.3f}.", "",
              "Hybrid own-ARL sweep (own CUSUM at k x 2,520; k = 4 is the frozen hybrid):", "",
              "| k | partial: hybrid - pooled bps/day | p (one-sided) | dead on | live on | control cost | CI upper |",
              "|---|---|---|---|---|---|---|"]
    for k, r in o["own_k_sweep"].items():
        lines.append(f"| {k} | {r['partial_gain_bps']:+.3f} | {r['partial_gain_p']:.3f} | {r['dead_on']:.3f} | "
                     f"{r['live_on']:.3f} | {r['control_cost']:.3f} | {r['control_cost_ci_hi']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "partial_cusum.json")
    ap.add_argument("--posthoc", action="store_true", help="write artifacts/partial_cusum_posthoc.md instead (~40 s)")
    a = ap.parse_args(argv)
    if a.posthoc:
        md = render_posthoc(partial_reading())
        a.out.with_name("partial_cusum_posthoc.md").write_text(md, encoding="utf-8")
        print(md)
        return 0
    o = run_partial_study()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(o, indent=2) + "\n", encoding="utf-8")
    md = render(o)
    a.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
