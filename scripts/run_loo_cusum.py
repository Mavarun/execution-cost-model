#!/usr/bin/env python3
"""Slice 15: a leave-one-out divergence alarm with a pruned pooled gate, on slice 14's book, 60 fresh seeds.

Writes artifacts/loo_cusum.{json,md}; the json is gitignored, the markdown is committed and a test checks
that a fresh run reproduces it. ~10 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from execution_cost.loo_eval import ARMS, loo_reading, run_loo_study  # noqa: E402

LABELS = {"ungated": "ungated WF-PARTIAL book", "CUSUM-IC/sleeve": "CUSUM-IC per sleeve (slice 12 x 4)",
          "CUSUM-IC/pooled": "one CUSUM-IC on the pooled edge (slice 13)",
          "LOO-pruned": "LOO divergence AND pooled on the pruned pool (slice 15)"}


def _cell(t: dict) -> str:
    return f"{t['mean']:+.3f} ± {t['se']:.3f} (p = {t['p']:.3f}, {t['wins']}/{t['n']})"


def render(o: dict) -> str:
    m = o["means"]
    lines = ["# A leave-one-out divergence alarm for a book whose sleeves do not die together (slice 15)", "",
             f"Seeds {o['seeds'][0]}-{o['seeds'][-1]}, 4 sleeves each; frozen in `loo_eval.LOO_PROTOCOL`. "
             "bps/day are book net returns after bar 2,520, out of sample and after costs.", "",
             "| arm | partial: book post bps/day | partial: dead sleeve bps/day | partial: live sleeves bps/day | "
             "partial: dead on | partial: live on | staggered: book post bps/day | control: live on | "
             "control: mean sleeve Sharpe |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        p, s, c = m["partial"][a], m["staggered"][a], m["control"][a]
        ctrl_on = (c["dead_on_post"] + 3 * c["live_on_post"]) / 4
        lines.append(f"| {LABELS[a]} | {p['post_bps']:.3f} | {p['dead_post_bps']:.3f} | {p['live_post_bps']:.3f} | "
                     f"{p['dead_on_post']:.3f} | {p['live_on_post']:.3f} | {s['post_bps']:.3f} | {ctrl_on:.3f} | "
                     f"{c['sleeve_sharpe']:.3f} |")
    lines += ["", "| gate - ungated | partial post bps/day (one-sided) | staggered post bps/day (one-sided) | "
              "control sleeve Sharpe | control cost 95% CI (sleeve Sharpe) |", "|---|---|---|---|---|"]
    for a in ("CUSUM-IC/sleeve", "CUSUM-IC/pooled", "LOO-pruned"):
        lo, hi = o["control_cost_ci"][a]
        lines.append(f"| {LABELS[a]} | {_cell(o['vs_ungated']['partial'][a])} | {_cell(o['vs_ungated']['staggered'][a])} | "
                     f"{_cell(o['control'][a])} | [{lo:.3f}, {hi:.3f}] |")
    ci = o["control_cost_ci"]["LOO-pruned"]
    lines += ["",
              f"H29 LOO-pruned - pooled, partial (one-sided): {_cell(o['vs_pooled_partial'])} -> **{o['H29']}**.",
              f"H30 LOO-pruned - ungated, partial (one-sided): {_cell(o['vs_ungated']['partial']['LOO-pruned'])} -> "
              f"**{o['H30']}**.",
              f"H31 LOO-pruned - pooled, staggered: {_cell(o['staggered_loo_minus_pooled'])}, one-sided 95% lower bound "
              f"{o['staggered_lower_bound']:+.3f} (margin -0.05) -> **{o['H31']}**.",
              f"H32 LOO-pruned control cost CI [{ci[0]:.3f}, {ci[1]:.3f}] (budget 0.10) -> **{o['H32']}**.", "",
              f"Recommend LOO-pruned over the pooled gate: **{o['recommend_loo']}**."]
    return "\n".join(lines) + "\n"


def render_posthoc(o: dict) -> str:
    lines = ["# Slice 15 post-hoc reading (decides nothing; same seeds 1700-1759)", "",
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
    lines += ["", "LOO ARL sweep (LOO CUSUM at k x 2,520; k = 4 is the frozen value):", "",
              "| k | partial: LOO - ungated bps/day | p (one-sided) | partial: LOO - pooled | dead on | live on | "
              "control cost | CI upper |", "|---|---|---|---|---|---|---|---|"]
    for k, r in o["arl_sweep"].items():
        lines.append(f"| {k} | {r['vs_ungated_bps']:+.3f} | {r['vs_ungated_p']:.3f} | {r['vs_pooled_bps']:+.3f} | "
                     f"{r['dead_on']:.3f} | {r['live_on']:.3f} | {r['control_cost']:.3f} | {r['control_cost_ci_hi']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "loo_cusum.json")
    ap.add_argument("--posthoc", action="store_true", help="write artifacts/loo_cusum_posthoc.md instead (~40 s)")
    a = ap.parse_args(argv)
    if a.posthoc:
        md = render_posthoc(loo_reading())
        a.out.with_name("loo_cusum_posthoc.md").write_text(md, encoding="utf-8")
        print(md)
        return 0
    o = run_loo_study()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(o, indent=2) + "\n", encoding="utf-8")
    md = render(o)
    a.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
