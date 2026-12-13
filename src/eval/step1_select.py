"""P8' Step 1 (D53, REPORT §19): pick E* among the P8' screening arms from their screen scores.

  python src/eval/step1_select.py [--cand <run id> ...]        (default candidates: the three P8' arms, those that have a score)

Rule D53: eligible iff screen pass count >= pass(E1 beta = 1 top-64) - 2 = 83; E* = the eligible arm with the lowest forwards per
solve (ties -> the higher pass count, then the smaller tau loss vs the A0 screen). No eligible new arm -> E* = E1 beta = 1 top-64
(the P7' arm, default). References: runs/p7_screen_A0_greedy and runs/p7_screen_E1_b1_top64_greedy (screen_score.json).
Writes runs/p8/step1_select.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDS = ["p8_screen_E1_b0p5_top64_greedy", "p8_screen_E1_b1_tau64_greedy", "p8_screen_E1_b0p75_top64_greedy"]
REF_A0, REF_B1 = "p7_screen_A0_greedy", "p7_screen_E1_b1_top64_greedy"


def score_of(run_id: str) -> dict | None:
    p = ROOT / "runs" / run_id / "screen_score.json"
    return json.loads(p.read_text()) if p.exists() else None


def select(scores: dict[str, dict], a0: dict, ref: dict, pass_margin: int = 2) -> dict:
    rows = []
    for run, s in scores.items():
        fps = s["forwards_per_solve"]
        rows.append({"run": run, "pass": s["pass_total"], "forwards_per_solve": fps, "tau_mean": s["tau_mean"], "truncated": s["truncated"], "loop_share_loopers": s["loopers"]["loop_share_mean"],
                     "eligible": s["pass_total"] >= ref["pass_total"] - pass_margin})
    elig = [r for r in rows if r["eligible"] and r["forwards_per_solve"] is not None]
    elig.sort(key=lambda r: (r["forwards_per_solve"], -r["pass"], -(a0["tau_mean"] - r["tau_mean"])))
    star = elig[0]["run"] if elig else REF_B1
    return {"rule": "D53: eligible iff pass >= E1 beta1 top-64 - 2; E* = lowest forwards/solve among eligible; default E1 beta1 top-64", "reference_A0": {k: a0[k] for k in ("pass_total", "forwards_per_solve", "tau_mean", "truncated")},
            "reference_b1": {k: ref[k] for k in ("pass_total", "forwards_per_solve", "tau_mean", "truncated")}, "candidates": rows, "E_star": star, "E_star_is_default": star == REF_B1,
            "n_candidates_scored": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", default=[])
    args = ap.parse_args()
    cands = args.cand or CANDS
    scores = {c: s for c in cands if (s := score_of(c)) is not None}
    out = select(scores, score_of(REF_A0), score_of(REF_B1))
    print(json.dumps(out, indent=1))
    (ROOT / "runs/p8/step1_select.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
