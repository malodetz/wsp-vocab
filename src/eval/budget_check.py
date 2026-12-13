"""P8' Step 0 (P67): does the fixed budget driver reproduce an old budget run? (comparison on the common question ids)

  python src/eval/budget_check.py --run-id <new run> [--old p7_dev_edit_A1b8192_only] [--json out.json]

Per common problem: pass agreement (both pass / both fail / fixed / broken), forced-continuation agreement, text identity
(identical, or the first-divergence character position), committed tokens and target forwards. Totals per run: pass,
tokens, forwards, tau, decode tok/s, the P67 cross-check flags. P58 applies: greedy texts depend on the batch composition,
so "reproduces" is read as (i) the cross-check passes, (ii) pass and the forced set agree, (iii) texts are identical up
to the P58 scale (median first divergence reported next to the P5b' reference of 139 tokens).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import load_eval  # noqa: E402


def first_div_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def load(run_id: str) -> dict:
    d = ROOT / "runs" / run_id
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (d / "outputs.jsonl").read_text().splitlines() if l.strip()}
    try:
        ev = load_eval(run_id)
    except FileNotFoundError:
        ev = {}
    m = json.loads((d / "metrics.json").read_text())
    return {"rows": rows, "ev": ev, "metrics": m}


def forced_of(r: dict) -> bool:
    return len(r["nfe"].get("phases") or []) > 1


def compare(new_id: str, old_id: str) -> dict:
    N, O = load(new_id), load(old_id)
    common = [q for q in N["rows"] if q in O["rows"]]
    per = []
    for q in common:
        a, b = N["rows"][q], O["rows"][q]
        pa, pb = N["ev"].get(q), O["ev"].get(q)
        fa, fb = forced_of(a), forced_of(b)
        same_text = a["text"] == b["text"]
        div = None if same_text else first_div_chars(a["text"], b["text"])
        # token position of the divergence (by the new run's ids when the texts share a prefix of >= 1,024 chars: approximate)
        per.append({"question_id": q, "pass_new": pa, "pass_old": pb, "forced_new": fa, "forced_old": fb, "same_text": same_text, "first_div_chars": div,
                    "tokens_new": a["out_tokens"], "tokens_old": b["out_tokens"], "fwd_new": a["nfe"]["nfe_tgt"], "fwd_old": b["nfe"]["nfe_tgt"],
                    "finish_new": a["finish"], "finish_old": b["finish"]})
    def agg(X, suf):
        rows = [p for p in per]
        tok = sum(p[f"tokens_{suf}"] for p in rows); fwd = sum(p[f"fwd_{suf}"] for p in rows)
        return {"pass": sum(1 for p in rows if p[f"pass_{suf}"]), "forced": sum(1 for p in rows if p[f"forced_{suf}"]), "tokens": tok, "forwards": fwd, "tau_pooled": (tok / fwd) if fwd else None,
                "truncated": sum(1 for q in common if X["rows"][q]["truncated"]), "decode_tok_per_s": X["metrics"]["nfe"].get("decode_tokens_per_s"), "engine_wall_s": X["metrics"]["nfe"].get("engine_wall_s")}
    A, B = agg(N, "new"), agg(O, "old")
    both = [p for p in per if p["pass_new"] is not None and p["pass_old"] is not None]
    divs = sorted(p["first_div_chars"] for p in per if p["first_div_chars"] is not None)
    out = {"new": new_id, "old": old_id, "n_common": len(common), "new_totals": A, "old_totals": B,
           "pass": {"both_pass": sum(1 for p in both if p["pass_new"] and p["pass_old"]), "both_fail": sum(1 for p in both if not p["pass_new"] and not p["pass_old"]),
                    "fixed": sum(1 for p in both if p["pass_new"] and not p["pass_old"]), "broken": sum(1 for p in both if p["pass_old"] and not p["pass_new"]), "n_graded": len(both)},
           "forced_agreement": {"both": sum(1 for p in per if p["forced_new"] and p["forced_old"]), "new_only": [p["question_id"] for p in per if p["forced_new"] and not p["forced_old"]],
                               "old_only": [p["question_id"] for p in per if p["forced_old"] and not p["forced_new"]]},
           "text": {"n_identical": sum(1 for p in per if p["same_text"]), "n_different": len(divs), "first_div_chars_median": (statistics.median(divs) if divs else None),
                    "first_div_chars_min": (divs[0] if divs else None), "n_identical_among_both_unforced": sum(1 for p in per if p["same_text"] and not p["forced_new"] and not p["forced_old"]),
                    "n_both_unforced": sum(1 for p in per if not p["forced_new"] and not p["forced_old"])},
           "cross_check": {"new_ok": N["metrics"]["nfe"].get("cross_check_ok"), "old_ok": O["metrics"]["nfe"].get("cross_check_ok"),
                           "new_budget": {k: v for k, v in (N["metrics"]["nfe"].get("cross_check_budget") or {}).items() if k not in ("first5", "rule")},
                           "new_retractions": N["metrics"].get("retractions_total"), "old_retractions": O["metrics"].get("retractions_total")},
           "per_problem": per}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--old", default="p7_dev_edit_A1b8192_only")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = compare(args.run_id, args.old)
    out["verdict"] = {k: out[k] for k in ("n_common", "new_totals", "old_totals", "pass", "forced_agreement", "text", "cross_check")}
    print(json.dumps(out["verdict"], indent=1))
    (ROOT / "runs" / args.run_id / "budget_check.json").write_text(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    main()
