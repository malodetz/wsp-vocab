"""P7' Step 3 scoring (D44 of SPEC §8 amendment 2026-12-11): the screening metrics of one run on the D43 screen and the
promotion check against the A0 screen run.

  python src/eval/screen_score.py --run-id <rid> [--baseline p7_screen_A0_greedy] [--json out.json]

Per run: loop share on the looper half (sum of loop shares / n loopers), pass count on the non-looper half, pass count on
the looper half, target forwards per solve on the whole screen (sum spec_verify_ct / passes), τ, truncation share, tokens
per solve. D44 (greedy): loop_share_loopers <= 0.70 x A0 AND pass_nonloopers >= A0 - 1 AND forwards_per_solve < A0.
The screen's non-loopers are FINISHED CLEAN answers of the A0 SELECT run (SELECT has no pass labels); pass is the stock
evaluator's grade of the code after </think>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.loops import analyse_ids  # noqa: E402
from src.eval.metrics import load_eval  # noqa: E402

SCREEN = ROOT / "runs/p7/screen_set.json"


def score(run_id: str) -> dict:
    d = ROOT / "runs" / run_id
    rows = [json.loads(l) for l in (d / "outputs.jsonl").read_text().splitlines() if l.strip()]
    try:
        ev = load_eval(run_id)
    except FileNotFoundError:
        ev = {}
    ss = json.loads(SCREEN.read_text())
    loopers, nonloop = set(ss["loopers"]), set(ss["nonloopers"])
    per = []
    for r in rows:
        g = r.get("gen_ids")
        if g is None:
            from transformers import AutoTokenizer

            from src.model.base import t3_model_dir
            tok = AutoTokenizer.from_pretrained(t3_model_dir()); g = tok.encode(r["text"], add_special_tokens=False)
        a = analyse_ids(g)
        per.append({**a, "question_id": r["question_id"], "half": "looper" if r["question_id"] in loopers else ("nonlooper" if r["question_id"] in nonloop else "other"),
                    "pass": ev.get(r["question_id"]), "nfe": r["nfe"]["nfe_tgt"], "tokens": r["out_tokens"], "truncated": r["truncated"], "tau": r["nfe"]["tau"]})
    def half(h):
        xs = [p for p in per if p["half"] == h]
        return {"n": len(xs), "loop_share_mean": (sum(p["loop_share"] for p in xs) / len(xs)) if xs else None, "n_loop_label": sum(p["label"] == "loop" for p in xs),
                "pass": sum(1 for p in xs if p["pass"]), "truncated": sum(p["truncated"] for p in xs), "nfe": sum(p["nfe"] for p in xs), "tokens": sum(p["tokens"] for p in xs),
                "tokens_mean": (sum(p["tokens"] for p in xs) / len(xs)) if xs else None}
    L, N = half("looper"), half("nonlooper")
    nfe = sum(p["nfe"] for p in per); tok = sum(p["tokens"] for p in per); passes = sum(1 for p in per if p["pass"])
    taus = [p["tau"] for p in per if p["tau"]]
    return {"run": run_id, "n": len(per), "pass_total": passes, "pass_rate": passes / max(len(per), 1), "nfe_total": nfe, "tokens_total": tok,
            "forwards_per_solve": (nfe / passes) if passes else None, "tokens_per_solve": (tok / passes) if passes else None,
            "tau_mean": (sum(taus) / len(taus)) if taus else None, "truncated": sum(p["truncated"] for p in per), "loop_label": sum(p["label"] == "loop" for p in per),
            "loop_token_share": sum(p["loop_share"] * p["n_gen"] for p in per) / max(tok, 1),
            "loopers": L, "nonloopers": N, "onset_median_loopers": sorted(p["onset"] for p in per if p["half"] == "looper" and p["onset"] is not None)[len([p for p in per if p["half"] == "looper" and p["onset"] is not None]) // 2] if any(p["half"] == "looper" and p["onset"] is not None for p in per) else None,
            "per_answer": per}


def d44(arm: dict, a0: dict) -> dict:
    rel = (arm["loopers"]["loop_share_mean"] / a0["loopers"]["loop_share_mean"]) if (a0["loopers"]["loop_share_mean"] and arm["loopers"]["loop_share_mean"] is not None) else None
    c1 = rel is not None and rel <= 0.70
    c2 = arm["nonloopers"]["pass"] >= a0["nonloopers"]["pass"] - 1
    c3 = (arm["forwards_per_solve"] is not None and a0["forwards_per_solve"] is not None and arm["forwards_per_solve"] < a0["forwards_per_solve"])
    return {"loop_share_rel": rel, "loop_share_down_30pct": c1, "pass_nonloopers": f"{arm['nonloopers']['pass']} vs A0 {a0['nonloopers']['pass']}", "pass_nonloopers_ok": c2,
            "forwards_per_solve": f"{arm['forwards_per_solve']} vs A0 {a0['forwards_per_solve']}", "forwards_lower": c3, "promoted": bool(c1 and c2 and c3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--baseline", default="p7_screen_A0_greedy")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    s = score(args.run_id)
    out = {k: v for k, v in s.items() if k != "per_answer"}
    try:
        a0 = score(args.baseline); out["d44"] = d44(s, a0); out["d44"]["baseline"] = args.baseline
    except FileNotFoundError:
        out["d44"] = None
    print(json.dumps(out, indent=1))
    p = ROOT / "runs" / args.run_id / "screen_score.json"
    p.write_text(json.dumps({**out, "per_answer": s["per_answer"]}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
