"""P7' Step 4/5 scoring: D41 acceptance of a run on DEV-EDIT (or DEV-VAL) against the A0 run of the same part.

  python src/eval/accept_score.py --run-id <rid> [--baseline lfm2_a0_dev_edit_ctx32k] [--a1b lfm2_a1b8192_dev_val_ctx32k]

D41: pass@1 >= A0 - 2 pp AND target forwards per solve <= 0.80 x A0 (DEV-EDIT: >= 0.600 and <= 2,990).
Reports pass@1, paired delta with bootstrap CI, fixed/broken, forwards per solve, tokens per solve, tau, truncation share,
loop share (D42 labels), rounds spent after onset (tokens_after / tau_answer). `--a1b` adds the reference line of the
A1b-8192 run of the same part when present.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.loops import analyse_ids  # noqa: E402
from src.eval.metrics import bootstrap_ci, load_eval, mcnemar_exact  # noqa: E402


def run_stats(run_id: str) -> dict:
    d = ROOT / "runs" / run_id
    rows = [json.loads(l) for l in (d / "outputs.jsonl").read_text().splitlines() if l.strip()]
    ev = load_eval(run_id)
    per = []
    for r in rows:
        g = r.get("gen_ids")
        if g is None:
            from transformers import AutoTokenizer

            from src.model.base import t3_model_dir
            tok = AutoTokenizer.from_pretrained(t3_model_dir()); g = tok.encode(r["text"], add_special_tokens=False)
        a = analyse_ids(g)
        per.append({**a, "question_id": r["question_id"], "pass": ev.get(r["question_id"], False), "nfe": r["nfe"]["nfe_tgt"], "tokens": r["out_tokens"], "truncated": r["truncated"],
                    "tau": r["nfe"]["tau"], "phases": len(r["nfe"].get("phases") or [])})
    common = [p for p in per if p["question_id"] in ev]
    passes = sum(1 for p in common if p["pass"])
    nfe = sum(p["nfe"] for p in common); tok = sum(p["tokens"] for p in common)
    taus = [p["tau"] for p in common if p["tau"]]
    after = sum(p["loop_share"] * p["tokens"] for p in common)
    return {"run": run_id, "n": len(common), "pass": passes, "pass@1": passes / max(len(common), 1), "nfe_total": nfe, "tokens_total": tok,
            "forwards_per_solve": (nfe / passes) if passes else None, "tokens_per_solve": (tok / passes) if passes else None,
            "tau_mean": (sum(taus) / len(taus)) if taus else None, "tau_pooled": (tok / nfe) if nfe else None,
            "truncated": sum(p["truncated"] for p in common), "loop_label": sum(p["label"] == "loop" for p in common),
            "loop_token_share": after / max(tok, 1), "rounds_after_onset": sum(p["loop_share"] * p["tokens"] / p["tau"] for p in common if p["tau"]),
            "per": {p["question_id"]: p for p in common}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--a1b", default=None)
    args = ap.parse_args()
    s = run_stats(args.run_id)
    base_id = args.baseline or ("lfm2_a0_dev_val_ctx32k" if json.loads((ROOT / "runs" / args.run_id / "config.json").read_text())["part"] == "dev_val" else "lfm2_a0_dev_edit_ctx32k")
    b = run_stats(base_id)
    common = sorted(set(s["per"]) & set(b["per"]))
    xs = [s["per"][q]["pass"] for q in common]; ms = [b["per"][q]["pass"] for q in common]
    point, lo, hi = bootstrap_ci(xs, ms)
    fixed = sum(1 for a, c in zip(xs, ms) if a and not c); broken = sum(1 for a, c in zip(xs, ms) if c and not a)
    c1 = s["pass@1"] >= b["pass@1"] - 0.02
    c2 = (s["forwards_per_solve"] is not None and s["forwards_per_solve"] <= 0.80 * b["forwards_per_solve"])
    out = {"run": args.run_id, "baseline": base_id, "n": s["n"], "pass@1": s["pass@1"], "pass@1_baseline": b["pass@1"], "delta_pp": 100 * point, "ci95": [100 * lo, 100 * hi], "fixed": fixed, "broken": broken, "mcnemar_p": mcnemar_exact(fixed, broken),
           "forwards_per_solve": s["forwards_per_solve"], "forwards_per_solve_baseline": b["forwards_per_solve"], "ratio": (s["forwards_per_solve"] / b["forwards_per_solve"]) if s["forwards_per_solve"] else None,
           "tokens_per_solve": s["tokens_per_solve"], "tokens_per_solve_baseline": b["tokens_per_solve"], "tau_mean": s["tau_mean"], "tau_pooled": s["tau_pooled"], "tau_pooled_baseline": b["tau_pooled"],
           "truncated": s["truncated"], "truncated_baseline": b["truncated"], "loop_label": s["loop_label"], "loop_label_baseline": b["loop_label"],
           "loop_token_share": s["loop_token_share"], "loop_token_share_baseline": b["loop_token_share"], "rounds_after_onset": s["rounds_after_onset"], "rounds_after_onset_baseline": b["rounds_after_onset"],
           "rounds_share_after_onset": s["rounds_after_onset"] / max(s["nfe_total"], 1), "nfe_total": s["nfe_total"], "nfe_total_baseline": b["nfe_total"],
           "d41": {"rule": "pass@1 >= A0 - 2 pp AND forwards/solve <= 0.80 x A0", "pass_ok": c1, "forwards_ok": c2, "accepted": bool(c1 and c2)}}
    if args.a1b:
        try:
            a = run_stats(args.a1b)
            out["a1b_reference"] = {k: a[k] for k in ("run", "pass@1", "forwards_per_solve", "tokens_per_solve", "tau_mean", "truncated")}
        except FileNotFoundError:
            pass
    print(json.dumps(out, indent=1))
    (ROOT / "runs" / args.run_id / "accept_score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
