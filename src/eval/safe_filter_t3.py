"""R3 safe filter (v1 stat-v2-safe rule, D21): disable merged tokens with >= 1 spurious emission or >= 1 attributed
broken answer, judged on DEV-EDIT ladder runs (greedy, DSpark on) against the stock-prompt M0 on DEV-EDIT.

  .venv/bin/python src/eval/safe_filter_t3.py --runs p4_R1_E0_dev_edit p4_R2_L1_dev_edit --tokens runs/p3/TS3-64/tokens.json --rows runs/p4/rows_TS3-64/rows_E0.npz --out runs/p4/safe_TS3-64

Spurious emission (v1 emissions.py): an emitted merged token before the first divergence from M0 whose sequence does
NOT occur in M0's text at that position. Attributed broken answer: a failed answer whose first divergence from M0
coincides with a merged emission (distance 0). Writes <out>/tokens.json (kept tokens only), <out>/rows.npz (kept rows),
<out>/safe_freeze.json (per-token counts, kept set, sha256). Tokens absent from the export keep their original
padding rows and are therefore never emitted (reservoir rows: norm 0.43 vs 0.85 trained; v1 F7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.emissions import classify, first_divergence, spans_from_gen_ids  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--rows", required=True, help="rows.npz to subset (the arm the safe set is derived from)")
    ap.add_argument("--m0-run", default="lfm2_a0_dev_edit_ctx32k")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    patch = TokenPatch.load(args.tokens)
    from tokenizers import Tokenizer

    from src.model.base import t3_model_dir

    hf = Tokenizer.from_file(str(Path(t3_model_dir()) / "tokenizer.json"))
    m0 = {}
    for l in (ROOT / "runs" / args.m0_run / "outputs.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l); m0[r["question_id"]] = r["text"]
    per = {a: {"emitted": 0, "correct": 0, "spurious": 0, "after": 0, "attributed_broken": 0, "in_runs": 0} for a in patch.seq_of}
    for run in args.runs:
        rd = ROOT / "runs" / run
        recs = [json.loads(l) for l in (rd / "outputs.jsonl").read_text().splitlines() if l.strip()]
        graded = {}
        ev = rd / "custom_outputs_codegeneration_output_eval_all.json"
        if ev.exists():
            for e in json.loads(ev.read_text()):
                graded[e["question_id"]] = bool(e["graded_list"][0]) if e["graded_list"] else False
        for r in recs:
            if r["question_id"] not in m0 or not r.get("gen_ids"):
                continue
            d = first_divergence(r["text"], m0[r["question_id"]])
            spans, em = spans_from_gen_ids(r["gen_ids"], patch, hf)
            em = classify(em, m0[r["question_id"]], d)
            passes = graded.get(r["question_id"])
            for e in em:
                a = e["new_id"]
                per[a]["emitted"] += 1
                per[a][e["cls"]] = per[a].get(e["cls"], 0) + 1
                if passes is False and e["start"] <= d <= e["end"] and e["cls"] in ("correct", "spurious"):  # the first divergence from M0 lies at/inside the merged token (v1: distance 0)
                    per[a]["attributed_broken"] += 1
    keep = sorted(a for a, c in per.items() if c["spurious"] == 0 and c["attributed_broken"] == 0)
    disabled = sorted(a for a in per if a not in keep)
    rows = dict(np.load(ROOT / args.rows))
    idx = [int(np.where(rows["ids"] == a)[0][0]) for a in keep]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    sub = {k: rows[k][idx] for k in rows}
    np.savez(out / "rows.npz", **sub)
    TokenPatch({a: list(patch.seq_of[a]) for a in keep}, vocab_size=patch.V, first_added_id=patch.first_added_id, mode="replace", reservoir=patch.reservoir).save(out / "tokens.json")
    freeze = {"rule": "disable tokens with >= 1 spurious emission or >= 1 attributed broken answer (v1 stat-v2-safe), judged on the given DEV-EDIT runs", "runs": args.runs, "tokens": args.tokens, "rows": args.rows, "m0_run": args.m0_run,
              "per_token": {str(a): {**c, "text": hf.decode(patch.expand([a]), skip_special_tokens=False)} for a, c in per.items()}, "kept": keep, "disabled": disabled,
              "tokens_sha256": hashlib.sha256((out / "tokens.json").read_bytes()).hexdigest(), "rows_sha256": hashlib.sha256((out / "rows.npz").read_bytes()).hexdigest()}
    (out / "safe_freeze.json").write_text(json.dumps(freeze, indent=1, ensure_ascii=False))
    print(json.dumps({"kept": len(keep), "disabled": len(disabled), "emitted_total": sum(c["emitted"] for c in per.values()), "spurious_total": sum(c["spurious"] for c in per.values()), "attributed_broken_total": sum(c["attributed_broken"] for c in per.values())}))


if __name__ == "__main__":
    main()
