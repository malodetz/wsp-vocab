#!/usr/bin/env python3
"""X2 on T3 (SPEC §4.2 potential, v2 P1′ item 5): how many output tokens could merged vocabulary entries save on the
P2-lite corpus (SELECT problems only; never DEV-VAL/TEST), split into think / answer / code / prose.

  .venv/bin/python tools/x2_t3.py --corpus data/corpus_v2/<name>.jsonl --out runs/p1/x2_t3.json [--ms 256 1217 2982]

Procedure = tools/saving_potential.py (candidates 2..4 old tokens, f_in/f_out with min_df, overlap-aware greedy on a
SELECT split, held-out saving by actual greedy re-tokenisation), called as a library with the three reservoir caps of D14
(1,217 = main arm, 2,982 = upper bound, 256 = small set). The corpus is split by problem (sorted question_id: first 80 %
SELECT, last 20 % held-out; the corpus has no timestamps). Streams: input = SELECT problem text; output = full output,
think part (up to and including '</think>'), answer part, fenced code inside the answer, prose of the answer.
The NFE section is [inference]: NFE = L_tok / tau with the drafter on; the merged spans are exactly the predictable spans
a drafter accepts, so the report gives both bounds: tau unchanged (NFE falls by the token saving) and drafter already
covered the merged spans (NFE unchanged).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saving_potential as SP  # noqa: E402
from src.model.base import t3_model_dir  # noqa: E402

THINK_END = "</think>"
FENCE = re.compile(r"```.*?```", re.S)


def split_sample(text: str) -> dict[str, str]:
    te = text.find(THINK_END)
    think_end = (te + len(THINK_END)) if te >= 0 else len(text)
    think, answer = text[:think_end], text[think_end:]
    code = "\n".join(m.group(0) for m in FENCE.finditer(answer))
    prose = FENCE.sub("", answer)
    return {"full": text, "think": think, "answer": answer, "code": code, "prose": prose}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="runs/p1/x2_t3.json")
    ap.add_argument("--ms", type=int, nargs="+", default=[256, 1217, 2982])
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--tau", type=float, default=4.53, help="measured tokens per target forward with DSpark on DEV-VAL (REPORT §13.6)")
    args = ap.parse_args()
    t0 = time.time()
    rows = [json.loads(l) for l in (ROOT / args.corpus).read_text().splitlines() if l.strip()]
    probs = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "data" / "select" / "problems.jsonl").read_text().splitlines() if l.strip()}
    qids = sorted({r["question_id"] for r in rows})
    n_sel = int(0.8 * len(qids))
    sel_q, held_q = set(qids[:n_sel]), set(qids[n_sel:])
    tok = SP.Tok(t3_model_dir())
    streams = {k: {"sel": [], "held": []} for k in ("full", "think", "answer", "code", "prose")}
    tok_counts = {k: 0 for k in streams}
    for r in rows:
        part = "sel" if r["question_id"] in sel_q else "held"
        sp = split_sample(r["text"])
        for k, txt in sp.items():
            ids = tok.encode(txt) if txt else []
            streams[k][part].append(ids)
            tok_counts[k] += len(ids)
    prompts = {part: [tok.encode(probs[q]["question_content"] + "\n" + (probs[q].get("starter_code") or "")) for q in sorted(sel_q if part == "sel" else held_q)] for part in ("sel", "held")}
    log = lambda m: print(m, flush=True)  # noqa: E731
    log(f"corpus {args.corpus}: {len(rows)} samples on {len(qids)} SELECT problems (select {len(sel_q)} / held-out {len(held_q)}); tokens {tok_counts}")
    res = {"corpus": args.corpus, "n_samples": len(rows), "n_problems": len(qids), "split": {"select": len(sel_q), "heldout": len(held_q), "rule": "sorted question_id, first 80% / last 20%"},
           "tokens": tok_counts, "token_shares": {k: round(v / max(tok_counts["full"], 1), 4) for k, v in tok_counts.items()}, "ms": args.ms, "min_df": args.min_df, "streams": {}}
    for k in streams:
        if not any(streams[k]["sel"]):
            continue
        picks = SP.select_tokens(prompts["sel"], streams[k]["sel"], tok, 0.25, args.min_df, max(args.ms), 50, True, lambda m: None)
        root_cache = {}
        ms = [m for m in args.ms if m <= len(picks)]
        held = {f"m={m}": {"input": SP.saving_at(prompts["held"], picks, m, tok.boundary, root_cache), "output": SP.saving_at(streams[k]["held"], picks, m, tok.boundary, root_cache)} for m in ms}
        sel = {f"m={m}": {"output": SP.saving_at(streams[k]["sel"], picks, m, tok.boundary, root_cache)} for m in ms}
        res["streams"][k] = {"n_picked": len(picks), "heldout_saving": held, "select_saving": sel, "top": picks[:15]}
        log(f"stream {k}: picked {len(picks)} | held-out output saving " + ", ".join(f"m={m}: {held[f'm={m}']['output'].get('saving', held[f'm={m}']['output'])}" for m in ms))
    # [inference] NFE bounds per stream (output side, full stream = what NFE_tgt is paid on)
    full = res["streams"].get("full", {}).get("heldout_saving", {})
    nfe = {}
    for key, v in full.items():
        s = v["output"]["saving"] if isinstance(v["output"], dict) else v["output"]
        nfe[key] = {"token_saving": s, "nfe_reduction_if_tau_unchanged": s, "nfe_reduction_if_drafter_already_covered_spans": 0.0, "note": "NFE = L_tok / tau; tau measured 4.53 (DEV-VAL, DSpark on); merged spans = predictable spans the drafter accepts -> lower bound on NFE saving is 0"}
    res["nfe_inference"] = nfe
    res["elapsed_s"] = round(time.time() - t0, 1)
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    log(f"wrote {args.out} ({res['elapsed_s']} s)")


if __name__ == "__main__":
    main()
