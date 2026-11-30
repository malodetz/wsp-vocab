"""P3 on T3 (SPEC §8 P3 + amendment; D14/D18/D20): token sets from the P2-lite corpus, nested by gain order.

  .venv/bin/python src/tok/select_t3.py --corpus data/corpus_v2/p2lite_select_t02_n2.jsonl --out runs/p3

Procedure = tools/saving_potential.py (candidates of 2..4 ORIGINAL token ids; f_in on SELECT problem texts, f_out on the
corpus outputs (think + answer = the full generated text); min_df 3 distinct requests per side; no added/special tokens
inside a sequence (ids >= 124,893 are hard boundaries); overlap-aware greedy on a SELECT split (first 80 % of the
problems by sorted id), held-out saving on the remaining 20 % by actual greedy re-tokenisation, drafter off = tokens).
Nested sets TS3-64 ⊂ TS3-256 ⊂ TS3-1217 ⊂ TS3-2982 are prefixes of the gain order; the id of a merged token is
125018 + its rank (reservoir rows, never the DSpark mask 125017), so the same sequence keeps the same id in every set.
Writes runs/p3/TS3-<m>/tokens.json (replace mode), selection.json, and runs/p3/manifest.json (sha256 of every file).
Gate (SPEC P3): held-out output saving of TS3-256 >= 5 % with the drafter off.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saving_potential as SP  # noqa: E402
from src.model.base import T3_RESERVOIR, T3_TOKENIZER_IDS, T3_V, t3_model_dir  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402

FIRST_ADDED_T3 = 124_893
SIZES = (64, 256, 1217, 2982)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus_v2/p2lite_select_t02_n2.jsonl")
    ap.add_argument("--out", default="runs/p3")
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--w-in", type=float, default=0.25)
    ap.add_argument("--max-m", type=int, default=T3_RESERVOIR[1] - T3_RESERVOIR[0] + 1)
    args = ap.parse_args()
    t0 = time.time()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (ROOT / args.corpus).read_text().splitlines() if l.strip()]
    probs = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "data" / "select" / "problems.jsonl").read_text().splitlines() if l.strip()}
    qids = sorted({r["question_id"] for r in rows})
    n_sel = int(0.8 * len(qids))
    sel_q, held_q = sorted(qids[:n_sel]), sorted(qids[n_sel:])
    tok = SP.Tok(t3_model_dir())
    assert min(tok.boundary) == FIRST_ADDED_T3, (min(tok.boundary), FIRST_ADDED_T3)
    sel_out = [r["token_ids"] if "token_ids" in r else tok.encode(r["text"]) for r in rows if r["question_id"] in set(sel_q)]
    held_out = [r["token_ids"] if "token_ids" in r else tok.encode(r["text"]) for r in rows if r["question_id"] in set(held_q)]
    sel_in = [tok.encode(probs[q]["question_content"] + "\n" + (probs[q].get("starter_code") or "")) for q in sel_q]
    held_in = [tok.encode(probs[q]["question_content"] + "\n" + (probs[q].get("starter_code") or "")) for q in held_q]
    log = lambda m: print(m, flush=True)  # noqa: E731
    log(f"corpus {args.corpus}: {len(rows)} samples; select {len(sel_q)} problems ({len(sel_out)} samples, {sum(map(len, sel_out))} out tokens) / held-out {len(held_q)} ({sum(map(len, held_out))} out tokens)")
    picks = SP.select_tokens(sel_in, sel_out, tok, args.w_in, args.min_df, args.max_m, args.max_m, True, lambda m: None)
    log(f"picked {len(picks)} candidates in {time.time() - t0:.0f}s")
    root_cache = {}
    manifest = {"corpus": args.corpus, "corpus_sha256": sha_file(ROOT / args.corpus), "params": {"w_in": args.w_in, "min_df": args.min_df, "ngram": "2-4", "boundary": f"ids >= {FIRST_ADDED_T3}"}, "split": {"select": len(sel_q), "heldout": len(held_q)}, "reservoir": list(T3_RESERVOIR), "mask_token_excluded": 125017, "sets": {}}
    for m in SIZES:
        sub = picks[:m]
        tokens = {T3_RESERVOIR[0] + i: list(p["seq"]) for i, p in enumerate(sub)}
        tp = TokenPatch(tokens, vocab_size=T3_V, first_added_id=FIRST_ADDED_T3, mode="replace", reservoir=T3_RESERVOIR)
        d = out / f"TS3-{m}"
        d.mkdir(exist_ok=True)
        tp.save(d / "tokens.json")
        sel = [{"new_id": T3_RESERVOIR[0] + i, "seq": list(p["seq"]), "text": p.get("text"), "score": p.get("score", p.get("G")), "f_in": p.get("f_in"), "f_out": p.get("f_out"), "k": len(p["seq"])} for i, p in enumerate(sub)]
        (d / "selection.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False))
        held = {"output": SP.saving_at(held_out, sub, m, tok.boundary, root_cache), "input": SP.saving_at(held_in, sub, m, tok.boundary, root_cache)}
        manifest["sets"][f"TS3-{m}"] = {"tokens_sha256": sha_file(d / "tokens.json"), "selection_sha256": sha_file(d / "selection.json"), "patch_sha256": tp.sha256(), "n": m, "k_hist": {str(k): sum(1 for p in sub if len(p["seq"]) == k) for k in (2, 3, 4)}, "heldout_saving": held}
        log(f"TS3-{m}: held-out output saving {held['output']['saving'] if isinstance(held['output'], dict) else held['output']} | input {held['input']['saving'] if isinstance(held['input'], dict) else held['input']}")
    gate = manifest["sets"]["TS3-256"]["heldout_saving"]["output"]
    gate_val = gate["saving"] if isinstance(gate, dict) else gate
    manifest["gate_TS3-256_ge_5pct"] = bool(gate_val >= 0.05)
    manifest["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    log(f"gate TS3-256 held-out saving {gate_val:.4f} >= 0.05: {manifest['gate_TS3-256_ge_5pct']} | wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
