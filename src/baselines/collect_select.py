"""E4 — collect SELECT activations for arms stat / ridge (SPEC §6.5, §6.6). Teacher-forced, no generation.

  python src/baselines/collect_select.py --tokens <tokens.json> --out runs/e4_collect [--limit N]

Per SELECT doc = chat-templated prompt + M0 answer (runs/m0_select/outputs.jsonl):
  h_c   : final normalised hidden state (what the output matrix multiplies), fp32 (T x 2560)
  lse_c : logsumexp of the original logits at c (log normaliser), so that softmax(z) = exp(z - lse)
For every new token a = (t1..tk) and every occurrence at position c (old IDs, non-overlapping):
  logp_t1 = log P0(t1 | c), logp_seq = sum_i log P0(t_i | c, t_<i) (exact, teacher forced), greedy0 flag.
Saves runs/e4_collect/data.npz (h, lse, region flags, doc offsets) + occurrences.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems  # noqa: E402
from src.model.base import MODEL_DIR, V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def find_occurrences(ids, patch):
    out, i, L = [], 0, patch._maxlen
    while i < len(ids):
        hit = None
        for k in range(min(L, len(ids) - i), 1, -1):
            nid = patch.id_of.get(tuple(ids[i : i + k]))
            if nid is not None:
                hit = (nid, k)
                break
        if hit:
            out.append((i, hit[0], hit[1]))
            i += hit[1]
        else:
            i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", default="runs/e4_collect")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from mlx_lm import load

    model, tok = load(str(MODEL_DIR))
    hf = tok._tokenizer
    patch = TokenPatch.load(args.tokens)
    probs = load_problems("select")
    if args.limit:
        probs = probs[: args.limit]
    answers = {}
    ap_path = ROOT / "runs" / "m0_select" / "outputs.jsonl"
    if ap_path.exists():
        for l in ap_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                answers[r["question_id"]] = r["text"]
    E = model.language_model.model.embed_tokens.weight.astype(mx.float32)
    inner = model.language_model.model

    H, LSE, REGION, DOC, OFFSET, ARGMAX, LT1 = [], [], [], [], [], [], []
    t1_of = {nid: patch.seq_of[nid][0] for nid in sorted(patch.seq_of)}
    new_ids_sorted = sorted(patch.seq_of)
    occ_rows = []
    offset = 0
    for qi, q in enumerate(probs):
        prompt = list(tok.apply_chat_template(lcb_messages(q), add_generation_prompt=True, enable_thinking=False))
        ans = answers.get(q["question_id"], "")
        ans_ids = hf.encode(ans, add_special_tokens=False) if isinstance(hf.encode(ans, add_special_tokens=False), list) else hf.encode(ans, add_special_tokens=False).ids
        ids = prompt + list(ans_ids)
        if len(ids) < 8:
            continue
        h = inner(mx.array([ids]))[0].astype(mx.float32)  # (T, d) normalised
        T = len(ids)
        lse = np.zeros(T, dtype=np.float32)
        argmax = np.zeros(T, dtype=np.int64)
        lt1 = np.zeros((T, len(new_ids_sorted)), dtype=np.float32)  # logit of each token's t1 at every position
        t1_cols = mx.array([t1_of[n] for n in new_ids_sorted])
        for a in range(0, T, args.chunk):
            z = h[a : a + args.chunk] @ E.T  # (t, V)
            mx.eval(z)
            lse[a : a + args.chunk] = np.array(mx.logsumexp(z, axis=-1))
            argmax[a : a + args.chunk] = np.array(mx.argmax(z, axis=-1))
            lt1[a : a + args.chunk] = np.array(z[:, t1_cols])
        H.append(np.array(h))
        LSE.append(lse)
        ARGMAX.append(argmax)
        LT1.append(lt1)
        REGION.append(np.array([0] * len(prompt) + [1] * len(ans_ids), dtype=np.int8))
        DOC.append(np.full(T, qi, dtype=np.int32))
        OFFSET.append((offset, len(prompt), T))
        offset += T
        for c, nid, k in find_occurrences(ids, patch):
            if c < 1 or c + k >= T:
                continue
            seq = patch.seq_of[nid]
            # logits at positions c-1 .. c+k-2 from h
            zs = []
            for i in range(k):
                zz = h[c - 1 + i : c + i] @ E.T  # (1, V) row c-1+i predicts t_{i+1}
                zs.append(zz)
            z = mx.concatenate(zs, axis=0)
            lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
            mx.eval(lp)
            lp = np.array(lp)
            logp = [float(lp[i, seq[i]]) for i in range(k)]
            am = [int(np.argmax(lp[i])) for i in range(k)]
            occ_rows.append({"doc": qi, "qid": q["question_id"], "pos": c, "new_id": nid, "k": k, "region": "answer" if c >= len(prompt) else "prompt",
                             "logp_t1": logp[0], "logp_seq": float(sum(logp)), "greedy0": all(am[i] == seq[i] for i in range(k)), "argmax_first": am[0]})
        if (qi + 1) % 25 == 0:
            print(f"[{time.time()-t0:.0f}s] docs {qi+1}/{len(probs)} positions {offset} occurrences {len(occ_rows)}", flush=True)
    Hc = np.concatenate(H); LSEc = np.concatenate(LSE); REGc = np.concatenate(REGION); DOCc = np.concatenate(DOC)
    np.savez(out / "data.npz", h=Hc, lse=LSEc, region=REGc, doc=DOCc, offsets=np.array(OFFSET, dtype=np.int64), n_docs=len(probs), argmax=np.concatenate(ARGMAX), logit_t1=np.concatenate(LT1), new_ids=np.array(new_ids_sorted))
    with (out / "occurrences.jsonl").open("w") as f:
        for r in occ_rows:
            f.write(json.dumps(r) + "\n")
    meta = {"tokens_sha256": patch.sha256(), "m": patch.m, "n_docs": len(probs), "n_positions": int(offset), "n_occurrences": len(occ_rows), "n_answer_positions": int(REGc.sum()),
            "elapsed_s": round(time.time() - t0, 1), "h_dtype": "float32", "note": "h = final normalised hidden state; lse = logsumexp of original logits; region 1 = answer; argmax = greedy next token at each position; logit_t1 = (T, m) logit of each token's t1"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
