"""E4 — arm `stat` (SPEC §6.5): a fixed formula on activation statistics, no LLM, written once.

  python src/baselines/stat.py --collect runs/e4_collect --tokens <tokens.json> --out patches/stat_std8 [--control rand|perm]

Output row : u_a = alpha * (mu+ - mu-) + E0[t1]
             mu+ = mean final hidden state h_c over SELECT positions where M0 greedily continues with the whole sequence
             mu- = mean h_c over positions where M0's greedy next token is t1 but the sequence is not greedily continued
             alpha = 1 / mean_pos[ h_c . (mu+ - mu-) ]   (so that the mean logit of a on positives = that of t1 + 1)
Input row  : e_a = E0[t_k] + delta, delta = mean over occurrences of [ layer1_out(t_k | prefix + t1..tk) - layer1_out(t_k | prefix alone) ]
             ("first block's output", "mapped back by plain subtraction": D19 in the report)
Bias 0, scope S1. Controls: --control rand (random direction of the same norm), --control perm (rows permuted between tokens).
The formula is frozen before any DEV-VAL measurement. No solver is used anywhere.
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
from src.model.base import D, MODEL_DIR  # noqa: E402
from src.model.build_patch import write_patch  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", default="runs/e4_collect")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", choices=["rand", "perm"], default=None)
    ap.add_argument("--no-delta", action="store_true", help="fallback e_a = E0[t_k] (recorded)")
    args = ap.parse_args()
    t0 = time.time()
    cdir = Path(args.collect)
    data = np.load(cdir / "data.npz")
    H, lse, argmax, offsets = data["h"], data["lse"], data["argmax"], data["offsets"]
    new_ids = list(map(int, data["new_ids"]))
    occ = [json.loads(l) for l in (cdir / "occurrences.jsonl").read_text().splitlines() if l.strip()]
    patch = TokenPatch.load(args.tokens)
    assert [int(k) for k in patch.as_dict().keys()] == new_ids, "collector/token set mismatch"
    m = patch.m
    from mlx_lm import load
    from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask

    model, tok = load(str(MODEL_DIR))
    hf = tok._tokenizer
    inner = model.language_model.model
    E0 = np.array(inner.embed_tokens.weight.astype(mx.float32))
    probs = load_problems("select")[: int(data["n_docs"])]
    answers = {}
    for l in (ROOT / "runs" / "m0_select" / "outputs.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            answers[r["question_id"]] = r["text"]

    # ---------------- output rows
    diffs = np.zeros((m, D), dtype=np.float64)
    stats = {"tokens": [], "control": args.control}
    for j, nid in enumerate(new_ids):
        seq = patch.seq_of[nid]
        t1 = seq[0]
        rows = [o for o in occ if o["new_id"] == nid]
        pos_idx = np.array([offsets[o["doc"]][0] + o["pos"] for o in rows if o["greedy0"]], dtype=np.int64)
        cand_neg = np.where(argmax == t1)[0]
        pos_set = set(pos_idx.tolist())
        neg_idx = np.array([c for c in cand_neg if int(c) not in pos_set], dtype=np.int64)
        mu_plus = H[pos_idx].astype(np.float64).mean(axis=0) if len(pos_idx) else np.zeros(D)
        mu_minus = H[neg_idx].astype(np.float64).mean(axis=0) if len(neg_idx) else np.zeros(D)
        diffs[j] = mu_plus - mu_minus
        stats["tokens"].append({"new_id": nid, "text": "".join(hf.decode([t], skip_special_tokens=False) for t in seq), "k": len(seq), "n_pos": int(len(pos_idx)), "n_neg": int(len(neg_idx)),
                                "mean_logp_t1_pos": float(np.mean([o["logp_t1"] for o in rows if o["greedy0"]])) if any(o["greedy0"] for o in rows) else None,
                                "mean_logp_seq_pos": float(np.mean([o["logp_seq"] for o in rows if o["greedy0"]])) if any(o["greedy0"] for o in rows) else None,
                                "n_occ_answer": int(sum(o["region"] == "answer" for o in rows)), "n_occ_prompt": int(sum(o["region"] == "prompt" for o in rows))})
    if args.control == "rand":
        rng = np.random.default_rng(0)
        for j in range(m):
            nrm = np.linalg.norm(diffs[j])
            v = rng.standard_normal(D)
            diffs[j] = v / np.linalg.norm(v) * nrm
    elif args.control == "perm":
        rng = np.random.default_rng(0)
        diffs = diffs[rng.permutation(m)]
    U = np.zeros((m, D), dtype=np.float32)
    alphas = []
    for j, nid in enumerate(new_ids):
        seq = patch.seq_of[nid]
        rows = [o for o in occ if o["new_id"] == nid and o["greedy0"]]
        pos_idx = np.array([offsets[o["doc"]][0] + o["pos"] for o in rows], dtype=np.int64)
        if len(pos_idx):
            proj = float((H[pos_idx].astype(np.float64) @ diffs[j]).mean())
        else:
            proj = 0.0
        # SPEC 6.5: alpha is set by the single formula "mean logit of a on positives = mean logit of t1 + 1", i.e.
        # alpha * proj = 1. It has a solution for any proj != 0 (a negative alpha flips the direction); only proj ~= 0 is degenerate.
        alpha = 1.0 / proj if abs(proj) > 1e-6 else 0.0
        alphas.append(alpha)
        U[j] = (alpha * diffs[j] + E0[seq[0]]).astype(np.float32)
        stats["tokens"][j].update({"alpha": alpha, "proj_mean_pos": proj, "norm_diff": float(np.linalg.norm(diffs[j])), "alpha_degenerate": alpha == 0.0})

    # ---------------- input rows: delta from the first block's output at t_k
    E_in = np.stack([E0[patch.seq_of[n][-1]] for n in new_ids]).astype(np.float32)
    deltas = np.zeros((m, D), dtype=np.float32)
    if not args.no_delta:
        layer0 = inner.pipeline_layers[0]
        cnt = np.zeros(m)
        # group occurrences by doc; one full pass per doc for layer-0 outputs, one lone pass per occurrence
        by_doc: dict[int, list] = {}
        for o in occ:
            by_doc.setdefault(o["doc"], []).append(o)
        for qi, q in enumerate(probs):
            if qi not in by_doc:
                continue
            prompt = list(tok.apply_chat_template(lcb_messages(q), add_generation_prompt=True, enable_thinking=False))
            enc = hf.encode(answers.get(q["question_id"], ""), add_special_tokens=False)
            ans_ids = list(enc) if isinstance(enc, list) else list(enc.ids)
            ids = prompt + ans_ids
            h0 = inner.embed_tokens(mx.array([ids]))
            ss = create_ssm_mask(h0, None)
            fa = create_attention_mask(h0, None)
            out0 = layer0(h0, mask=ss if layer0.is_linear else fa, cache=None)[0].astype(mx.float32)
            mx.eval(out0)
            for o in by_doc[qi]:
                c, k, nid = o["pos"], o["k"], o["new_id"]
                j = new_ids.index(nid)
                tk = patch.seq_of[nid][-1]
                lone_ids = ids[:c] + [tk]
                hl = inner.embed_tokens(mx.array([lone_ids]))
                ssl = create_ssm_mask(hl, None)
                fal = create_attention_mask(hl, None)
                outl = layer0(hl, mask=ssl if layer0.is_linear else fal, cache=None)[0][-1].astype(mx.float32)
                full_tk = out0[c + k - 1]
                deltas[j] += np.array(full_tk - outl)
                cnt[j] += 1
        for j in range(m):
            if cnt[j]:
                deltas[j] /= cnt[j]
        stats["delta_norms"] = [float(np.linalg.norm(deltas[j])) for j in range(m)]
        stats["delta_counts"] = cnt.tolist()
        stats["E_tk_norms"] = [float(np.linalg.norm(E_in[j])) for j in range(m)]
    else:
        stats["delta_note"] = "fallback e_a = E0[t_k] (--no-delta)"
    E_in = E_in + deltas
    out = write_patch(Path(args.out), patch, E_in, U, np.zeros(m, dtype=np.float32), "S1", author=f"orchestrator:stat{('-' + args.control) if args.control else ''}", extra={"stat": stats})
    stats.update({"patch": str(out), "m": m, "elapsed_s": round(time.time() - t0, 1), "n_changed": json.loads((out / "manifest.json").read_text())["n_changed"]})
    Path("runs/e4_stat").mkdir(parents=True, exist_ok=True)
    (Path("runs/e4_stat") / f"{Path(args.out).name}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "tokens"})[:600])
    for t in stats["tokens"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})


if __name__ == "__main__":
    main()
