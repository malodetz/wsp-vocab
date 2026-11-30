"""P4' item 4 — activation statistics for the no-LLM constructions on T3 (torch engine, teacher-forced on P2-lite contexts).

  bash runs/jobwrap.sh .venv/bin/python src/baselines/stat_t3.py --tokens runs/p3/TS3-64/tokens.json --out runs/p4/rows_TS3-64 [--contexts 24] [--ctx 512]

Per merged token a = (t_1..t_k), over up to --contexts occurrences of the sequence in the P2-lite corpus (SELECT only;
context capped to --ctx tokens before the occurrence; positions compared as in v1):
  output row (v1 `stat` formula, bias 0):   U_a = E0[t_1] + (mu_plus - mu_minus) / mean_pos(h . (mu_plus - mu_minus))
      mu_plus  = mean final (normed) state h at the position that predicts t_1 where the sequence follows
      mu_minus = mean h at positions of the same contexts whose greedy token is t_1 but the sequence does not follow
  input row R1 (stat-v2):                   e_a = E0[t_k]
  input rows R2 (§6.3-2, layers L = 1..4):  e_a = E0[t_k] + mean_ctx[ hs_L(ctx + t_1..t_k)[-1] - hs_L(ctx + t_k)[-1] ]
      L chosen by a pre-registered SELECT-only proxy: mean KL( p(. | ctx + seq) || p(. | ctx + e_a) ) at the next position
      (top-256 of p, renormalised); also reported for R1.
  Markov rows (S-D): markov_w1[a] := w1[t_k], markov_w2[a] := w2[t_1] (drafter @458ceda, read-only).
Writes <out>/rows_<variant>.npz (ids, E_in, U_out, markov_w1, markov_w2) for variants E0 (R1) and L1..L4, plus stats.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model.base import t3_model_dir  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default="data/corpus_v2/p2lite_select_t02_n2.jsonl")
    ap.add_argument("--contexts", type=int, default=24)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from src.guard.kernel import DrafterView  # read-only drafter view (markov_w1/w2)
    from src.model.base import BaseEngine

    patch = TokenPatch.load(args.tokens)
    base = BaseEngine(t3_model_dir())
    dev = base.device
    m = patch.m
    ids_new = sorted(patch.seq_of)
    E0 = base.E.detach()  # (V, D) bf16 on GPU
    drafter = DrafterView()
    # ---- occurrences in the corpus (original ids)
    rows = [json.loads(l) for l in (ROOT / args.corpus).read_text().splitlines() if l.strip()]
    docs = [r["token_ids"] for r in rows]
    occ = {a: [] for a in ids_new}
    id_of = patch.id_of
    L = patch._maxlen
    for di, d in enumerate(docs):
        i, n = 0, len(d)
        while i < n:
            hit = None
            for k in range(min(L, n - i), 1, -1):
                a = id_of.get(tuple(d[i : i + k]))
                if a is not None:
                    hit = (a, k)
                    break
            if hit:
                if occ[hit[0]].__len__() < args.contexts:
                    occ[hit[0]].append((di, i, hit[1]))
                i += hit[1]
            else:
                i += 1
    stats = {"tokens": args.tokens, "m": m, "contexts_per_token": args.contexts, "ctx_cap": args.ctx, "layers": args.layers, "per_token": []}
    U = torch.zeros((m, base.D), dtype=torch.float32)
    E_r1 = torch.zeros((m, base.D), dtype=torch.float32)
    E_L = {Lx: torch.zeros((m, base.D), dtype=torch.float32) for Lx in args.layers}
    proxy = {"R1": [], **{f"L{Lx}": [] for Lx in args.layers}}
    m1 = torch.zeros((m, drafter.markov_w1.shape[1]), dtype=torch.float32)
    m2 = torch.zeros((m, drafter.markov_w2.shape[1]), dtype=torch.float32)

    def states(ids_list, layers=None):
        """final normed states (B, T, D) and per-layer residual states {L: (B, T, D)} for a batch of equal-length id lists."""
        x = torch.tensor(ids_list, dtype=torch.long, device=dev)
        o = base.model.model(input_ids=x, output_hidden_states=True, use_cache=False)
        hs = {Lx: o.hidden_states[Lx].float() for Lx in (layers or [])}
        return o.last_hidden_state, hs

    def argmax_rows(h, chunk=64):
        """greedy token per position of a (B, T, D) normed-state tensor, computed in row chunks (B*T argmaxes)."""
        B, T, _ = h.shape
        flat = h.reshape(B * T, -1)
        am = torch.empty(B * T, dtype=torch.long, device=dev)
        for a in range(0, B * T, chunk):
            z = flat[a : a + chunk] @ E0.T  # (c, V) bf16
            am[a : a + chunk] = z.float().argmax(-1)
        return am.reshape(B, T)

    for j, a in enumerate(ids_new):
        seq = patch.seq_of[a]
        k = len(seq)
        t1, tk = seq[0], seq[-1]
        contexts = occ[a]
        rec = {"new_id": a, "seq": list(seq), "text": base.old_decode(list(seq)), "k": k, "n_contexts": len(contexts)}
        if not contexts:
            U[j] = E0[t1].float(); E_r1[j] = E0[tk].float()
            for Lx in args.layers:
                E_L[Lx][j] = E0[tk].float()
            rec["degenerate"] = "no occurrences"
        else:
            contexts = [(di, c, kk) for di, c, kk in contexts if c >= args.ctx]  # equal-length contexts only (batching)
            ctxs = [docs[di][c - args.ctx : c] for di, c, _ in contexts]
            full = [cx + list(seq) for cx in ctxs]
            lone = [cx + [tk] for cx in ctxs]
            h_full, hs_full = states(full, args.layers)
            h_lone, hs_lone = states(lone, args.layers)
            T = h_full.shape[1]
            c_idx = torch.tensor([len(cx) - 1 for cx in ctxs], device=dev)  # position that predicts t_1
            B = len(ctxs)
            h_pos = h_full[torch.arange(B), c_idx]  # (B, D) states predicting t_1 at the occurrence
            # negatives: positions in the same contexts whose greedy token is t_1 but the sequence does not follow
            am = argmax_rows(h_full[:, : T - k])  # greedy tokens for positions 0..T-k-1 (the first k-1 of the sequence excluded)
            neg_rows = []
            for b, cx in enumerate(ctxs):
                cand = (am[b] == t1).nonzero().flatten().tolist()
                for i in cand:
                    if i >= len(cx):
                        continue
                    nxt = full[b][i + 1 : i + 1 + k]
                    if list(nxt) != list(seq):
                        neg_rows.append(h_full[b, i])
                    if len(neg_rows) >= 4096:
                        break
            mu_plus = h_pos.float().mean(0)
            mu_minus = torch.stack(neg_rows).float().mean(0) if neg_rows else torch.zeros_like(mu_plus)
            diff = mu_plus - mu_minus
            proj = float((h_pos.float() @ diff).mean())
            alpha = 1.0 / proj if abs(proj) > 1e-6 else 0.0
            U[j] = E0[t1].float() + alpha * diff
            rec.update({"n_pos": int(B), "n_neg": len(neg_rows), "alpha": alpha, "proj_mean_pos": proj, "norm_diff": float(diff.norm()), "greedy_t1_at_pos": float((am[torch.arange(B), c_idx] == t1).float().mean())})
            # input rows
            E_r1[j] = E0[tk].float()
            for Lx in args.layers:
                d_L = (hs_full[Lx][torch.arange(B), -1] - hs_lone[Lx][torch.arange(B), -1]).float().mean(0)
                E_L[Lx][j] = E0[tk].float() + d_L
            # proxy KL at the next position: p(. | ctx+seq) vs p(. | ctx + e_a)
            def next_dist(h_last, top=256):
                z = (h_last @ E0.T).float()  # (B, V)
                v, ix = torch.topk(z, top, dim=-1)
                lp = z - torch.logsumexp(z, dim=-1, keepdim=True)  # full (B, V) log-probs; ix = top-k support of p
                return lp, ix
            lp_full, ix_full = next_dist(h_full[:, -1])
            def kl_for(e_row):
                embs = torch.stack([base.E[torch.tensor(cx, device=dev)] for cx in ctxs])  # (B, len, D) original embeddings of the context
                embs = torch.cat([embs, e_row[None, :].to(dev).to(embs.dtype).expand(B, -1, -1)], dim=1)
                o = base.model.model(inputs_embeds=embs, use_cache=False)
                lp, _ = next_dist(o.last_hidden_state[:, -1])
                lp_p = torch.gather(lp_full, 1, ix_full)
                p = lp_p.exp()
                p = p / p.sum(-1, keepdim=True)  # KL restricted to the top-k support of p, renormalised
                return float((p * (lp_p - torch.gather(lp, 1, ix_full))).sum(-1).mean())
            proxy["R1"].append(kl_for(E_r1[j]))
            for Lx in args.layers:
                proxy[f"L{Lx}"].append(kl_for(E_L[Lx][j]))
        # Markov rows (S-D): previous-token role = last sub-token, output role = first sub-token
        m1[j] = torch.from_numpy(drafter.markov_w1[tk])
        m2[j] = torch.from_numpy(drafter.markov_w2[t1])
        rec["markov"] = {"w1_from": int(tk), "w2_from": int(t1)}
        stats["per_token"].append(rec)
        if (j + 1) % 16 == 0:
            print(f"{j + 1}/{m} tokens [{time.time() - t0:.0f}s]", flush=True)
    ids_np = np.array(ids_new, dtype=np.int64)
    variants = {"E0": E_r1, **{f"L{Lx}": E_L[Lx] for Lx in args.layers}}
    for name, mat in variants.items():
        np.savez(out / f"rows_{name}.npz", ids=ids_np, E_in=mat.cpu().numpy().astype(np.float32), U_out=U.cpu().numpy().astype(np.float32), markov_w1=m1.numpy(), markov_w2=m2.numpy())
    summary = {kk: (float(np.mean(v)) if v else None) for kk, v in proxy.items()}
    best = min((kk for kk in summary if summary[kk] is not None), key=lambda kk: summary[kk]) if any(v is not None for v in summary.values()) else None
    stats.update({"proxy_KL_mean": summary, "proxy_KL_median": {kk: (float(np.median(v)) if v else None) for kk, v in proxy.items()}, "chosen_R2_variant": best, "rule": "R2 uses the layer variant with the lowest mean proxy KL on SELECT contexts (pre-registered)", "elapsed_s": round(time.time() - t0, 1),
                  "U_norm_mean": float(U.norm(dim=-1).mean()), "E0_row_norm_mean": float(E_r1.norm(dim=-1).mean()), "trained_row_norm_mean": float(E0[:124893].float().norm(dim=-1).mean())})
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps({k: stats[k] for k in ("m", "contexts_per_token", "ctx_cap", "proxy_KL_mean", "chosen_R2_variant", "elapsed_s")}))
    print("peak VRAM GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
