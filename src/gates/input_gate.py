"""P5' step 3 — offline INPUT-role gate (SPEC §8 amendment 2026-12-01, D31). Orchestrator-side, HF torch, teacher-forced.

  .venv/bin/python src/gates/input_gate.py --kept-rows runs/p5/output_gate/rows_U_kept.npz --tokens runs/p3/TS3-2982/tokens.json --out runs/p5/input_gate
                                         [--variants E0,L1,mean] [--after 16] [--occ-per-doc 400] [--l1-ctx 512 --l1-occ 64]

HOLD greedy texts (D29) are re-encoded with the merges of the kept tokens ONLY (prompts with original ids, D20; every occurrence of
a kept sequence in the generated part is merged = maximal exposure). For every merged occurrence (merged index m, original span
i..i+k-1) the original encoding and the merged encoding are teacher-forced with full context and compared at the same text
positions: j = 0 (the merged token's own position = original i+k-1, predicting the first token after the span) and j = 1..16
(the next 16 positions): argmax agreement of the next-token distribution and KL(p_orig || p_merged) over the full vocabulary
(base rows everywhere: the output rows of the kept ids are 'disabled' = original reservoir rows in the export, which win nothing).
E_in variants: E0 = E0[t_k]; L1 = E0[t_k] + mean layer-1 residual deviation (hs_1(ctx+seq)[-1] - hs_1(ctx+t_k)[-1]) over up to
--l1-occ FIT occurrences with --l1-ctx tokens of context (the stat_t3 formula, on the greedy FIT texts); mean = mean of the
constituent rows. 'last-state alignment' is not implemented (not run).
D31 tolerance per token (fixed before running): agreement(j=0) >= 0.90 AND mean agreement(j=1..16) >= 0.90 AND mean KL(j=0) <= 0.10
on its HOLD occurrences; < 3 HOLD occurrences -> kept, labelled input-untested. The variant of R1' = highest overall mean of
(agreement j=0, agreement j=1..16); ties -> lower KL.
Output: <out>/input_gate.json, tokens_kept.json (the surviving set), rows_E_in_<variant>.npz.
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
from src.gates.common import engine, load_select_greedy, load_split, sha_file  # noqa: E402
from src.model.base import T3_RESERVOIR, T3_V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402

AGREE_MIN, KL_MAX, MIN_OCC = 0.90, 0.10, 3
FIRST_ADDED_T3 = 124_893
LOGIT_ROWS = 1024


def kept_patch(kept_rows: Path, tokens: Path, out: Path) -> TokenPatch:
    ids = [int(a) for a in np.load(kept_rows)["ids"]]
    full = TokenPatch.load(tokens)
    sub = {a: list(full.seq_of[a]) for a in ids}
    p = TokenPatch(sub, vocab_size=T3_V, first_added_id=FIRST_ADDED_T3, mode="replace", reservoir=T3_RESERVOIR)
    p.save(out / "tokens_kept.json")
    return p


def occurrences(patch: TokenPatch, gen: list[int]) -> list[tuple[int, int, int]]:
    """non-overlapping left-to-right merges of the generated ids: (orig_start i, k, merged_id)."""
    out, i, n, L = [], 0, len(gen), patch._maxlen
    while i < n:
        hit = None
        for k in range(min(L, n - i), 1, -1):
            a = patch.id_of.get(tuple(gen[i:i + k]))
            if a is not None and a not in patch.disabled:
                hit = (i, k, a); break
        if hit:
            out.append(hit); i += hit[1]
        else:
            i += 1
    return out


def aligned_pairs(gen: list[int], occ: list[tuple[int, int, int]], after: int) -> tuple[list[int], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Merged re-encoding of `gen` and the aligned comparison positions (generated-id coordinates).

    occ = sorted non-overlapping (orig_start i, k, merged_id). Returns (merged ids, spans (m, k, a, i), pairs (orig_pos, merged_pos, a, j)).
    orig_pos is the ORIGINAL index of the last constituent of the merged item at merged index m + j (P54: the P5' version used
    i + k - 1 + j, which ignores later merges inside the 16-position window and compared different text positions)."""
    merged, spans, orig_end, last = [], [], [], 0
    for i, k, a in occ:
        merged += gen[last:i]; orig_end += list(range(last, i))
        spans.append((len(merged), k, a, i)); merged.append(a); orig_end.append(i + k - 1); last = i + k
    merged += gen[last:]; orig_end += list(range(last, len(gen)))
    pairs = []
    for m, k, a, i in spans:
        for j in range(after + 1):
            if m + j < len(merged):
                pairs.append((orig_end[m + j], m + j, a, j))
    return merged, spans, pairs


@torch.inference_mode()
def l1_rows(base, patch: TokenPatch, fit_docs: list[dict], ctx: int, occ_cap: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """L1 input rows: E0[t_k] + mean over FIT occurrences of (hs_1(ctx + seq)[-1] - hs_1(ctx + t_k)[-1]); contexts of equal length ctx."""
    ids_new = sorted(patch.seq_of)
    E0 = base.E
    occ = {a: [] for a in ids_new}
    for d in fit_docs:
        gen = d["ids"][d["prompt_len"]:]
        for i, k, a in occurrences(patch, gen):
            occ[a].append((d, d["prompt_len"] + i, k))
    rows = np.zeros((len(ids_new), base.D), dtype=np.float32)
    stats = {}
    for j, a in enumerate(ids_new):
        seq = patch.seq_of[a]; k, tk = len(seq), seq[-1]
        lst = occ[a]
        if len(lst) > occ_cap:
            stride = len(lst) / occ_cap
            lst = [lst[int(q * stride)] for q in range(occ_cap)]
        if not lst:
            rows[j] = E0[tk].float().cpu().numpy(); stats[str(a)] = {"n_occ": 0}; continue
        ctxs = [d["ids"][max(0, i - ctx):i] for d, i, k_ in lst]
        n_ctx = min(len(c) for c in ctxs)
        ctxs = [c[-n_ctx:] for c in ctxs]
        full = torch.tensor([c + list(seq) for c in ctxs], device=base.device)
        lone = torch.tensor([c + [tk] for c in ctxs], device=base.device)
        h_full, h_lone = layer1_last(base, full), layer1_last(base, lone)  # after the FIRST decoder layer (stat_t3's 'L1': hidden_states[1])
        dev = (h_full.float() - h_lone.float()).mean(0)
        rows[j] = (E0[tk].float() + dev).cpu().numpy()
        stats[str(a)] = {"n_occ": len(lst), "ctx": n_ctx, "dev_norm": float(dev.norm())}
    return np.array(ids_new, dtype=np.int64), rows, stats


@torch.inference_mode()
def layer1_last(base, ids_batch: "torch.Tensor", bs: int = 16):
    """Last-position output of the first decoder layer for a batch of id rows (forward hook on layers[0]; P52: output_hidden_states
    on a 64 x 516 batch pushed VRAM past 8 GB and the forward slowed 5-20x; batches of 16)."""
    store = {}
    hook = base.model.model.layers[0].register_forward_hook(lambda m, i, out: store.__setitem__("h", out[0] if isinstance(out, tuple) else out))
    try:
        outs = []
        for a in range(0, ids_batch.shape[0], bs):
            base.model.model(input_ids=ids_batch[a:a + bs], use_cache=False)
            outs.append(store["h"][:, -1])
    finally:
        hook.remove()
    return torch.cat(outs)


@torch.inference_mode()
def doc_hidden(base, ids, rows_needed: list[int]):
    """final hidden state of a doc at the requested rows (one forward, full context); log-probs are computed per chunk later (P52:
    a (rows x 128k) fp32 log-prob buffer per doc overfilled the GPU)."""
    x = torch.tensor([ids], dtype=torch.long, device=base.device)
    h = base.model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    return h[rows_needed]


def logprobs(hr, E):
    z = (hr @ E.T).float()
    return z - torch.logsumexp(z, dim=-1, keepdim=True)


@torch.inference_mode()
def run(out: Path, kept_rows: Path, tokens: Path, variants: list[str], after: int, occ_per_doc: int, l1_ctx: int, l1_occ: int, corpus: Path = Path("runs/p5_select_greedy"), split_path: Path = Path("runs/p5/split.json"), limit_docs: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    patch = kept_patch(kept_rows, tokens, out)
    docs = load_select_greedy(ROOT / corpus)
    sp = load_split(ROOT / split_path)
    hold_q = set(sp["HOLD"]); fit_q = set(sp["FIT"])
    hold_docs = [d for d in docs if d["qid"] in hold_q]; fit_docs = [d for d in docs if d["qid"] in fit_q]
    if limit_docs:
        hold_docs = hold_docs[:limit_docs]
    base = engine()
    E = base.E
    ids_new = sorted(patch.seq_of)
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(Path(base.model_dir) / "tokenizer.json"))
    texts = {a: hf.decode(list(patch.seq_of[a]), skip_special_tokens=False) for a in ids_new}
    E_in: dict[str, np.ndarray] = {}
    l1_stats = None
    if "E0" in variants:
        E_in["E0"] = np.stack([E[patch.seq_of[a][-1]].float().cpu().numpy() for a in ids_new])
    if "mean" in variants:
        E_in["mean"] = np.stack([E[list(patch.seq_of[a])].float().mean(0).cpu().numpy() for a in ids_new])
    if "L1" in variants:
        _, rows_l1, l1_stats = l1_rows(base, patch, fit_docs, l1_ctx, l1_occ)
        E_in["L1"] = rows_l1
    row_of = {a: i for i, a in enumerate(ids_new)}
    t0 = time.time()
    acc = {v: {a: {"n": 0, "cnt": [0] * (after + 1), "agree": [0] * (after + 1), "kl": [[] for _ in range(after + 1)]} for a in ids_new} for v in variants}
    n_occ_total = 0
    for di, d in enumerate(hold_docs):
        gen = d["ids"][d["prompt_len"]:]
        occ = occurrences(patch, gen)
        if not occ:
            continue
        if len(occ) > occ_per_doc:
            stride = len(occ) / occ_per_doc
            occ = [occ[int(q * stride)] for q in range(occ_per_doc)]
        plen = d["prompt_len"]
        occ = sorted(occ)  # (i, k, a) in generated-id coordinates, non-overlapping
        merged, spans, pairs = aligned_pairs(gen, occ, after)  # P54: alignment through later merges
        ids_m = d["ids"][:plen] + merged
        pos_o, pos_m, tok_list = [], [], []
        for po, pm, a, j in pairs:
            pos_o.append(plen + po); pos_m.append(plen + pm); tok_list.append((a, j))
        if not pos_o:
            continue
        h_o = doc_hidden(base, d["ids"], pos_o)
        am_o = torch.cat([logprobs(h_o[a0:a0 + LOGIT_ROWS], E).argmax(-1) for a0 in range(0, len(pos_o), LOGIT_ROWS)])
        emb = E[torch.tensor(ids_m, device=base.device)].clone()
        for v in variants:
            rows_v = torch.from_numpy(E_in[v]).to(torch.bfloat16).to(base.device)
            for m, k, a, i in spans:
                emb[plen + m] = rows_v[row_of[a]]
            h = base.model.model(inputs_embeds=emb[None], use_cache=False).last_hidden_state[0]
            hr = h[pos_m]
            am = torch.empty(len(pos_m), dtype=torch.long, device=base.device); kl = torch.empty(len(pos_m), device=base.device)
            for a0 in range(0, len(pos_m), LOGIT_ROWS):
                lpm = logprobs(hr[a0:a0 + LOGIT_ROWS], E)
                am[a0:a0 + LOGIT_ROWS] = lpm.argmax(-1)
                lpo = logprobs(h_o[a0:a0 + len(lpm)], E)  # recomputed per variant (cheap: a (1024 x 128k) matmul)
                kl[a0:a0 + len(lpm)] = (lpo.exp() * (lpo - lpm)).sum(-1)
                del lpo
            agree = (am == am_o)
            for q, (a, j) in enumerate(tok_list):
                rec = acc[v][a]; rec["n"] += 1 if j == 0 else 0; rec["cnt"][j] += 1; rec["agree"][j] += int(agree[q]); rec["kl"][j].append(float(kl[q]))
            del h, hr
        n_occ_total += len(spans)
        del h_o, am_o
        if (di + 1) % 10 == 0:
            print(f"[{time.time() - t0:.0f}s] {di + 1}/{len(hold_docs)} HOLD docs, occurrences {n_occ_total}, peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    # ---- raw accumulators on disk first (P53), then aggregate
    for v in variants:
        np.savez(out / f"rows_E_in_{v}.npz", ids=np.array(ids_new, dtype=np.int64), E_in=E_in[v].astype(np.float32))
    (out / "acc.json").write_text(json.dumps({"after": after, "occ_per_doc": occ_per_doc, "l1": l1_stats, "n_hold_docs": len(hold_docs), "acc": {v: {str(a): {"n": acc[v][a]["n"], "cnt": acc[v][a]["cnt"], "agree": acc[v][a]["agree"], "kl": acc[v][a]["kl"]} for a in ids_new} for v in variants}}, default=float))
    result, per_tok, summary_var, chosen, surviving = aggregate(acc, ids_new, texts, after, variants)
    res = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kept_rows": str(kept_rows), "tokens_kept_sha256": sha_file(out / "tokens_kept.json"), "split": {"seed": sp["seed"], "HOLD_docs": len(hold_docs), "FIT_docs": len(fit_docs)},
           "positions": {"j0": "the merged token's own position (original i+k-1): predicts the first token after the span", "j1..16": "the next 16 positions"}, "after": after, "occ_per_doc": occ_per_doc, "l1": {"ctx": l1_ctx, "occ": l1_occ, "per_token": l1_stats},
           "tolerance": {"agree0_min": AGREE_MIN, "agree_next_min": AGREE_MIN, "kl0_max": KL_MAX, "min_occ": MIN_OCC}, "variants": summary_var, "chosen_variant": chosen, "rule": "variant of R1' = highest mean of (agree j=0, agree j=1..16); ties -> lower KL(j=0)",
           "surviving_ids": sorted(surviving), "per_token": {str(a): {**per_tok[str(a)], **{v: result[v][0][str(a)] for v in variants}} for a in ids_new}, "elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(base.vram_peak_gb(), 3)}
    for v in variants:
        np.savez(out / f"rows_E_in_{v}.npz", ids=np.array(ids_new, dtype=np.int64), E_in=E_in[v].astype(np.float32))
    if chosen:
        TokenPatch({a: list(patch.seq_of[a]) for a in sorted(surviving)}, vocab_size=T3_V, first_added_id=FIRST_ADDED_T3, mode="replace", reservoir=T3_RESERVOIR).save(out / "tokens_surviving.json")
    (out / "input_gate.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summary_line(summary_var, variants, chosen, surviving, res["elapsed_s"]), default=float))
    return res


def summary_line(summary_var: dict, variants: list[str], chosen, surviving, elapsed) -> dict:
    """The one-line console summary (P55: every key read here exists in summary_var by construction; unit-tested)."""
    return {v: {k: summary_var[v][k] for k in ("agree0", "agree_next16", "kept", "fails_input", "input_untested")} for v in variants} | {"kl0": {v: summary_var[v]["overall"]["kl_mean"][0] for v in variants}, "chosen": chosen, "surviving": len(surviving), "elapsed_s": elapsed}


def aggregate(acc: dict, ids_new: list[int], texts: dict, after: int, variants: list[str]):
    """D31 aggregation of the raw accumulators (pure numpy; P55: the P5' version crashed AFTER writing input_gate.json on a
    print line that read a non-existent key — the aggregation is a function so it can be unit-tested; tests/test_input_gate_align.py)."""
    def agg(v):
        per = {}
        tot = {"n": 0, "cnt": [0] * (after + 1), "agree": [0] * (after + 1), "kl": [[] for _ in range(after + 1)]}
        for a in ids_new:
            r = acc[v][a]
            per[str(a)] = {"text": texts[a], "n_occ": r["n"], "agree": [(r["agree"][j] / r["cnt"][j]) if r["cnt"][j] else None for j in range(after + 1)],
                           "kl_mean": [float(np.mean(r["kl"][j])) if r["kl"][j] else None for j in range(after + 1)]}
            for j in range(after + 1):
                tot["cnt"][j] += r["cnt"][j]; tot["agree"][j] += r["agree"][j]; tot["kl"][j] += r["kl"][j]
            tot["n"] += r["n"]
        overall = {"n_occ": tot["n"], "agree": [(tot["agree"][j] / tot["cnt"][j]) if tot["cnt"][j] else None for j in range(after + 1)], "kl_mean": [float(np.mean(tot["kl"][j])) if tot["kl"][j] else None for j in range(after + 1)]}
        return per, overall
    result = {v: agg(v) for v in variants}
    per_tok = {}
    for a in ids_new:
        per_tok[str(a)] = {"text": texts[a], "n_occ": acc[variants[0]][a]["n"]}
    # D31 per token (per variant) and the variant choice
    summary_var = {}
    for v in variants:
        per, overall = result[v]
        kept, untested = [], []
        for a in ids_new:
            p = per[str(a)]
            if p["n_occ"] < MIN_OCC:
                untested.append(a); p["decision"] = "input-untested"
                per_tok[str(a)][v] = {"decision": "input-untested", "agree0": p["agree"][0], "agree_next": None, "kl0": p["kl_mean"][0]}
                continue
            ok = p["agree"][0] >= AGREE_MIN and (np.mean([p["agree"][j] for j in range(1, after + 1)]) >= AGREE_MIN) and (p["kl_mean"][0] is not None and p["kl_mean"][0] <= KL_MAX)
            p["decision"] = "kept" if ok else "fails_input"
            (kept if ok else []).append(a)
            per_tok[str(a)][v] = {"decision": p["decision"], "agree0": p["agree"][0], "agree_next": float(np.mean([p["agree"][j] for j in range(1, after + 1)])), "kl0": p["kl_mean"][0]}
        a_next = float(np.mean([overall["agree"][j] for j in range(1, after + 1)])) if overall["n_occ"] else None
        summary_var[v] = {"overall": overall, "agree0": overall["agree"][0], "agree_next16": a_next, "score": ((overall["agree"][0] + a_next) / 2 if (overall["n_occ"] and a_next is not None) else None),
                          "kept": len(kept), "fails_input": len(ids_new) - len(kept) - len(untested), "input_untested": len(untested), "kept_ids": kept, "fails_ids": [a for a in ids_new if a not in kept and a not in untested]}
    ranked = sorted([v for v in variants if summary_var[v]["score"] is not None], key=lambda v: (-summary_var[v]["score"], summary_var[v]["overall"]["kl_mean"][0] if summary_var[v]["overall"]["kl_mean"][0] is not None else 9))
    chosen = ranked[0] if ranked else None
    surviving = set(summary_var[chosen]["kept_ids"]) | set(a for a in ids_new if result[chosen][0][str(a)]["decision"] == "input-untested") if chosen else set()
    return result, per_tok, summary_var, chosen, surviving


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept-rows", default="runs/p5/output_gate/rows_U_kept.npz")
    ap.add_argument("--tokens", default="runs/p3/TS3-2982/tokens.json")
    ap.add_argument("--out", default="runs/p5/input_gate")
    ap.add_argument("--variants", default="E0,L1,mean")
    ap.add_argument("--after", type=int, default=16)
    ap.add_argument("--occ-per-doc", type=int, default=400)
    ap.add_argument("--l1-ctx", type=int, default=512)
    ap.add_argument("--l1-occ", type=int, default=64)
    ap.add_argument("--corpus", default="runs/p5_select_greedy")
    ap.add_argument("--split", default="runs/p5/split.json")
    ap.add_argument("--limit-docs", type=int, default=0)
    args = ap.parse_args()
    run(ROOT / args.out, ROOT / args.kept_rows, ROOT / args.tokens, [v for v in args.variants.split(",") if v], args.after, args.occ_per_doc, args.l1_ctx, args.l1_occ, Path(args.corpus), Path(args.split), args.limit_docs)


if __name__ == "__main__":
    main()
