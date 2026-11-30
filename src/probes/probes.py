"""Teacher-forced diagnostics (SPEC §7.2), cheap, no generation.

  python src/probes/probes.py --engine patch:patches/<arm> --part dev_val --out runs/<run_id>
  (also: --engine base for M0 reference numbers; --limit-docs N for debugging)

Probe set: every position c in the part's texts where a new token's old sequence s=(t1..tk) occurs in
the OLD tokenisation. Texts = chat-templated prompt (input side) and prompt+M0 answer (output side).
Per probe, from one teacher-forced pass of the original model (old IDs) and one of the patched model
(sequence replaced by the new ID):
  P_0(s|c) = prod_i P_0(t_i | c, t_<i)                         (exact, teacher forced)
  greedy0(c) = [argmax P_0(.|c, t_<i) == t_i for all i]         (M0 greedily continues with the whole sequence)
  calib_out = |log P_new(a|c) - log P_0(s|c)|
  emit_recall = share of probes with greedy0(c) where argmax_new(c) == a
  emit_fp = (#positions where argmax_new == some new id and NOT greedy0) / (#code positions)
  KL_in / top1_in = KL(P_0(.|c,s) || P_new(.|c,a)) and argmax agreement at the first position after
                    the sequence and the mean over the next 8 positions (texts aligned, contexts truncated
                    to the same window before c)
  drift_old = KL(P_0 || P_new) at positions of docs without any new-token sequence (S0/S1: same h, only
               the softmax normalisation changes) -- reported, should be ~0.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np

from src.backend.ops import current_ops  # noqa: E402  (v2 P1': probes run on mlx or torch through the ops shim)

mx = None  # set in run_probes() for the active backend; module-level helpers use _ops()


def _ops():
    return current_ops()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems, make_engine  # noqa: E402
from src.model.base import STOP_IDS, V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402

CTX = 512       # D23: context tokens kept before a probe for BOTH models (equal context)
AFTER = 12      # positions compared after the sequence (first + next 8 needed; margin)


def log_softmax(x) -> object:
    mx = _ops()
    x = mx.f32(x)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def kl(p_log, q_log) -> float:
    mx = _ops()
    """KL(P || Q) over the support of P (P_0 has zero mass on new tokens; Q may have V+m columns -> truncated, not renormalised)."""
    p = mx.exp(p_log)
    q_log = q_log[: p_log.shape[0]]
    mask = p > 1e-9
    return float(mx.sum(mx.where(mask, p * (p_log - q_log), mx.zeros_like(p))).item())


def docs_for(part: str, engine) -> list[dict]:
    """Prompt ids and answers of a part through the ORIGINAL engine (unpatched prompt_ids / old_encode; both backends — v1 used the mlx-lm tokenizer wrapper)."""
    probs = load_problems(part)
    ans_path = Path(os.environ[f"WSP_{part.upper()}_ANSWERS"]) if os.environ.get(f"WSP_{part.upper()}_ANSWERS") else ROOT / "runs" / f"m0_{part}" / "outputs.jsonl"  # v2: T3 answers may live elsewhere
    answers = {}
    if ans_path.exists():
        for l in ans_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                answers[r["question_id"]] = r["text"]
    docs = []
    for q in probs:
        prompt = list(engine.prompt_ids(lcb_messages(q)))
        docs.append({"qid": q["question_id"], "side": "input", "ids": prompt})
        if q["question_id"] in answers:
            a = engine.old_encode(answers[q["question_id"]])
            docs.append({"qid": q["question_id"], "side": "output", "ids": prompt + list(a), "prompt_len": len(prompt)})
    return docs


def find_probes(doc_ids: list[int], patch: TokenPatch) -> list[dict]:
    """positions where a new token's sequence occurs (non-overlapping, left-to-right) in the old IDs"""
    out = []
    i = 0
    seqs = patch.id_of
    L = patch._maxlen
    while i < len(doc_ids):
        hit = None
        for k in range(min(L, len(doc_ids) - i), 1, -1):
            nid = seqs.get(tuple(doc_ids[i : i + k]))
            if nid is not None:
                hit = (nid, k)
                break
        if hit:
            out.append({"pos": i, "new_id": hit[0], "k": hit[1]})
            i += hit[1]
        else:
            i += 1
    return out


def _say(msg: str) -> None:
    """Progress print that can never kill a check (stderr may be a broken pipe after an abort, P25)."""
    try:
        print(msg, flush=True)
    except Exception:
        pass


def run_probes(eng, base, part: str, out: Path, limit_docs: int = 0, max_probes: int = 2000, fp_docs: int = 60, engine_name: str | None = None, progress_cb=None, probe_offset: int = 0, per_token_cap: int | None = None) -> dict:
    """Teacher-forced diagnostics (SPEC 7.2), efficient version (D23):
    * probes = all occurrences of new-token sequences in the part's texts (prompts + M0 answers); if more than
      max_probes, an even stride sample (deterministic) of max_probes is used (GLOBAL cap, not per document);
    * both models see the same truncated context (last CTX tokens before the sequence + the sequence / the new
      token + AFTER continuation tokens); logits are computed only at the rows that are compared;
    * emit_fp over all answer positions of the first fp_docs documents: new-token logits (h @ U_new^T + b) vs the
      per-position max of the old logits (chunked), with the greedy continuation check on the original argmax."""
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    global mx
    mx = current_ops()
    patch: TokenPatch = getattr(eng, "patch", TokenPatch())
    m = patch.m
    docs = docs_for(part, base)
    if limit_docs:
        docs = limit_docs and docs[:limit_docs]
    res = {"engine": engine_name or type(eng).__name__, "part": part, "m": m, "n_docs": len(docs), "ctx": CTX, "after": AFTER, "max_probes": max_probes}
    E = eng.E  # the engine's tied embedding (mlx array / torch tensor), no fp32 copy (P17)
    V0 = E.shape[0]

    def normed_hidden(engine, ids):
        # must go through the engine's OWN forward path: PatchedEngine.hidden applies the patched embedding for ids >= V
        return engine.hidden(ids)[0]  # (T, d) after final norm, model dtype (bf16); PatchedEngine applies the patched embedding

    def logits_rows(h, rows):
        # the model's own output path is bf16 end to end (as_linear on bf16 states); keep it, cast only the small result
        return mx.f32(h[rows] @ E.T)  # (n_rows, V0) original-vocab logits for the ORIGINAL model's h

    disabled_mask = getattr(eng, "disabled", None) or getattr(patch, "disabled", set())

    def new_logits_rows(h, rows):
        if m == 0:
            return logits_rows(h, rows)
        new = mx.f32(h[rows] @ eng.U_new.T + mx.cast(eng.b_new, eng.U_new.dtype))
        if getattr(eng, "mask_output", False):
            new = mx.full(new.shape, -1e4, dtype=new.dtype)
        elif disabled_mask:
            new = new + mx.array([(-1e4 if nid in disabled_mask else 0.0) for nid in sorted(patch.seq_of)], dtype=new.dtype)
        return mx.concatenate([logits_rows(h, rows), new], axis=-1)

    def lse_rows(z):
        return mx.logsumexp(z, axis=-1)

    # ---- collect all probes
    all_probes = []
    doc_occ = []
    for di, d in enumerate(docs):
        occ = find_probes(d["ids"], patch) if m else []
        doc_occ.append(occ)
        for p in occ:
            if 1 <= p["pos"] and p["pos"] + p["k"] + AFTER < len(d["ids"]):
                all_probes.append((di, p["pos"], p["k"], p["new_id"]))
    n_total = len(all_probes)
    if per_token_cap is not None:  # A27: even stride sample per token (so every token gets up to per_token_cap probes)
        by_tok: dict[int, list] = {}
        for pr in all_probes:
            by_tok.setdefault(pr[3], []).append(pr)
        chosen = []
        for a, lst in sorted(by_tok.items()):
            if len(lst) > per_token_cap:
                stride = len(lst) / per_token_cap
                chosen.extend(lst[int(i * stride)] for i in range(per_token_cap))
            else:
                chosen.extend(lst)
        chosen.sort(key=lambda x: (x[0], x[1]))
    elif n_total > max_probes:
        stride = n_total / max_probes
        chosen = [all_probes[int(i * stride)] for i in range(max_probes)]
    else:
        chosen = all_probes
    res["n_probe_candidates"] = n_total
    res["n_probes_sampled"] = len(chosen)
    per_probe = []
    for (di, c, k, a) in chosen:
        ids = docs[di]["ids"]
        side = docs[di]["side"]
        seq = patch.seq_of[a]
        lo = max(0, c - CTX)
        cont = ids[c + k : c + k + AFTER]
        ids_old = ids[lo : c + k] + cont
        ids_new = ids[lo:c] + [a] + cont
        T_old, T_new = c + k - lo, c - lo + 1
        h_old = normed_hidden(base, ids_old)
        h_new = normed_hidden(eng, ids_new)
        mx.eval(h_old, h_new)
        # output role at position c: rows c-1 .. c+k-2 of the old stream predict t_1..t_k
        rows_old = list(range(c - 1 - lo, c - 1 - lo + k))
        z_old = logits_rows(h_old, rows_old)  # (k, V0)
        lp_old = z_old - lse_rows(z_old)[:, None]
        seq_logp = 0.0
        greedy = True
        for i in range(k):
            seq_logp += float(lp_old[i, seq[i]].item())
            if int(mx.argmax(lp_old[i]).item()) != seq[i]:
                greedy = False
        z_new = new_logits_rows(h_new, [c - 1 - lo])[0]
        lp_new = z_new - mx.logsumexp(z_new)
        logp_a = float(lp_new[a].item())
        am1 = int(mx.argmax(z_new).item())
        rec = {"qid": docs[di]["qid"], "side": side, "pos": c, "new_id": a, "k": k, "text": eng.old_decode([a]) if hasattr(eng, "old_decode") else "".join(eng.hf.decode([t], skip_special_tokens=False) for t in seq),
               "logp_0_seq": seq_logp, "greedy0": greedy, "logp_new_a": logp_a, "calib_out": abs(logp_a - seq_logp),
               "argmax_new_is_a": am1 == a, "argmax_new": am1}
        # input role: same continuation after the sequence / the token; compare next AFTER positions
        ro = list(range(T_old - 1, T_old - 1 + len(cont)))
        rn = list(range(T_new - 1, T_new - 1 + len(cont)))
        zo = logits_rows(h_old, ro)
        zn = new_logits_rows(h_new, rn)
        lpo = zo - lse_rows(zo)[:, None]
        lpn = zn - mx.logsumexp(zn, axis=-1)[:, None]
        mx.eval(lpo, lpn)
        lpo_np, lpn_np = mx.np(lpo), mx.np(lpn[:, :V0])
        kls, top1 = [], []
        for j in range(len(cont)):
            pk = lpo_np[j]
            qk = lpn_np[j]
            mask = pk > -20
            kls.append(float(np.sum(np.exp(pk[mask]) * (pk[mask] - qk[mask]))))
            top1.append(int(np.argmax(pk)) == int(np.argmax(mx.np(zn[j]))))
        rec["KL_in_first"] = kls[0] if kls else None
        rec["KL_in_next8"] = float(np.mean(kls[1:9])) if len(kls) > 1 else None
        rec["top1_in_first"] = top1[0] if top1 else None
        rec["top1_in_next8"] = float(np.mean(top1[1:9])) if len(top1) > 1 else None
        per_probe.append(rec)
        if len(per_probe) % 50 == 0:
            mx.clear_cache()  # P17: cache cleared between batches
        if progress_cb is not None:
            progress_cb("probe", probe_offset + len(per_probe))
        elif len(per_probe) % 250 == 0:
            _say(f"[{time.time()-t0:.0f}s] probes {len(per_probe)}/{len(chosen)}")

    # ---- emit_fp over all answer positions of the first fp_docs output-side docs; drift on docs without probes
    n_code_positions = n_fp = n_tp = 0
    drift = []
    new_ids_sorted = sorted(patch.new_ids)
    for di, d in enumerate(docs):
        ids = d["ids"]
        if len(ids) < 8:
            continue
        h0 = base.hidden(ids)[0]  # bf16, the ORIGINAL model's normed states
        mx.eval(h0)
        if d["side"] == "output":
            n_code_positions += max(0, len(ids) - d["prompt_len"])
        if m and d["side"] == "output" and di < fp_docs * 2:
            h1 = eng.hidden(ids)[0]  # bf16, the model's own path
            mx.eval(h1)
            new_logits = h1 @ eng.U_new.T + mx.cast(eng.b_new, eng.U_new.dtype)  # (T, m) bf16 like the model
            if getattr(eng, "disabled", None):
                new_logits = new_logits + mx.array([(-1e4 if nid in eng.disabled else 0.0) for nid in sorted(patch.seq_of)], dtype=new_logits.dtype)
            mx.eval(new_logits)
            bn, bv = mx.np(mx.argmax(new_logits, axis=-1)).astype(np.int64), mx.np(mx.f32(mx.max(new_logits, axis=-1)))
            del new_logits
            # per-position max and argmax of the old logits: vocabulary-sized chunks evaluated and dropped one by one
            # (P17: a lazily held concatenation of all chunks once peaked at +9 GB); bf16 matches the model's own output path
            E_bf, h0_bf = mx.bf16(E), mx.bf16(h0)
            CH = 256
            om = np.empty(len(ids), dtype=np.float32)
            am = np.empty(len(ids), dtype=np.int64)
            for a in range(0, len(ids), CH):
                zc = h0_bf[a : a + CH] @ E_bf.T
                cm, ca = mx.max(zc, axis=-1), mx.argmax(zc, axis=-1)
                mx.eval(cm, ca)
                om[a : a + CH] = mx.np(mx.f32(cm)); am[a : a + CH] = mx.np(ca).astype(np.int64)
                del zc, cm, ca
                if a % (CH * 8) == 0:
                    mx.clear_cache()
            del h0_bf
            mx.clear_cache()
            for t in range(d["prompt_len"], len(ids) - 1):
                if bv[t] > om[t]:
                    a = new_ids_sorted[int(bn[t])]
                    seq = patch.seq_of[a]
                    greedy = True
                    for i, tok_ in enumerate(seq):
                        if t + i >= len(am) or int(am[t + i]) != tok_:
                            greedy = False
                            break
                    if greedy:
                        n_tp += 1
                    else:
                        n_fp += 1
        if m and not doc_occ[di] and len(drift) < 200:
            L = min(len(ids), 1024)
            ts = list(range(0, L - 1, max(1, L // 5)))[:5]
            # only the sampled rows ever get vocabulary-sized logits (P17), one row at a time
            h1 = eng.hidden(ids[:L])[0]
            mx.eval(h1)
            for t in ts:
                zo = mx.f32(h0[t : t + 1] @ E.T)
                zn = mx.f32(eng.logits_from_hidden(h1[t : t + 1]))
                mx.eval(zo, zn)
                lpo = zo - mx.logsumexp(zo, axis=-1)[:, None]
                lpn = zn - mx.logsumexp(zn, axis=-1)[:, None]
                mx.eval(lpo, lpn)
                pk, qk = mx.np(lpo[0]), mx.np(lpn[0, :V0])
                del zo, zn, lpo, lpn
                mask = pk > -20
                drift.append(float(np.sum(np.exp(pk[mask]) * (pk[mask] - qk[mask]))))
        if (di + 1) % 10 == 0:
            mx.clear_cache()
        if progress_cb is not None:
            progress_cb("doc", di + 1)
        elif (di + 1) % 50 == 0:
            _say(f"[{time.time()-t0:.0f}s] docs {di+1}/{len(docs)} fp {n_fp} tp {n_tp}")

    def agg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    g0 = [r for r in per_probe if r["greedy0"]]
    res.update({
        "n_probes": len(per_probe), "n_probes_greedy0": len(g0), "n_probes_input_side": sum(r["side"] == "input" for r in per_probe), "n_probes_output_side": sum(r["side"] == "output" for r in per_probe),
        "calib_out_mean": agg(per_probe, "calib_out"), "calib_out_median": float(np.median([r["calib_out"] for r in per_probe])) if per_probe else None,
        "calib_out_mean_greedy0": agg(g0, "calib_out"),
        "emit_recall": agg(g0, "argmax_new_is_a"),
        "emit_argmax_new_is_a_all_probes": agg(per_probe, "argmax_new_is_a"),
        "KL_in_first_mean": agg(per_probe, "KL_in_first"), "KL_in_next8_mean": agg(per_probe, "KL_in_next8"),
        "top1_in_first": agg(per_probe, "top1_in_first"), "top1_in_next8": agg(per_probe, "top1_in_next8"),
        "emit_fp_positions": n_fp, "emit_tp_positions_extra": n_tp, "n_code_positions": n_code_positions,
        "emit_fp": (n_fp / n_code_positions) if n_code_positions else None,
        "drift_old_KL_mean": float(np.mean(drift)) if drift else None, "drift_old_KL_max": float(np.max(drift)) if drift else None, "n_drift": len(drift),
        "per_token": {}, "elapsed_s": round(time.time() - t0, 1),
    })
    for a in sorted(patch.new_ids):
        rows = [r for r in per_probe if r["new_id"] == a]
        g0a = [r for r in rows if r["greedy0"]]
        res["per_token"][str(a)] = {"text": rows[0]["text"] if rows else None, "n_probes": len(rows), "n_greedy0": len(g0a), "calib_out_mean": agg(rows, "calib_out"), "emit_recall": agg(g0a, "argmax_new_is_a"), "KL_in_first_mean": agg(rows, "KL_in_first"), "KL_in_next8_mean": agg(rows, "KL_in_next8"), "top1_in_first": agg(rows, "top1_in_first")}
    (out / "probes.json").write_text(json.dumps(res, indent=1))
    (out / "probes_rows.jsonl").write_text("\n".join(json.dumps(r) for r in per_probe))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--part", default="dev_val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--max-probes", type=int, default=2000)
    ap.add_argument("--fp-docs", type=int, default=60, help="docs used for emit_fp over all code positions")
    ap.add_argument("--per-token-cap", type=int, default=None, help="A27: even stride sample of at most N probes per token")
    args = ap.parse_args()
    if args.engine == "base":
        base = make_engine("base"); eng = base
    else:  # P17: one copy of the weights per process
        base = make_engine("base")
        eng = make_engine(args.engine, share=base)
    res = run_probes(eng, base, args.part, Path(args.out), args.limit_docs, args.max_probes, args.fp_docs, engine_name=args.engine, per_token_cap=args.per_token_cap)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if k != "per_token"}))


if __name__ == "__main__":
    main()
