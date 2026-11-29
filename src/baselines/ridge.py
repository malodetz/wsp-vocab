"""E4 — arm `ridge` (SPEC §6.6): closed-form fit of the OUTPUT rows only (u_a, b_a). Reference ceiling, NOT a
"no fine-tuning" method. The only place in the project where a solver is called; run by the orchestrator in a
separate process, never inside the editor kernel. All constants are fixed by the SPEC; there is no search.

  python src/baselines/ridge.py --collect runs/e4_collect --tokens <tokens.json> --input-from patches/stat_std8 --out patches/ridge_std8

Per token a = (t1..tk) on SELECT data:
  candidates : all positions c with P0(t1|c) > 0.01 ; target y_c = logsumexp(z0(c)) + max(log P0(t1..tk|c), -20)
               (sequence probability exact: forward pass with the sequence appended after the prefix c)
  random     : answer-region positions with P0(t1|c) <= 0.01, 20x the candidates but at most 50,000, fixed seed ;
               target y_c = logsumexp(z0(c)) - 20
  features   : h_c (final normalised hidden state)                                X: n x d, float64
  solution   : (u, b) = argmin sum_c (h_c.u + b - y_c)^2 + lambda ||u - u0||^2 ,  lambda = tr(Xc^T Xc)/d,
               b unpenalised (centre X and y, then b = ybar - hbar.u), u0 = output row of arm mean (mean_i E0[t_i])
Overfitting control (SELECT vs DEV-VAL) is done afterwards with src/probes/probes.py on both parts.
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

THRESH = 0.01
FLOOR = -20.0
CTX_RIDGE = 512   # D22: context window for the sequence-probability passes (last CTX_RIDGE tokens before c); constants of SPEC 6.6 untouched
RAND_MULT = 20
RAND_MAX = 50_000
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", default="runs/e4_collect")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--input-from", required=True, help="patch dir of arm stat (input rows taken unchanged)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    cdir = Path(args.collect)
    data = np.load(cdir / "data.npz")
    H, lse, region, offsets, logit_t1 = data["h"], data["lse"], data["region"], data["offsets"], data["logit_t1"]
    new_ids = list(map(int, data["new_ids"]))
    patch = TokenPatch.load(args.tokens)
    assert [int(k) for k in patch.as_dict().keys()] == new_ids
    m = patch.m
    from mlx_lm import load

    model, tok = load(str(MODEL_DIR))
    hf = tok._tokenizer
    inner = model.language_model.model
    E = inner.embed_tokens.weight.astype(mx.float32)
    E0 = np.array(E)
    probs = load_problems("select")[: int(data["n_docs"])]
    answers = {}
    for l in (ROOT / "runs" / "m0_select" / "outputs.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            answers[r["question_id"]] = r["text"]
    doc_ids = []
    for q in probs:
        prompt = list(tok.apply_chat_template(lcb_messages(q), add_generation_prompt=True, enable_thinking=False))
        enc = hf.encode(answers.get(q["question_id"], ""), add_special_tokens=False)
        doc_ids.append(prompt + (list(enc) if isinstance(enc, list) else list(enc.ids)))
    stat_man = json.loads((Path(args.input_from) / "manifest.json").read_text())
    stat_delta = mx.load(str(Path(args.input_from) / "delta.safetensors"))
    E_in = np.array(stat_delta["E_in_new"].astype(mx.float32))
    U = np.zeros((m, D), dtype=np.float32)
    bvec = np.zeros(m, dtype=np.float32)
    report = {"tokens": [], "constants": {"thresh": THRESH, "floor": FLOOR, "rand_mult": RAND_MULT, "rand_max": RAND_MAX, "seed": SEED, "lambda_rule": "tr(Xc^T Xc)/d", "batch": args.batch, "ctx_ridge": CTX_RIDGE, "note": "D22: sequence probabilities computed with the last 512 tokens of context (exact product, teacher forced)"}}
    rng = np.random.default_rng(SEED)
    last_of_doc = {int(o[0]) + int(o[2]) - 1 for o in offsets}  # global index of each doc's last position
    for j, nid in enumerate(new_ids):
        tj = time.time()
        seq = patch.seq_of[nid]
        k = len(seq)
        logp_t1 = logit_t1[:, j] - lse
        cand = np.where((logp_t1 > np.log(THRESH)) & (region == 1))[0]
        cand = np.array([c for c in cand if int(c) not in last_of_doc], dtype=np.int64)
        # exact sequence log-prob for every candidate: batched forward passes with the sequence appended
        logp_seq = np.zeros(len(cand), dtype=np.float64)
        doc_of = np.zeros(len(cand), dtype=np.int64)
        for i, c in enumerate(cand):
            doc_of[i] = np.searchsorted(offsets[:, 0], c, side="right") - 1
        order = np.argsort(doc_of, kind="stable")
        for bstart in range(0, len(cand), args.batch):
            idxs = order[bstart : bstart + args.batch]
            rows, lens = [], []
            for i in idxs:
                c = int(cand[i])
                di = int(doc_of[i])
                local_c = c - int(offsets[di][0])
                rows.append(doc_ids[di][max(0, local_c - CTX_RIDGE):local_c] + list(seq))
                lens.append(min(local_c, CTX_RIDGE) + k)
            L = max(lens)
            pad = np.full((len(rows), L), 0, dtype=np.int32)
            for r_i, r in enumerate(rows):
                pad[r_i, : len(r)] = r
            h = inner(mx.array(pad))  # (B, L, d)
            mx.eval(h)
            pos = mx.array([[l - k - 1 + i for i in range(k)] for l in lens])  # positions predicting t_1..t_k
            hg = mx.take_along_axis(h, pos[:, :, None], axis=1)  # (B, k, d)
            z = hg.astype(mx.float32) @ E.T  # (B, k, V)
            lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
            mx.eval(lp)
            lp = np.array(lp.astype(mx.float32))
            for r_i, i in enumerate(idxs):
                s_ = patch.seq_of[nid]
                logp_seq[i] = float(sum(lp[r_i, t, s_[t]] for t in range(k)))
        # random positions
        pool = np.where((logp_t1 <= np.log(THRESH)) & (region == 1))[0]
        n_rand = min(RAND_MULT * len(cand), RAND_MAX, len(pool))
        rand_idx = rng.choice(pool, size=n_rand, replace=False) if n_rand > 0 else np.array([], dtype=np.int64)
        # assemble
        X = np.concatenate([H[cand], H[rand_idx]]).astype(np.float64) if len(cand) else H[rand_idx].astype(np.float64)
        y = np.concatenate([lse[cand] + np.maximum(logp_seq, FLOOR), lse[rand_idx] + FLOOR]).astype(np.float64) if len(cand) else (lse[rand_idx] + FLOOR).astype(np.float64)
        hbar = X.mean(axis=0)
        ybar = y.mean()
        Xc = X - hbar
        yc = y - ybar
        lam = float(np.trace(Xc.T @ Xc) / D)
        u0 = E0[list(seq)].astype(np.float64).mean(axis=0)  # output row of arm mean
        A = Xc.T @ Xc + lam * np.eye(D)
        rhs = Xc.T @ yc + lam * u0
        u = np.linalg.solve(A, rhs)  # <-- the only solver call in the project (closed form, fixed constants)
        b = ybar - hbar @ u
        resid_c = (H[cand].astype(np.float64) @ u + b) - (lse[cand] + np.maximum(logp_seq, FLOOR))
        U[j] = u.astype(np.float32)
        bvec[j] = np.float32(b)
        report["tokens"].append({"new_id": nid, "text": "".join(hf.decode([t], skip_special_tokens=False) for t in seq), "k": k, "n_cand": int(len(cand)), "n_rand": int(n_rand), "lambda": lam,
                                 "cond_A": float(np.linalg.cond(A)), "b": float(b), "mean_abs_resid_cand": float(np.abs(resid_c).mean()) if len(cand) else None,
                                 "mean_abs_resid_rand": float(np.abs((H[rand_idx].astype(np.float64) @ u + b) - (lse[rand_idx] + FLOOR)).mean()) if n_rand else None,
                                 "dist_u_u0": float(np.linalg.norm(u - u0)), "norm_u0": float(np.linalg.norm(u0)), "seconds": round(time.time() - tj, 1)})
        print(json.dumps(report["tokens"][-1]), flush=True)
    out = write_patch(Path(args.out), patch, E_in, U, bvec, "S1", author="orchestrator:ridge (closed-form fit, NOT no-fine-tuning)", extra={"ridge": report})
    report.update({"patch": str(out), "m": m, "input_from": args.input_from, "stat_author": stat_man.get("author"), "elapsed_s": round(time.time() - t0, 1)})
    Path("runs/e4_ridge").mkdir(parents=True, exist_ok=True)
    (Path("runs/e4_ridge") / f"{Path(args.out).name}.json").write_text(json.dumps(report, indent=1))
    print("written", out, "in", report["elapsed_s"], "s")


if __name__ == "__main__":
    main()
