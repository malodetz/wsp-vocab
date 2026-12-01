"""P5b' step 4 — D38 plausibility output gate (SPEC §8 amendment 2026-12-01 (b)). Orchestrator-side reference arms on the existing
P5' store (runs/p5/output_gate); production temperature T = 0.2.

  .venv/bin/python src/gates/plausibility_gate.py build --store runs/p5/output_gate --out runs/p5b/plaus [--limit-docs 3]
  .venv/bin/python src/gates/output_gate.py evaluate --save-w --results-dir runs/p5b/plaus/refit          # R1ldaX directions (D30 re-fit, ~25 min)
  .venv/bin/python src/gates/plausibility_gate.py gate  --store runs/p5/output_gate --plaus runs/p5b/plaus --out runs/p5b/plaus/gate [--limit 20]

build: (a) lse_T[pos] = logsumexp(z_p / T) for every stored candidate position and the off-T1 sample (from the stored bf16 rows, the
model's own head arithmetic); (b) cont[pair] = sum_{j>=2} log P_T(t_j | h_{p+j-1}) for every (candidate, position) pair — the base
model teacher-forced on the text, hidden states at p+1.. recomputed by one forward per doc (not stored). For own-t1 negatives
(text has t1 at p) this is exact for k = 2; for k >= 3 the factors after t2 are read off a context that diverged after t1 (labelled).
gate: per token a = (t1..tk) over own-t1 positions + the D34 extended negatives (same seeded sample as D30):
  p_T(seq | h) = P_T(t1 | h_p) * P_T(t2..tk | h, t1)   [own-t1: exact (k=2) / approx (k>=3); off-t1: upper bound P_T(t1 | h_p)]
  harmful <=> p_T < 0.01. Off-t1 wins count as harmful in every rate (conservative), reported split certain / undetermined.
  Arms: R1ldaX re-thresholded (D30 ladder over the FIT false-emission count, extended; most permissive point with FIT harmful
  rate <= 0.01 and >= 20 FIT true positives) and the calibrated arm (ridge of log P_T(t2..tk | h, t1) on h, no intercept, 3-fold
  doc-blocked CV; U_kappa = E0[t1] + kappa*T*w_hat, kappa = 1/(1+delta), delta-ladder from the most permissive; first point
  passing). Keep: HOLD harmful rate <= 0.01 AND HOLD recall >= 0.30. Joint check of all kept rows on every stored position.
  Per-token results are written before the summary (P50 rule).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gates.common import engine, load_select_greedy  # noqa: E402
from src.gates.output_gate import CV_FOLDS, FIT_NEG_CAP, LDA_LAMBDA_SCALE, LOGIT_CHUNK, XS_N, Store, fp_ladder  # noqa: E402

T_PROD = 0.2
HARMFUL = math.log(0.01)
MIN_TP_FIT = 20
RECALL_MIN = 0.30
RATE_MAX = 0.01
DELTA_LADDER = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
NEED_CHUNK = 2048


# ---------------------------------------------------------------------------------------------- build
@torch.inference_mode()
def build(store_dir: Path, out: Path, limit_docs: int = 0, t_prod: float = T_PROD) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    st = Store(store_dir)
    base = engine()
    E, dev, D = base.E, base.device, st.D
    torch.backends.cuda.matmul.allow_tf32 = False  # plausibility arithmetic: the head's own bf16 GEMM, fp32 reductions, no TF32
    t0 = time.time()
    # (a) tempered log-normalisers from the stored rows — the head's own bf16 GEMM (full row), fp32 logsumexp; also the bf16 logit
    # of the position's own argmax (= t1 for every own-t1 pair), so that log P_T(t1 | h) uses the same arithmetic as the normaliser
    lse = np.empty(st.n, dtype=np.float32)
    lse_o = np.empty(st.no, dtype=np.float32)
    lam = np.empty(st.n, dtype=np.float32)
    AM_t = torch.from_numpy(st.pos["AM"].astype(np.int64)).cuda()
    for a in range(0, st.n, LOGIT_CHUNK):
        b = min(a + LOGIT_CHUNK, st.n)
        Hb = st.rows(np.arange(a, b))
        z = (Hb @ E.T).float()
        lse[a:b] = torch.logsumexp(z / t_prod, dim=-1).cpu().numpy()
        lam[a:b] = z.gather(1, AM_t[a:b, None])[:, 0].cpu().numpy()
        del z
        if (a // LOGIT_CHUNK) % 100 == 0:
            print(f"[{time.time() - t0:.0f}s] lse {b}/{st.n}", flush=True)
    for a in range(0, st.no, LOGIT_CHUNK):
        b = min(a + LOGIT_CHUNK, st.no)
        Hb = st.rows_other(np.arange(a, b))
        lse_o[a:b] = torch.logsumexp((Hb @ E.T).float() / t_prod, dim=-1).cpu().numpy()
    np.save(out / "lse_T.npy", lse)
    np.save(out / "lse_T_other.npy", lse_o)
    np.save(out / "logit_argmax.npy", lam)
    print(f"[{time.time() - t0:.0f}s] lse done (n={st.n}, other={st.no})", flush=True)
    # (b) continuation log-probs per pair: one forward per doc
    docs = load_select_greedy(ROOT / st.out_json["corpus"])
    cand, pidx, label = st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]
    DOC, POS = st.pos["DOC"], st.pos["POS"]
    seqs = [list(s) for s in st.seqs]
    order = np.argsort(DOC[pidx], kind="stable")  # pairs grouped by doc (stable: original order inside a doc)
    doc_of_pair = DOC[pidx[order]]
    cont = np.full(len(pidx), np.nan, dtype=np.float32)
    n_pairs_done, n_pairs_dropped, n_docs_done = 0, 0, 0
    kmax = max(len(s) for s in seqs)
    uniq_docs = np.unique(doc_of_pair)
    if limit_docs:
        uniq_docs = uniq_docs[:limit_docs]
    for di in uniq_docs.tolist():
        d = docs[di]
        ids = d["ids"]
        T_ = len(ids)
        pl = order[doc_of_pair == di]
        p_doc = POS[pidx[pl]]                       # doc position of every pair's store position
        ci = cand[pl]
        # needed hidden positions per pair: p+1 .. p+k-1 -> rows (pair index within pl, needed position, token)
        rows_pp, rows_pos, rows_tok = [], [], []
        for j in range(1, kmax):
            ks = np.array([len(seqs[c]) for c in ci])
            m = ks > j
            if not m.any():
                break
            rows_pp.append(np.nonzero(m)[0]); rows_pos.append(p_doc[m] + j)
            rows_tok.append(np.array([seqs[c][j] for c in ci[m]], dtype=np.int64))
        rows_pp = np.concatenate(rows_pp); rows_pos = np.concatenate(rows_pos); rows_tok = np.concatenate(rows_tok)
        inside = rows_pos < T_
        n_pairs_dropped += int(len(set(rows_pp[~inside].tolist())))
        rows_pp, rows_pos, rows_tok = rows_pp[inside], rows_pos[inside], rows_tok[inside]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h = base.model.model(input_ids=x, use_cache=False).last_hidden_state[0]
        need = np.unique(rows_pos)
        npi = np.searchsorted(need, rows_pos)
        acc = np.zeros(len(pl), dtype=np.float64)
        for a in range(0, len(need), NEED_CHUNK):
            b = min(a + NEED_CHUNK, len(need))
            sel = (npi >= a) & (npi < b)
            if not sel.any():
                continue
            hn = h[torch.from_numpy(need[a:b]).to(dev)]                     # (c, D)
            z = (hn @ E.T).float() / t_prod                                 # (c, V) tempered logits (the head's bf16 GEMM)
            lse_c = torch.logsumexp(z, dim=-1)
            r = torch.from_numpy(npi[sel] - a).to(dev); tk = torch.from_numpy(rows_tok[sel]).to(dev)
            vals = (z[r, tk] - lse_c[r]).cpu().numpy()
            np.add.at(acc, rows_pp[sel], vals)
            del z, lse_c, hn
        cont[pl] = acc.astype(np.float32)
        n_pairs_done += len(pl); n_docs_done += 1
        del h
        if n_docs_done % 10 == 0 or n_docs_done == len(uniq_docs):
            print(f"[{time.time() - t0:.0f}s] {n_docs_done}/{len(uniq_docs)} docs, pairs {n_pairs_done}, dropped (beyond doc end) {n_pairs_dropped}, peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    np.save(out / "cont.npy", cont)
    info = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "store": str(store_dir), "T": t_prod, "n": st.n, "no": st.no, "pairs": int(len(pidx)), "pairs_cont_nan": int(np.isnan(cont).sum()),
            "limit_docs": limit_docs, "docs_done": n_docs_done, "pairs_dropped_beyond_doc_end": n_pairs_dropped, "elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(base.vram_peak_gb(), 3)}
    (out / "build.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return info


# ---------------------------------------------------------------------------------------------- gate pieces (device-agnostic)
def harmful_counts(wins_own, y, spl, logp_seq, wins_x, valid_x, spl_x, logp_x, wins_o, spl_o, logp_o, fit: bool):
    """emissions / harmful over the FIT or HOLD rows of the three blocks (own-t1 exact, store sample, off-T1 sample).
    Off-t1 wins are all counted harmful (conservative), split into certain (P_T(t1|h) < 0.01) and undetermined."""
    f = 0 if fit else 1
    pos = (y == 1) & (spl == f); neg = (y == 0) & (spl == f)
    tp = int((wins_own & pos).sum()); fp_own = int((wins_own & neg).sum())
    harm_own = int((wins_own & neg & (logp_seq < HARMFUL)).sum())
    vx = wins_x & valid_x & (spl_x == f); vx_o = wins_o & (spl_o == f)
    fp_ext = int(vx.sum() + vx_o.sum())
    cert = int((vx & (logp_x < HARMFUL)).sum() + (vx_o & (logp_o < HARMFUL)).sum())
    em = tp + fp_own + fp_ext
    return {"tp": tp, "fp_own": fp_own, "harmful_own": harm_own, "fp_ext": fp_ext, "harmful_ext_certain": cert, "harmful_ext_undetermined": fp_ext - cert,
            "emissions": em, "harmful": harm_own + fp_ext, "rate": ((harm_own + fp_ext) / em) if em else None, "recall": (tp / int(pos.sum())) if int(pos.sum()) else None, "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}


def wins_of(U, blocks):
    Ub = U.to(torch.bfloat16)
    return [(H.to(torch.bfloat16) @ Ub).float() > z for H, z in blocks]


def f_ladder_ext(n_neg: int, n_pos: int) -> list[int]:
    """D38: FIT false-emission ladder extended to n_pos / 2 (growth x1.2) — harmless false emissions are free."""
    f, out = 0, []
    while True:
        out.append(f)
        f = max(f + 1, int(round(f * 1.2))) if f > 0 else 1
        if f > max(1, n_pos // 2) or f > n_neg:
            break
    return out


def choose_point(points: list[dict] | None, key: str) -> dict | None:
    """the most permissive ladder point passing (f ascending = strict -> permissive; pick the LAST passing one)."""
    if not points:
        return None
    ok = [p for p in points if p[key]["rate"] is not None and p[key]["rate"] <= RATE_MAX and p[key]["tp"] >= MIN_TP_FIT]
    return ok[-1] if ok else None


def ridge_no_intercept(X: torch.Tensor, y: torch.Tensor, folds: torch.Tensor, dev) -> tuple[torch.Tensor, dict]:
    """w = (X'X + lam I)^-1 X'y, no intercept; lam in LDA_LAMBDA_SCALE x tr(X'X/n)/D by 3-fold document-blocked CV (held-out MSE)."""
    n, D = X.shape
    tf32_prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True  # P49 convention: TF32 for the covariance-type products, fp32 solve
    XtX = X.T @ X
    tr = float(torch.diagonal(XtX).sum()) / D  # tr(X'X)/D: the same scale convention as the LDA's tr(Sigma)/D
    Xty = X.T @ y
    eye = torch.eye(D, device=dev)
    best = None
    for lam_scale in LDA_LAMBDA_SCALE:
        errs = []
        for fo in range(CV_FOLDS):
            tr_m, te_m = folds != fo, folds == fo
            if int(te_m.sum()) < 2 or int(tr_m.sum()) < 10:
                continue
            Xt = X[tr_m]; yt = y[tr_m]
            w_t = torch.linalg.solve(Xt.T @ Xt + lam_scale * tr * eye, Xt.T @ yt)
            errs.append(float(((X[te_m] @ w_t - y[te_m]) ** 2).mean()))
        if errs:
            m = float(np.mean(errs))
            if best is None or m < best[0] - 1e-12 or (abs(m - best[0]) <= 1e-12 and lam_scale > best[1]):
                best = (m, lam_scale)
    if best is None:  # too few rows for every fold (rare tokens / the 3-doc smoke): the un-CV-ed middle of the grid
        best = (None, 1.0)
    lam = best[1] * tr
    w = torch.linalg.solve(XtX + lam * eye, Xty)
    torch.backends.cuda.matmul.allow_tf32 = tf32_prev
    return w, {"lambda_scale": best[1], "lambda": lam, "cv_mse": best[0], "folds": CV_FOLDS}


# ---------------------------------------------------------------------------------------------- gate
@torch.inference_mode()
def gate(store_dir: Path, plaus: Path, out: Path, t_prod: float = T_PROD, limit: int = 0, xs_n: int = XS_N, arms: tuple[str, ...] = ("R1ldaX", "cal"), refit_dir: Path | None = None, allow_partial: bool = False) -> dict:
    refit_dir = refit_dir or plaus / "refit"
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    st = Store(store_dir)
    base = engine()
    E0, D, dev = base.E, st.D, base.device
    bj = json.loads((plaus / "build.json").read_text())
    assert abs(bj["T"] - t_prod) < 1e-9 and (allow_partial or bj["docs_done"] == st.out_json["n_docs"]), f"build is partial: {bj}"
    lse = torch.from_numpy(np.load(plaus / "lse_T.npy")).cuda()
    lse_o = torch.from_numpy(np.load(plaus / "lse_T_other.npy")).cuda()
    lam = torch.from_numpy(np.load(plaus / "logit_argmax.npy")).cuda()   # bf16 logit of the position's argmax (= t1 at own-t1 positions)
    cont = np.load(plaus / "cont.npy")
    W = {}
    for arm in arms:
        if arm != "cal":
            wz = np.load(refit_dir / f"rows_w_{arm}.npz")
            assert list(wz["cands"]) == list(st.cands), "rows_w cands != store cands"
            W[arm] = wz["w"]
    cand, pidx, label = st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]
    order = np.argsort(cand, kind="stable"); cand_s, pidx_s, label_s, cont_s = cand[order], pidx[order], label[order], cont[order]
    bounds = np.searchsorted(cand_s, np.arange(len(st.cands) + 1))
    SPL = torch.from_numpy(st.pos["SPL"].astype(np.int64)).cuda(); Z = torch.from_numpy(st.pos["Z"]).cuda(); AM = st.pos["AM"]; DOC = st.pos["DOC"]
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(Path(base.model_dir) / "tokenizer.json"))
    texts = {a: hf.decode(list(seq), skip_special_tokens=False) for a, seq in zip(st.cands, st.seqs)}
    gen_hold = st.out_json["split"]["gen_tokens_HOLD"]
    # D34 extended negatives: the SAME seeded sample as D30 (rng(0)) + the off-T1 sample
    rng = np.random.default_rng(0)
    xs_idx = np.sort(rng.choice(st.n, min(xs_n, st.n), replace=False))
    HX, ZX, AX, SX, DX = st.rows(xs_idx), Z[xs_idx], AM[xs_idx], SPL[xs_idx], DOC[xs_idx]
    doc_split = np.array([0 if d["split"] == "FIT" else 1 for d in st.out_json["per_doc"]])
    HO, ZO_t, SO, DO_t = st.rows_other(np.arange(st.no)), torch.from_numpy(st.poso["Z"]).cuda(), torch.from_numpy(doc_split[st.poso["DOC"]]).cuda(), st.poso["DOC"]
    lognorm_x, lognorm_o = lse[xs_idx], lse_o
    print(json.dumps({"extended_negatives": {"store_sample": int(len(xs_idx)), "off_t1_sample": int(st.no)}}), flush=True)
    per_token, U_keep = [], {}
    t0 = time.time()
    n_tok = len(st.cands) if not limit else min(limit, len(st.cands))
    for j in range(n_tok):
        a = st.cands[j]; seq = st.seqs[j]; k = len(seq); t1 = seq[0]
        sl = slice(int(bounds[j]), int(bounds[j + 1]))
        pg, lab_g, cg = pidx_s[sl], label_s[sl], cont_s[sl]
        rec = {"new_id": a, "text": texts[a], "seq": list(seq), "k": k}
        if len(pg) == 0:
            rec["status"] = "no_occurrences"; per_token.append(rec); continue
        uniq, inv = np.unique(pg, return_inverse=True)
        rows_a = inv  # one pair per (candidate, position) -> rows_a is the position of each pair within uniq
        Hb, z, spl = st.rows(uniq[rows_a]), Z[uniq][rows_a], SPL[uniq][rows_a]
        y = torch.from_numpy(lab_g.astype(np.int64)).cuda()
        lse_own = lse[uniq][rows_a]
        logp_t1_own = (lam[uniq][rows_a] / t_prod) - lse_own            # own-t1: the head's own logit of t1 (build a), same GEMM as the normaliser
        ct = torch.from_numpy(np.nan_to_num(cg, nan=0.0)).cuda(); has_cont = torch.from_numpy(~np.isnan(cg)).cuda()
        logp_seq = logp_t1_own + ct
        n_pf, n_nf, n_ph, n_nh = int(((y == 1) & (spl == 0)).sum()), int(((y == 0) & (spl == 0)).sum()), int(((y == 1) & (spl == 1)).sum()), int(((y == 0) & (spl == 1)).sum())
        rec.update({"n_pos_fit": n_pf, "n_neg_fit": n_nf, "n_pos_hold": n_ph, "n_neg_hold": n_nh, "pairs_without_cont": int((~has_cont).sum())})
        # extended blocks (own-t1 rows of the sample are invalidated exactly as in D30)
        y_x = torch.from_numpy(np.where(AX == t1, -1, 0)).long().cuda(); valid_x = y_x == 0
        logp_x = ((HX @ E0[t1]).float() / t_prod) - lognorm_x
        logp_o = ((HO @ E0[t1]).float() / t_prod) - lognorm_o
        blocks = [(Hb, z), (HX, ZX), (HO, ZO_t)]
        dc = DOC[uniq][rows_a]
        rec["constructions"] = {}
        if n_pf == 0 or n_nf == 0 or n_ph == 0:
            rec["status"] = "insufficient_fit" if (n_pf == 0 or n_nf == 0) else "no_hold_positives"; per_token.append(rec); continue
        best = None  # (arm, U fp32 numpy, fit dict, hold dict, point info)
        # FIT positives = own-t1 FIT positives only (the extended blocks are all negatives, as in D30's y = 0 / -1 rows)
        pos_fit_mask = torch.cat([((y == 1) & (spl == 0)), torch.zeros_like(valid_x), torch.zeros_like(SO, dtype=torch.bool)])
        neg_fit_mask = torch.cat([((y == 0) & (spl == 0)), (valid_x & (SX == 0)), (SO == 0)])
        counts = {"n_pos_fit": int(((y == 1) & (spl == 0)).sum()), "n_neg_fit_own": int(((y == 0) & (spl == 0)).sum()), "n_neg_fit_x": int((valid_x & (SX == 0)).sum()), "n_neg_fit_o": int((SO == 0).sum())}
        for arm in arms:
            if arm == "cal":
                # ridge of log P_T(t2..tk | h, t1) on h over the FIT own-t1 rows (positives + capped negatives), no intercept
                fi = ((y == 1) & (spl == 0) & has_cont).nonzero().flatten()
                neg_fit = ((y == 0) & (spl == 0) & has_cont).nonzero().flatten()
                if len(neg_fit) > FIT_NEG_CAP:
                    keep = torch.from_numpy(np.sort(np.random.default_rng(j + 10_000).choice(len(neg_fit), FIT_NEG_CAP, replace=False))).cuda()
                    neg_fit = neg_fit[keep]
                fi = torch.cat([fi, neg_fit])
                if len(fi) < 10 or int((y[fi] == 1).sum()) < 2:
                    rec["constructions"]["cal"] = {"points": None, "reason": f"too few FIT rows with a continuation log-prob ({int(len(fi))})"}; continue
                fold_of = {int(d_): i_ % CV_FOLDS for i_, d_ in enumerate(np.unique(dc[fi.cpu().numpy()]))}
                folds = torch.from_numpy(np.array([fold_of[int(d_)] for d_ in dc[fi.cpu().numpy()]])).cuda()
                w_hat, rinfo = ridge_no_intercept(Hb[fi].float(), ct[fi], folds, dev)
                rec["constructions"]["cal"] = {"ridge": rinfo, "n_fit_rows": int(len(fi)), "arms": {}}
                # (b1) greedy semantics: the regression direction like an LDA direction, D30 ladder + harmful-rate rule
                pts = sweep_direction(w_hat, blocks, E0, t1, pos_fit_mask, neg_fit_mask, counts, y, spl, logp_seq, y_x, valid_x, SX, logp_x, SO, logp_o)
                rec["constructions"]["cal"]["arms"]["greedy"] = {"points": pts}
                ch = choose_point(pts, "fit")
                if ch is not None:
                    U = (1.0 - ch["gamma"]) * E0[t1].float() + ch["alpha"] * w_hat
                    rec["constructions"]["cal"]["arms"]["greedy"].update({"chosen": {kk: ch[kk] for kk in ("f", "theta", "alpha", "gamma", "fit", "hold")},
                                                                          "keep": bool(ch["hold"]["rate"] is not None and ch["hold"]["rate"] <= RATE_MAX and ch["hold"]["recall"] is not None and ch["hold"]["recall"] >= RECALL_MIN)})
                    if best is None or ch["fit"]["recall"] > best[2]["recall"]:
                        best = ("cal", U.float().cpu().numpy(), ch["fit"], ch["hold"], {"semantics": "greedy", "f": ch["f"], "theta": ch["theta"], "alpha": ch["alpha"], "gamma": ch["gamma"]})
                # (b2) production-sampling semantics of the literal row U = E0[t1] + T*w_hat (no threshold): expected emissions
                rec["constructions"]["cal"]["arms"]["sampling"] = sampling_semantics(logp_t1_own, logp_seq, y, spl, has_cont, logp_x, valid_x, SX, logp_o, SO)
            else:
                w = W[arm][j]
                if np.isnan(w).any():
                    rec["constructions"][arm] = {"points": None, "reason": "no fitted direction (D30 arm did not reach a fit)"}; continue
                w = torch.from_numpy(np.asarray(w)).to(dev)
                pts = sweep_direction(w, blocks, E0, t1, pos_fit_mask, neg_fit_mask, counts, y, spl, logp_seq, y_x, valid_x, SX, logp_x, SO, logp_o)
                rec["constructions"][arm] = {"points": pts}
                ch = choose_point(pts, "fit")
                if ch is not None:
                    U = (1.0 - ch["gamma"]) * E0[t1].float() + ch["alpha"] * w
                    rec["constructions"][arm]["chosen"] = {kk: ch[kk] for kk in ("f", "theta", "alpha", "gamma", "fit", "hold")}
                    rec["constructions"][arm]["keep"] = bool(ch["hold"]["rate"] is not None and ch["hold"]["rate"] <= RATE_MAX and ch["hold"]["recall"] is not None and ch["hold"]["recall"] >= RECALL_MIN)
                    if best is None or ch["fit"]["recall"] > best[2]["recall"]:
                        best = (arm, U.float().cpu().numpy(), ch["fit"], ch["hold"], {"f": ch["f"], "theta": ch["theta"], "alpha": ch["alpha"], "gamma": ch["gamma"]})
        if best is None:
            rec["status"] = "fails_fit"; per_token.append(rec); continue
        rec.update({"status": "kept" if rec["constructions"][best[0]]["keep"] else "fails_hold", "chosen": best[0], "chosen_point": best[4], "fit": best[2], "hold": best[3]})
        if rec["constructions"][best[0]]["keep"]:
            U_keep[a] = best[1]
        per_token.append(rec)
        if (j + 1) % 100 == 0:
            print(f"[{time.time() - t0:.0f}s] {j + 1}/{n_tok} tokens, kept so far {sum(1 for r_ in per_token if r_.get('status') == 'kept')}", flush=True)
    per_token.sort(key=lambda r_: r_["new_id"])
    (out / "per_token.json").write_text(json.dumps(per_token, indent=0, ensure_ascii=False, default=float))  # raw before the summary (P50)
    kept = [r_ for r_ in per_token if r_.get("status") == "kept"]
    ids_k = np.array([r_["new_id"] for r_ in kept], dtype=np.int64)
    if kept:
        np.savez(out / "rows_U_kept.npz", ids=ids_k, U_out=np.stack([U_keep[int(a)] for a in ids_k]).astype(np.float32))
    return summarize(st, out, per_token, kept, U_keep, list(arms), gen_hold, t0, t_prod, limit)


def sweep_direction(w, blocks, E0, t1, pos_fit_mask, neg_fit_mask, counts, y, spl, logp_seq, y_x, valid_x, SX, logp_x, SO, logp_o) -> list[dict]:
    """D30 threshold family U = (1-gamma) E0[t1] + alpha w, a wins iff h.U_bf16 > z; f-ladder over the FIT false-emission count
    (own + extended), every point evaluated in bf16 over all rows, harmful-rate statistics per point (D38)."""
    r = torch.cat([(H.to(torch.bfloat16) @ w.to(torch.bfloat16)).float() / torch.clamp(zz, min=1e-3) for H, zz in blocks])
    if not pos_fit_mask.any():
        return None
    mp = float(r[pos_fit_mask].mean())
    if mp <= 0:
        return None
    alpha = 1.0 / mp
    rneg = torch.sort(r[neg_fit_mask], descending=True).values
    rpos_max = float(r[pos_fit_mask].max())
    pts = []
    for f in f_ladder_ext(int(neg_fit_mask.sum()), counts["n_pos_fit"]):
        theta = (float(rneg[0]) if len(rneg) else rpos_max) if f == 0 else 0.5 * (float(rneg[f - 1]) + float(rneg[f]))
        gamma = theta * alpha
        U = (1.0 - gamma) * E0[t1].float() + alpha * w
        pt = evaluate_point(wins_of(U, blocks), y, spl, logp_seq, y_x, valid_x, SX, logp_x, SO, logp_o, f)
        pt["f"] = f; pt["theta"] = theta; pt["alpha"] = alpha; pt["gamma"] = gamma
        pts.append(pt)
    return pts


def sampling_semantics(logp_t1_own, logp_seq, y, spl, has_cont, logp_x, valid_x, SX, logp_o, SO) -> dict:
    """(b2): expected emissions of the literal calibrated row under production sampling on the base text:
    own-t1 positions: P_T(a | h) = P_T(t1 | h) * P_T(t2..tk | h, t1) = exp(logp_seq) (true at positives, false at negatives;
    harmful = false with p_T < 0.01); off-t1 sample positions: <= P_T(t1 | h) (upper bound, counted as harmful, labelled)."""
    out = {}
    for name, f in (("fit", 0), ("hold", 1)):
        m = (spl == f) & has_cont
        p = logp_seq[m].exp(); yy = y[m]
        true_mass = float(p[yy == 1].sum()); false_mass = float(p[yy == 0].sum()); harm_mass = float(p[(yy == 0) & (logp_seq[m] < HARMFUL)].sum())
        n_pos = int((yy == 1).sum())
        ub_x = float(logp_x[(valid_x) & (SX == f)].exp().sum()) + float(logp_o[SO == f].exp().sum())
        ub_x_certain = float(logp_x[(valid_x) & (SX == f) & (logp_x < HARMFUL)].exp().sum()) + float(logp_o[(SO == f) & (logp_o < HARMFUL)].exp().sum())
        tot = true_mass + false_mass + ub_x
        out[name] = {"expected_true_emissions": true_mass, "expected_false_emissions_own": false_mass, "expected_harmful_own": harm_mass, "expected_off_t1_emissions_ub": ub_x, "expected_off_t1_certain_harmful_ub": ub_x_certain,
                     "expected_emissions_total": tot, "harmful_rate_conservative": ((harm_mass + ub_x) / tot) if tot else None, "harmful_rate_own_only": (harm_mass / (true_mass + false_mass)) if (true_mass + false_mass) else None,
                     "false_rate_own_only": (false_mass / (true_mass + false_mass)) if (true_mass + false_mass) else None, "recall": (true_mass / n_pos) if n_pos else None, "n_pos": n_pos,
                     "mean_p_T_positives": float(p[yy == 1].mean()) if n_pos else None}
    out["keep"] = bool(out["hold"]["harmful_rate_conservative"] is not None and out["hold"]["harmful_rate_conservative"] <= RATE_MAX and out["hold"]["recall"] is not None and out["hold"]["recall"] >= RECALL_MIN)
    out["pass_fit"] = bool(out["fit"]["harmful_rate_conservative"] is not None and out["fit"]["harmful_rate_conservative"] <= RATE_MAX and out["fit"]["expected_true_emissions"] >= MIN_TP_FIT)
    return out


def evaluate_point(wins, y, spl, logp_seq, y_x, valid_x, SX, logp_x, SO, logp_o, tag) -> dict:
    wo, wx, woa = wins
    return {"tag": tag, "fit": harmful_counts(wo, y, spl, logp_seq, wx, valid_x, SX, logp_x, woa, SO, logp_o, fit=True), "hold": harmful_counts(wo, y, spl, logp_seq, wx, valid_x, SX, logp_x, woa, SO, logp_o, fit=False)}


def _arm(rec, n):
    c = (rec.get("constructions") or {}).get(n)
    if n == "cal":
        return ((c or {}).get("arms") or {}).get("greedy") or {}
    return c or {}


def _cal_sampling(rec):
    return (((rec.get("constructions") or {}).get("cal") or {}).get("arms") or {}).get("sampling") or {}


def _pool_sampling(rows):
    keys = ("expected_true_emissions", "expected_false_emissions_own", "expected_harmful_own", "expected_off_t1_emissions_ub", "expected_off_t1_certain_harmful_ub", "expected_emissions_total", "n_pos")
    tot = {k: sum(r[k] for r in rows) for k in keys}
    if tot["expected_emissions_total"]:
        tot["harmful_rate_conservative"] = (tot["expected_harmful_own"] + tot["expected_off_t1_emissions_ub"]) / tot["expected_emissions_total"]
        tot["harmful_rate_own_only"] = tot["expected_harmful_own"] / max(tot["expected_true_emissions"] + tot["expected_false_emissions_own"], 1e-9)
        tot["false_rate_own_only"] = tot["expected_false_emissions_own"] / max(tot["expected_true_emissions"] + tot["expected_false_emissions_own"], 1e-9)
        tot["recall"] = tot["expected_true_emissions"] / max(tot["n_pos"], 1)
    return tot


def summarize(st, out: Path, per_token, kept, U_keep, arms, gen_hold, t0, t_prod, limit) -> dict:
    def potential(rows):
        emitted = sum((r_["hold"]["recall"] or 0) * r_["n_pos_hold"] for r_ in rows)
        saved = sum((r_["hold"]["recall"] or 0) * r_["n_pos_hold"] * (r_["k"] - 1) for r_ in rows)
        return {"saved_tokens_HOLD": saved, "gen_tokens_HOLD": gen_hold, "potential": (saved / gen_hold) if gen_hold else None, "n_tokens": len(rows), "emitted_HOLD": emitted,
                "harmful_HOLD": sum(r_["hold"]["harmful"] for r_ in rows), "harmful_own_HOLD": sum(r_["hold"]["harmful_own"] for r_ in rows), "fp_own_HOLD": sum(r_["hold"]["fp_own"] for r_ in rows), "fp_ext_HOLD": sum(r_["hold"]["fp_ext_HOLD"] if "fp_ext_HOLD" in r_["hold"] else r_["hold"]["fp_ext"] for r_ in rows)}
    cap = 125018 + 1217 - 1
    summary = {"n_candidates": len(per_token), "limited_to": limit or None, "status_counts": {s: sum(1 for r_ in per_token if r_.get("status") == s) for s in sorted({str(r_.get("status")) for r_ in per_token})},
               "kept": len(kept), "potential_all_kept": potential(kept), "potential_kept_within_cap_1217": potential([r_ for r_ in kept if r_["new_id"] <= cap]),
               "arm_chosen_counts": {n: sum(1 for r_ in kept if r_.get("chosen") == n) for n in arms},
               "per_arm_pass_counts": {n: {"pass_fit": sum(1 for r_ in per_token if _arm(r_, n).get("chosen")), "keep": sum(1 for r_ in per_token if _arm(r_, n).get("keep"))} for n in arms},
               "cal_sampling_semantics": {"pass_fit": sum(1 for r_ in per_token if _cal_sampling(r_).get("pass_fit")), "keep": sum(1 for r_ in per_token if _cal_sampling(r_).get("keep")), "kept_ids": [r_["new_id"] for r_ in per_token if _cal_sampling(r_).get("keep")],
                                          "pooled_hold": _pool_sampling([_cal_sampling(r_)["hold"] for r_ in per_token if _cal_sampling(r_).get("hold")])},
               "rules": {"T": t_prod, "harmful_p_below": 0.01, "rate_max": RATE_MAX, "recall_min": RECALL_MIN, "min_tp_fit": MIN_TP_FIT, "off_t1_wins": "counted harmful (conservative), split certain / undetermined", "chosen": "most permissive ladder point with FIT harmful rate <= 0.01 and >= 20 FIT true positives; arm with the higher FIT recall", "fit_neg_cap": FIT_NEG_CAP, "extended_negative_sample": XS_N},
               "store": {k: st.out_json[k] for k in ("corpus", "corpus_sha256", "tokens_sha256", "split", "candidate_positions", "pairs", "near_tie_positions_excluded")}, "elapsed_s": round(time.time() - t0, 1)}
    summary["joint"] = joint_check_harmful(st, kept, U_keep, out, t_prod) if kept else {"note": "no kept tokens"}
    summary["pooled_hold"] = {"emissions": sum(r_["hold"]["emissions"] for r_ in kept), "harmful": sum(r_["hold"]["harmful"] for r_ in kept), "harmful_own": sum(r_["hold"]["harmful_own"] for r_ in kept), "fp_own": sum(r_["hold"]["fp_own"] for r_ in kept), "fp_ext": sum(r_["hold"]["fp_ext"] for r_ in kept),
                              "false_emission_rate_total_incl_harmless": (sum(r_["hold"]["fp_own"] + r_["hold"]["fp_ext"] for r_ in kept) / max(sum(r_["hold"]["emissions"] for r_ in kept), 1)), "harmful_rate": (sum(r_["hold"]["harmful"] for r_ in kept) / max(sum(r_["hold"]["emissions"] for r_ in kept), 1))}
    slim = json.loads(json.dumps(per_token, default=float))  # the summary file carries the per-token records WITHOUT the ladders (per_token.json has them; 55 MB otherwise)
    for t in slim:
        for c in (t.get("constructions") or {}).values():
            if isinstance(c, dict) and isinstance(c.get("points"), list):
                c["n_points"] = len(c["points"]); c["points"] = "see per_token.json"
            if isinstance(c, dict) and isinstance(((c.get("arms") or {}).get("greedy") or {}).get("points"), list):
                c["arms"]["greedy"]["n_points"] = len(c["arms"]["greedy"]["points"]); c["arms"]["greedy"]["points"] = "see per_token.json"
    gate = {"summary": summary, "per_token": slim}
    (out / "plausibility_gate.json").write_text(json.dumps(gate, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_token",)}, default=float, ensure_ascii=False)[:4000])
    return gate


@torch.inference_mode()
def joint_check_harmful(st: Store, kept: list[dict], U_keep: dict, out: Path, t_prod: float) -> dict:
    """All kept rows active at once on every stored candidate position and the off-T1 sample. Per row: own true positives, own
    false emissions (exact p_T; harmful split), cross wins (= wins where another t1 is the argmax; p_T <= P_T(t1_row | h), split
    certain / undetermined). Needs lse_T of the plausibility build."""
    plaus = out.parent
    lse = torch.from_numpy(np.load(plaus / "lse_T.npy")).cuda(); lse_o = torch.from_numpy(np.load(plaus / "lse_T_other.npy")).cuda()
    base = engine(); E0 = base.E
    ids_k = np.array([r_["new_id"] for r_ in kept], dtype=np.int64)
    Uk = torch.from_numpy(np.stack([U_keep[int(a)] for a in ids_k])).to(torch.bfloat16).cuda()
    t1_rows = torch.stack([E0[int(r_["seq"][0])] for r_ in kept])  # (n_kept, D) bf16
    t1_k = np.array([r_["seq"][0] for r_ in kept])
    row_of = {int(a): i for i, a in enumerate(ids_k)}
    lab = {}
    for c_, p_, y_ in zip(st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]):
        a = st.cands[int(c_)]
        if a in row_of:
            lab[(int(p_), row_of[a])] = int(y_)
    cont = np.load(plaus / "cont.npy")
    cont_of_pair = {}
    # cont per (position, kept row): use the stored pairs order (cand, pidx) -> cont
    for i_, (c_, p_) in enumerate(zip(st.pairs["cand"], st.pairs["pidx"])):
        a = st.cands[int(c_)]
        if a in row_of and not np.isnan(cont[i_]):
            cont_of_pair[(int(p_), row_of[a])] = float(cont[i_])
    tp = np.zeros(len(kept), dtype=np.int64); fp = np.zeros(len(kept), dtype=np.int64); harm = np.zeros(len(kept), dtype=np.int64); cross = np.zeros(len(kept), dtype=np.int64); cross_cert = np.zeros(len(kept), dtype=np.int64); off = np.zeros(len(kept), dtype=np.int64); off_cert = np.zeros(len(kept), dtype=np.int64)
    CH = 32768
    for a0 in range(0, st.n, CH):
        b0 = min(a0 + CH, st.n)
        Hb = st.rows(np.arange(a0, b0)); z = torch.from_numpy(st.pos["Z"][a0:b0]).cuda()
        logit_t1 = (Hb @ t1_rows.T).float()                      # (c, n_kept) logit of each row's t1 at each position (bf16 GEMM; bound only off-t1)
        am_c = torch.from_numpy(st.pos["AM"][a0:b0].astype(np.int64)).cuda()
        own = am_c[:, None] == torch.from_numpy(t1_k.astype(np.int64)).cuda()[None, :]
        logit_t1 = torch.where(own, torch.from_numpy(st.pos["Z"][a0:b0]).cuda()[:, None].expand_as(logit_t1), logit_t1)  # where t1_row IS the argmax its logit is the stored max logit
        logp_t1 = logit_t1 / t_prod - lse[a0:b0][:, None]        # log P_T(t1_row | h)
        win = ((Hb @ Uk.T).float() > z[:, None]).cpu().numpy()
        am_chunk = st.pos["AM"][a0:b0]
        lp = logp_t1.cpu().numpy()
        rows_idx = np.nonzero(win.any(-1))[0]
        for r_ in rows_idx:
            for ki in np.nonzero(win[r_])[0]:
                ki = int(ki); p_ = a0 + int(r_)
                if t1_k[ki] == am_chunk[r_]:
                    y_ = lab.get((p_, ki))
                    if y_ == 1:
                        tp[ki] += 1
                    elif y_ == 0:
                        fp[ki] += 1
                        c_ = cont_of_pair.get((p_, ki))
                        if c_ is None or (lp[r_, ki] + c_) < HARMFUL:
                            harm[ki] += 1
                    else:
                        cross[ki] += 1; cross_cert[ki] += int(lp[r_, ki] < HARMFUL)
                else:
                    cross[ki] += 1; cross_cert[ki] += int(lp[r_, ki] < HARMFUL)
        del Hb, win, logit_t1, logp_t1
    for a0 in range(0, st.no, CH):
        b0 = min(a0 + CH, st.no)
        Hb = st.rows_other(np.arange(a0, b0)); z = torch.from_numpy(st.poso["Z"][a0:b0]).cuda()
        lp = ((Hb @ t1_rows.T).float() / t_prod - lse_o[a0:b0][:, None]).cpu().numpy()
        win = ((Hb @ Uk.T).float() > z[:, None]).cpu().numpy()
        off += win.sum(0); off_cert += (win & (lp < HARMFUL)).sum(0)
        del Hb, win
    return {"n_positions": int(st.n), "n_other_positions": int(st.no), "per_token": {int(a): {"tp": int(tp[i]), "fp_own": int(fp[i]), "harmful_own": int(harm[i]), "cross_wins": int(cross[i]), "cross_wins_certain_harmful": int(cross_cert[i]), "off_t1_sample_wins": int(off[i]), "off_t1_sample_certain_harmful": int(off_cert[i])} for i, a in enumerate(ids_k)},
            "pooled": {"tp": int(tp.sum()), "fp_own": int(fp.sum()), "harmful_own": int(harm.sum()), "cross_wins": int(cross.sum()), "cross_wins_certain_harmful": int(cross_cert.sum()), "off_t1_sample_wins": int(off.sum()), "off_t1_sample_certain_harmful": int(off_cert.sum()),
                       "false_emission_rate_total_incl_harmless": float((fp.sum() + cross.sum()) / max(tp.sum() + fp.sum() + cross.sum(), 1)), "harmful_rate_conservative": float((harm.sum() + cross.sum()) / max(tp.sum() + fp.sum() + cross.sum(), 1)), "harmful_rate_certain": float((harm.sum() + cross_cert.sum()) / max(tp.sum() + fp.sum() + cross.sum(), 1))},
            "note": "positions of both splits pooled (as in D30's joint check); cross wins = a kept row beating the base max where another t1 is the argmax: p_T <= P_T(t1_row | h) (upper bound), 'certain' when that bound is < 0.01"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "gate"])
    ap.add_argument("--store", default="runs/p5/output_gate")
    ap.add_argument("--plaus", default="runs/p5b/plaus")
    ap.add_argument("--out", default="runs/p5b/plaus/gate")
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--T", type=float, default=T_PROD)
    ap.add_argument("--arms", default="R1ldaX,cal")
    ap.add_argument("--refit-dir", default=None)
    ap.add_argument("--allow-partial", action="store_true", help="smoke only: run the gate on a --limit-docs build")
    args = ap.parse_args()
    if args.cmd == "build":
        build(ROOT / args.store, (ROOT / args.out) if args.out != "runs/p5b/plaus/gate" else (ROOT / args.plaus), args.limit_docs, args.T)  # --out (if given) else --plaus
    else:
        gate(ROOT / args.store, ROOT / args.plaus, ROOT / args.out, args.T, args.limit, XS_N, tuple(a for a in args.arms.split(",") if a), (ROOT / args.refit_dir) if args.refit_dir else None, args.allow_partial)


if __name__ == "__main__":
    main()
