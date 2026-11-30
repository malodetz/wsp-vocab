"""P5' step 2 — offline OUTPUT-role gate (SPEC §8 amendment 2026-12-01, D30). Orchestrator-side, HF torch, teacher-forced on
the greedy SELECT texts with base ids; no generation, no SGLang.

  .venv/bin/python src/gates/output_gate.py build     --corpus runs/p5_select_greedy --tokens runs/p3/TS3-2982/tokens.json --out runs/p5/output_gate [--split runs/p5/split.json]
  .venv/bin/python src/gates/output_gate.py evaluate --store runs/p5/output_gate [--constructions R1v1,R1lda,R1c] [--min-fit-pos 5]

build (one forward pass over the corpus): for every position p that predicts a generated token, the base argmax and max logit
over ALL vocabulary rows (bf16 matmul like the model's own head). Candidate positions = argmax in {t1 of the candidate pool};
their final hidden state (bf16 bits), max logit, argmax, doc, position and split are stored (hidden.bin, pos.npz), plus a
stride sample of NON-candidate positions (hidden_other.bin) for the off-t1 check. Labels (pairs.npz): positive = text continues
with t1..tk after the argmax-t1 position, negative = text continues with t1 but not t2..tk; argmax-t1 positions whose next
text token is not t1 (near-ties flipped by the engine) are excluded and counted.

evaluate (per candidate a = (t1..tk), FIT = fit split, HOLD = report-once split): reference constructions for U_out[a] —
  R1v1  v1-faithful `stat` mean-difference w = mu+ - mu- (greedy labels)
  R1lda shrinkage LDA w = (Sigma + lambda I)^-1 (mu+ - mu-), pooled within-class covariance on FIT, lambda by 5-fold CV on FIT
        blocked by document (closed-form solver; orchestrator reference arm, ALLOW_CLOSED_FORM_FOR_EDITOR=false)
  R1c   R1lda plus a constant score shift realised through a near-constant direction (only if CV(h.c) <= 0.2)
Threshold without a bias (the head has none): U = (1-gamma) E0[t1] + alpha w  ->  a wins iff h.w > theta * logit(t1), theta = gamma/alpha,
alpha = 1/mean+(h.w). theta chosen on FIT (exact false-positive ladder; smallest f with FIT precision >= 0.99 and >= 20 FIT true
positives, evaluated in bf16 with the quantised U). KEEP iff HOLD precision >= 0.99 AND HOLD recall >= 0.30. The construction
of a token is chosen on FIT (max FIT recall; ties -> R1v1 < R1lda < R1c); HOLD is reported for all.
Joint check: all kept rows active at once on every stored position (tokens sharing t1 compete) + off-t1 sample.
Output: <store>/output_gate.json (+ U_out rows per construction in rows_U_<c>.npz) with the filtered potential =
sum_kept recall_HOLD * n+(HOLD) * (k-1) / generated tokens on HOLD (also restricted to the D14 cap, ids <= 126234).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gates.common import engine, load_select_greedy, load_split, sha_file, write_split  # noqa: E402
from src.model.base import T3_EOS_ID, T3_RESERVOIR, T3_V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402

PRECISION_MIN, RECALL_MIN, MIN_TP_FIT, MIN_FIT_POS, MIN_FIT_NEG = 0.99, 0.30, 20, 5, 50
OTHER_STRIDE = 16                 # stride sample of non-candidate generated positions for the off-t1 check
CV_FOLDS = 5
LDA_LAMBDA_SCALE = (1e-2, 1e-1, 1.0, 10.0)   # x tr(Sigma)/D
R1C_CV_MAX, R1C_PHI = 0.2, (-0.5, -0.25, 0.0, 0.25, 0.5)  # phi in units of sd(h.w) over FIT positives
LOGIT_CHUNK = 4096


def fp_ladder(n_neg: int, n_pos: int) -> list[int]:
    """False-positive counts to try on FIT, growing x1.3, bounded by what precision >= 0.99 allows (f <= n_pos / 99) and by n_neg."""
    f, out = 0, []
    while True:
        out.append(f)
        nxt = max(f + 1, int(round(f * 1.3))) if f > 0 else 1
        f = nxt
        if f > max(1, n_pos // 99) or f > n_neg:
            break
    return out


# ---------------------------------------------------------------------------------------------- build
@torch.inference_mode()
def build(corpus: Path, tokens: Path, out: Path, split_path: Path | None) -> dict:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    docs = load_select_greedy(corpus)
    sp = load_split(split_path) if split_path and split_path.exists() else write_split(docs, Path("runs/p5/split.json"), str(corpus))
    split_of = {q: 0 for q in sp["FIT"]}; split_of.update({q: 1 for q in sp["HOLD"]})
    assert set(split_of) == {d["qid"] for d in docs}, "split does not cover the corpus"
    patch = TokenPatch.load(tokens)
    cands = sorted(patch.seq_of)
    by_t1: dict[int, list[tuple[int, tuple]]] = {}
    for ci, a in enumerate(cands):
        by_t1.setdefault(patch.seq_of[a][0], []).append((ci, patch.seq_of[a]))
    t1_mask = np.zeros(T3_V, dtype=bool); t1_mask[list(by_t1)] = True
    base = engine()
    dev = base.device
    E = base.E  # (V, D) bf16, tied head
    D = base.D
    total_gen = sum(d["n_gen"] for d in docs)
    H = np.memmap(out / "hidden.bin", dtype=np.uint16, mode="w+", shape=(total_gen, D))
    HO = np.memmap(out / "hidden_other.bin", dtype=np.uint16, mode="w+", shape=(total_gen // OTHER_STRIDE + 2, D))
    Z = np.zeros(total_gen, dtype=np.float32); AM = np.zeros(total_gen, dtype=np.int32); DOC = np.zeros(total_gen, dtype=np.int32); POS = np.zeros(total_gen, dtype=np.int32); SPL = np.zeros(total_gen, dtype=np.int8)
    ZO = np.zeros(total_gen // OTHER_STRIDE + 2, dtype=np.float32); AMO = np.zeros_like(ZO, dtype=np.int32); DOCO = np.zeros_like(ZO, dtype=np.int32); POSO = np.zeros_like(ZO, dtype=np.int32)
    pairs_c, pairs_p, pairs_y = [], [], []
    np_, no, near_ties, reservoir_argmax, n_gen_pos = 0, 0, 0, 0, 0
    t0 = time.time()
    per_doc = []
    for di, d in enumerate(docs):
        ids = d["ids"]
        T = len(ids)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h = base.model.model(input_ids=x, use_cache=False).last_hidden_state[0]  # (T, D) bf16 after the final norm
        plen = d["prompt_len"]
        first, last = plen - 1, T - 2  # positions predicting a generated token (ids[plen .. T-1])
        h_u16 = h.view(torch.uint16).cpu().numpy()
        for a in range(first, last + 1, LOGIT_CHUNK):
            b = min(a, last + 1)
            z = h[a:b] @ E.T  # (c, V) bf16 like the model's own head
            zmax = z.max(-1).values.float().cpu().numpy(); am = z.argmax(-1).cpu().numpy()
            del z
            rows = np.arange(a, b)
            cand = t1_mask[am]
            reservoir_argmax += int((am >= T3_RESERVOIR[0]).sum())
            if cand.any():
                sel = rows[cand]
                n = len(sel)
                H[np_:np_ + n] = h_u16[sel]; Z[np_:np_ + n] = zmax[cand]; AM[np_:np_ + n] = am[cand]; DOC[np_:np_ + n] = di; POS[np_:np_ + n] = sel; SPL[np_:np_ + n] = split_of[d["qid"]]
                # labels
                for r in range(n):
                    p = int(sel[r]); t1 = int(am[cand][r]); nxt = ids[p + 1] if p + 1 < T else None
                    if nxt != t1:
                        near_ties += 1
                        continue
                    for ci, seq in by_t1[t1]:
                        k = len(seq)
                        match = (p + k < T + 0) and tuple(ids[p + 1:p + 1 + k]) == seq
                        pairs_c.append(ci); pairs_p.append(np_ + r); pairs_y.append(1 if match else 0)
                np_ += n
            other = (~cand) & ((rows % OTHER_STRIDE) == 0)
            if other.any():
                sel = rows[other]; n = len(sel)
                HO[no:no + n] = h_u16[sel]; ZO[no:no + n] = zmax[other]; AMO[no:no + n] = am[other]; DOCO[no:no + n] = di; POSO[no:no + n] = sel
                no += n
        n_gen_pos += last - first + 1
        per_doc.append({"qid": d["qid"], "T": T, "n_gen": d["n_gen"], "finish": d["finish"], "split": "FIT" if split_of[d["qid"]] == 0 else "HOLD"})
        if (di + 1) % 20 == 0 or di == len(docs) - 1:
            print(f"[{time.time() - t0:.0f}s] {di + 1}/{len(docs)} docs, candidate positions {np_}, other {no}, pairs {len(pairs_c)}, near-ties {near_ties}, peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    H.flush(); HO.flush()
    np.savez(out / "pos.npz", Z=Z[:np_], AM=AM[:np_], DOC=DOC[:np_], POS=POS[:np_], SPL=SPL[:np_])
    np.savez(out / "pos_other.npz", Z=ZO[:no], AM=AMO[:no], DOC=DOCO[:no], POS=POSO[:no])
    np.savez(out / "pairs.npz", cand=np.asarray(pairs_c, dtype=np.int32), pidx=np.asarray(pairs_p, dtype=np.int32), label=np.asarray(pairs_y, dtype=np.int8))
    store = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "corpus": str(corpus.relative_to(ROOT)), "corpus_sha256": sha_file(corpus / "outputs.jsonl"), "tokens": str(tokens.relative_to(ROOT) if tokens.is_absolute() else tokens),
             "tokens_sha256": sha_file(tokens) if tokens.exists() else None, "split": {"seed": sp["seed"], "FIT": len(sp["FIT"]), "HOLD": len(sp["HOLD"]), "gen_tokens_FIT": sp["corpus"]["gen_tokens_FIT"], "gen_tokens_HOLD": sp["corpus"]["gen_tokens_HOLD"]},
             "n_docs": len(docs), "generated_positions": n_gen_pos, "candidate_positions": int(np_), "other_positions": int(no), "other_stride": OTHER_STRIDE, "pairs": len(pairs_c), "near_tie_positions_excluded": near_ties,
             "reservoir_argmax_positions": reservoir_argmax, "D": D, "V": T3_V, "cands": cands, "seqs": [list(patch.seq_of[a]) for a in cands], "peak_vram_gb": round(base.vram_peak_gb(), 3), "elapsed_s": round(time.time() - t0, 1), "per_doc": per_doc}
    (out / "store.json").write_text(json.dumps(store))
    print(json.dumps({k: store[k] for k in ("candidate_positions", "other_positions", "pairs", "near_tie_positions_excluded", "reservoir_argmax_positions", "elapsed_s", "peak_vram_gb")}))
    return store


# ---------------------------------------------------------------------------------------------- evaluate
class Store:
    def __init__(self, out: Path):
        self.dir = out
        s = self.out_json = json.loads((out / "store.json").read_text())
        self.D, self.n, self.no = s["D"], s["candidate_positions"], s["other_positions"]
        self.H = np.memmap(out / "hidden.bin", dtype=np.uint16, mode="r", shape=(s["generated_positions"], self.D))[: self.n]
        self.HO = np.memmap(out / "hidden_other.bin", dtype=np.uint16, mode="r", shape=(s["generated_positions"] // s["other_stride"] + 2, self.D))[: self.no]
        self._n_other_alloc = s["generated_positions"] // s["other_stride"] + 2
        self.pos = dict(np.load(out / "pos.npz")); self.poso = dict(np.load(out / "pos_other.npz")); self.pairs = dict(np.load(out / "pairs.npz"))
        self.cands, self.seqs = s["cands"], [tuple(x) for x in s["seqs"]]

    @staticmethod
    def _to_bf16(a: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).cuda()

    def rows(self, idx: np.ndarray):
        """bf16 hidden rows (n, D) on CUDA from the uint16 store (candidate positions)."""
        return self._to_bf16(self.H[idx]) if len(idx) else torch.zeros((0, self.D), dtype=torch.bfloat16, device="cuda")

    def rows_other(self, idx: np.ndarray):
        """bf16 hidden rows of the off-t1 stride sample."""
        return self._to_bf16(self.HO[idx]) if len(idx) else torch.zeros((0, self.D), dtype=torch.bfloat16, device="cuda")


def faithful_wins(Hb, z, E0, t1, alpha, gamma, w):
    """bf16 evaluation of U = (1-gamma) E0[t1] + alpha w: logit_a = h . U_bf16 (bf16 matmul), win iff > base max logit z."""
    import torch

    U = ((1.0 - gamma) * E0[t1].float() + alpha * w).to(torch.bfloat16)
    logit = (Hb @ U).float()
    return (logit > z), U


def sweep_fit(Hb, z, y, fit, E0, t1, w, min_tp=MIN_TP_FIT):
    """D30 threshold selection on FIT. Returns the chosen point dict and the FIT ladder."""
    r = (Hb.float() @ w) / torch.clamp(z, min=1e-3)  # score ratio h.w / logit(t1): a wins iff r > theta (z > 0 at every real argmax-t1 position)
    zf, yf, rf = z[fit], y[fit], r[fit]
    pos = yf == 1
    mp = float(rf[pos].mean()) if pos.any() else 0.0
    if not pos.any() or mp <= 0:
        return None, {"reason": "no_separation (mean+ h.w <= 0 or no FIT positives)"}
    alpha = 1.0 / mp
    rneg = torch.sort(rf[~pos], descending=True).values
    rpos_max = float(rf[pos].max())
    sd = float(rf[pos].std()) if int(pos.sum()) > 1 else 1.0
    ladder = []
    chosen = None
    for f in fp_ladder(int((~pos).sum()), int(pos.sum())):
        if f == 0:
            theta = float(rneg[0]) if len(rneg) else float(rpos_max)  # 0 FIT negatives strictly above
        else:
            theta = 0.5 * (float(rneg[f - 1]) + float(rneg[f]))
        gamma = theta * alpha
        wins, U = faithful_wins(Hb[fit], zf, E0, t1, alpha, gamma, w)
        tp = int((wins & pos).sum()); fp = int((wins & ~pos).sum())
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / int(pos.sum()) if pos.any() else None
        ladder.append({"f": f, "theta": theta, "tp": tp, "fp": fp, "precision": prec, "recall": rec})
        if chosen is None and prec is not None and prec >= PRECISION_MIN and tp >= min_tp:
            chosen = {"f": f, "theta": theta, "alpha": alpha, "gamma": gamma, "fit": {"tp": tp, "fp": fp, "precision": prec, "recall": rec, "n_pos": int(pos.sum()), "n_neg": int((~pos).sum())}}
            break
    if chosen is None:
        return None, {"reason": f"no threshold with FIT precision >= {PRECISION_MIN} and >= {min_tp} true positives", "ladder": ladder, "alpha": alpha, "sd_pos": sd}
    return chosen, {"ladder": ladder, "sd_pos": sd}


def lda_fit(Hf, pos_f, folds, D, dev):
    """R1lda (reference arm, closed-form solver): pooled within-class covariance on FIT, lambda by 5-fold CV blocked by document
    (objective: mean held-out recall at precision >= 0.99; ties -> larger lambda). Returns (w, info)."""
    Xc = Hf.float(); Xc[pos_f] -= Hf[pos_f].float().mean(0); Xc[~pos_f] -= Hf[~pos_f].float().mean(0)
    Sigma = (Xc.T @ Xc) / max(Hf.shape[0] - 2, 1)
    del Xc
    tr = float(torch.diagonal(Sigma).mean())
    eye = torch.eye(D, device=dev)
    best = None
    for lam_scale in LDA_LAMBDA_SCALE:
        recs = []
        for fo in range(CV_FOLDS):
            tr_m, te_m = folds != fo, folds == fo
            if int((tr_m & pos_f).sum()) < 2 or int((tr_m & ~pos_f).sum()) < 2 or int((te_m & pos_f).sum()) < 1:
                recs.append(0.0); continue
            Xt = Hf[tr_m].float(); pt = pos_f[tr_m]
            mp_t, mm_t = Xt[pt].mean(0), Xt[~pt].mean(0)
            Xct = Xt.clone(); Xct[pt] -= mp_t; Xct[~pt] -= mm_t
            S_t = (Xct.T @ Xct) / max(int(tr_m.sum()) - 2, 1)
            del Xt, Xct
            w_t = torch.linalg.solve(S_t + lam_scale * tr * eye, mp_t - mm_t)
            del S_t
            r_tr = Hf[tr_m].float() @ w_t; y_tr = pos_f[tr_m]
            rneg = torch.sort(r_tr[~y_tr], descending=True).values
            th = float(rneg[0]) if len(rneg) else float("inf")
            r_te = Hf[te_m].float() @ w_t; y_te = pos_f[te_m]
            wins = r_te > th
            tp, fp = int((wins & y_te).sum()), int((wins & ~y_te).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            recs.append((tp / int(y_te.sum())) if (prec >= PRECISION_MIN and int(y_te.sum())) else 0.0)
            del r_tr, r_te
        score = float(np.mean(recs))
        if best is None or score > best[0] + 1e-12 or (abs(score - best[0]) <= 1e-12 and lam_scale > best[1]):
            best = (score, lam_scale)
    w = torch.linalg.solve(Sigma + best[1] * tr * eye, Hf[pos_f].float().mean(0) - Hf[~pos_f].float().mean(0))
    return w, {"lambda_scale": best[1], "lambda": best[1] * tr, "cv_recall_at_precision": best[0], "folds": CV_FOLDS}


def hold_eval(Hb_hold, z_hold, y_hold, n_ph, n_nh, E0, t1, pt, w):
    """HOLD numbers of one construction at its FIT-chosen point (bf16, quantised U)."""
    wins, U = faithful_wins(Hb_hold, z_hold, E0, t1, pt["alpha"], pt["gamma"], w)
    tp, fp = int((wins & (y_hold == 1)).sum()), int((wins & (y_hold == 0)).sum())
    prec = (tp / (tp + fp)) if (tp + fp) else None
    rec = (tp / n_ph) if n_ph else None
    return {"tp": tp, "fp": fp, "precision": prec, "recall": rec, "n_pos": n_ph, "n_neg": n_nh, "keep": bool(prec is not None and prec >= PRECISION_MIN and rec is not None and rec >= RECALL_MIN), "U_norm_bf16": float(U.float().norm())}, U


def shift_w(w, phi, sd, c, hc_mean):
    """R1c: constant score shift phi (units of sd of h.w over FIT positives) realised through the near-constant direction c."""
    return w + (phi * sd / hc_mean) * c


@torch.inference_mode()
def evaluate(out: Path, constructions: list[str], min_fit_pos: int = MIN_FIT_POS, min_fit_neg: int = MIN_FIT_NEG, limit: int = 0) -> dict:
    st = Store(out)
    base = engine()
    E0 = base.E
    D, dev = st.D, base.device
    cand, pidx, label = st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]
    order = np.argsort(cand, kind="stable"); cand, pidx, label = cand[order], pidx[order], label[order]
    bounds = np.searchsorted(cand, np.arange(len(st.cands) + 1))
    SPL = torch.from_numpy(st.pos["SPL"].astype(np.int64)).cuda(); Z = torch.from_numpy(st.pos["Z"]).cuda()
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(Path(base.model_dir) / "tokenizer.json"))
    texts = {a: hf.decode(list(seq), skip_special_tokens=False) for a, seq in zip(st.cands, st.seqs)}
    gen_hold = st.out_json["split"]["gen_tokens_HOLD"]
    samp = np.arange(0, st.n, max(1, st.n // 200_000))
    Hs = st.rows(samp).float()
    c = Hs.mean(0); hc = Hs @ c; hc_mean = float(hc.mean()); cv_c = float(hc.std() / hc_mean) if hc_mean != 0 else float("inf")
    del Hs
    use_c = "R1c" in constructions and cv_c <= R1C_CV_MAX
    print(json.dumps({"near_constant_direction": {"CV_h_c": round(cv_c, 4), "n_sample": int(len(samp)), "used_for_R1c": use_c}}), flush=True)
    per_token, U_keep, W_keep = [], {}, {}
    t0 = time.time()
    n_tok = len(st.cands) if not limit else min(limit, len(st.cands))
    for j in range(n_tok):
        lo, hi = int(bounds[j]), int(bounds[j + 1])
        a = st.cands[j]; seq = st.seqs[j]; t1, k = seq[0], len(seq)
        rec = {"new_id": a, "text": texts[a], "seq": list(seq), "k": k}
        if hi == lo:
            rec["status"] = "no_occurrences"; per_token.append(rec); continue
        idx = pidx[lo:hi]
        y = torch.from_numpy(label[lo:hi].astype(np.int64)).cuda(); spl = SPL[idx]; fit, hold = spl == 0, spl == 1
        n_pf, n_nf, n_ph, n_nh = int((y[fit] == 1).sum()), int((y[fit] == 0).sum()), int((y[hold] == 1).sum()), int((y[hold] == 0).sum())
        rec.update({"n_pos_fit": n_pf, "n_neg_fit": n_nf, "n_pos_hold": n_ph, "n_neg_hold": n_nh,
                    "base_rate_fit": (n_pf / (n_pf + n_nf)) if (n_pf + n_nf) else None, "base_rate_hold": (n_ph / (n_ph + n_nh)) if (n_ph + n_nh) else None})
        if n_pf < min_fit_pos or n_nf < min_fit_neg:
            rec["status"] = "insufficient_fit"; per_token.append(rec); continue
        if n_ph < 1:
            rec["status"] = "no_hold_positives"; per_token.append(rec); continue
        Hb, z = st.rows(idx), Z[idx]
        Hf, yf = Hb[fit], y[fit]
        pos_f = yf == 1
        mu_p, mu_m = Hf[pos_f].float().mean(0), Hf[~pos_f].float().mean(0)
        diff = mu_p - mu_m
        info = {}
        ws = {}
        if "R1v1" in constructions:
            ws["R1v1"] = diff
        if "R1lda" in constructions or use_c:
            docs_np = st.pos["DOC"][idx][fit.cpu().numpy()]
            fold_of = {d: i % CV_FOLDS for i, d in enumerate(np.unique(docs_np))}
            folds = torch.from_numpy(np.array([fold_of[d] for d in docs_np])).cuda()
            w_lda, info["lda"] = lda_fit(Hf, pos_f, folds, D, dev)
            if "R1lda" in constructions:
                ws["R1lda"] = w_lda
        rec["constructions"] = {}
        best_name, best_point, best_w = None, None, None
        for name in list(ws) + (["R1c"] if use_c else []):
            if name == "R1c":
                base_w = w_lda; sd = float((Hf.float() @ base_w)[pos_f].std()) or 1.0
                res = {}
                for phi in R1C_PHI:
                    pt, inf = sweep_fit(Hb, z, y, fit, E0, t1, shift_w(base_w, phi, sd, c, hc_mean))
                    res[str(phi)] = {"point": pt, "info": inf}
                ok = [(abs(float(p)), float(p), v["point"]) for p, v in res.items() if v["point"] is not None]
                if ok:
                    phi_star = min(ok, key=lambda t: (-t[2]["fit"]["recall"], t[0]))[1]
                    pt = res[str(phi_star)]["point"]; w = shift_w(base_w, phi_star, sd, c, hc_mean)
                    rec["constructions"][name] = {"phi_grid": {p: {"fit": v["point"]["fit"] if v["point"] else None} for p, v in res.items()}, "chosen_phi": phi_star, "point": pt, "info": {"CV_h_c": cv_c}}
                else:
                    pt, w = None, None
                    rec["constructions"][name] = {"phi_grid": {p: {"fit": None} for p in res}, "point": None, "info": {"CV_h_c": cv_c}}
            else:
                w = ws[name]
                pt, inf = sweep_fit(Hb, z, y, fit, E0, t1, w)
                rec["constructions"][name] = {"point": pt, "info": inf}
            if pt is not None:
                hres, U = hold_eval(Hb[hold], z[hold], y[hold], n_ph, n_nh, E0, t1, pt, w)
                rec["constructions"][name]["hold"] = hres
                if best_point is None or pt["fit"]["recall"] > best_point["fit"]["recall"] + 1e-12:
                    best_name, best_point, best_w = name, pt, w
            del pt
        rec["info"] = info
        if best_point is None:
            rec["status"] = "fails_fit"; per_token.append(rec); continue
        ch = rec["constructions"][best_name]
        rec.update({"status": "kept" if ch["hold"]["keep"] else "fails_hold", "chosen": best_name, "chosen_point": {kk: best_point[kk] for kk in ("f", "theta", "alpha", "gamma")}, "hold": ch["hold"], "fit": best_point["fit"]})
        if ch["hold"]["keep"]:
            U_keep[a], W_keep[a] = ((1.0 - best_point["gamma"]) * E0[t1].float() + best_point["alpha"] * best_w).float().cpu().numpy(), best_w
        per_token.append(rec)
        if (j + 1) % 100 == 0:
            print(f"[{time.time() - t0:.0f}s] {j + 1}/{n_tok} tokens, kept so far {sum(1 for r in per_token if r.get('status') == 'kept')}", flush=True)
    kept = [r for r in per_token if r.get("status") == "kept"]

    def potential(rows):
        emitted = sum((r["hold"]["recall"] or 0) * r["n_pos_hold"] for r in rows)
        saved = sum((r["hold"]["recall"] or 0) * r["n_pos_hold"] * (r["k"] - 1) for r in rows)
        return {"saved_tokens_HOLD": saved, "gen_tokens_HOLD": gen_hold, "potential": (saved / gen_hold) if gen_hold else None, "n_tokens": len(rows), "emitted_HOLD": emitted, "fp_HOLD": sum(r["hold"]["fp"] for r in rows), "n_neg_HOLD": sum(r["n_neg_hold"] for r in rows)}

    cap = T3_RESERVOIR[0] + 1217 - 1
    summary = {"n_candidates": len(per_token), "status_counts": {s: sum(1 for r in per_token if r.get("status") == s) for s in sorted({str(r.get("status")) for r in per_token})},
               "kept": len(kept), "potential_all_kept": potential(kept), "potential_kept_within_cap_1217": potential([r for r in kept if r["new_id"] <= cap]),
               "construction_chosen_counts": {n: sum(1 for r in kept if r.get("chosen") == n) for n in constructions},
               "per_construction_pass_counts": {n: {"pass_fit": sum(1 for r in per_token if (r.get("constructions") or {}).get(n, {}).get("point") is not None), "pass_hold": sum(1 for r in per_token if (r.get("constructions") or {}).get(n, {}).get("hold", {}).get("keep"))} for n in constructions},
               "near_constant_direction": {"CV_h_c": round(cv_c, 4), "used_for_R1c": use_c}, "rules": {"precision_min": PRECISION_MIN, "recall_min": RECALL_MIN, "min_tp_fit": MIN_TP_FIT, "min_fit_pos": min_fit_pos, "min_fit_neg": min_fit_neg, "chosen_on": "FIT (max FIT recall; ties R1v1 < R1lda < R1c)"},
               "tokens_sha256": st.out_json.get("tokens_sha256"), "eval_split": "HOLD", "elapsed_s": round(time.time() - t0, 1)}
    if kept:
        summary["joint"] = joint_check(st, kept, U_keep)
        ids_k = np.array([r["new_id"] for r in kept], dtype=np.int64)
        np.savez(out / "rows_U_kept.npz", ids=ids_k, U_out=np.stack([U_keep[a] for a in ids_k]).astype(np.float32))
    gate = {"summary": summary, "per_token": per_token, "store": {k: st.out_json[k] for k in ("corpus", "corpus_sha256", "tokens", "tokens_sha256", "split", "candidate_positions", "pairs", "near_tie_positions_excluded", "reservoir_argmax_positions")}}
    (out / "output_gate.json").write_text(json.dumps(gate, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summary, default=float, ensure_ascii=False)[:3000])
    return gate


def joint_check(st: "Store", kept: list[dict], U_keep: dict) -> dict:
    """All kept rows active at once: every stored candidate position (tokens sharing t1 compete; rows may also win where another
    token's t1 is the argmax) and the off-t1 sample. Per kept token: own positives/negatives won, wins on other candidates'
    positions, wins on the off-t1 sample."""
    ids_k = np.array([r["new_id"] for r in kept], dtype=np.int64)
    Uk = torch.from_numpy(np.stack([U_keep[int(a)] for a in ids_k])).to(torch.bfloat16).cuda()
    t1_k = np.array([r["seq"][0] for r in kept])
    row_of = {int(a): i for i, a in enumerate(ids_k)}
    lab = {}
    for c_, p_, y_ in zip(st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]):
        a = st.cands[int(c_)]
        if a in row_of:
            lab[(int(p_), row_of[a])] = int(y_)
    tp = np.zeros(len(kept), dtype=np.int64); fp = np.zeros(len(kept), dtype=np.int64); cross = np.zeros(len(kept), dtype=np.int64); off = np.zeros(len(kept), dtype=np.int64)
    CH = 65536
    for a0 in range(0, st.n, CH):
        b0 = min(a0 + CH, st.n)
        Hb = st.rows(np.arange(a0, b0)); z = torch.from_numpy(st.pos["Z"][a0:b0]).cuda()
        win = (Hb @ Uk.T).float() > z[:, None]
        rows_idx = np.nonzero(win.any(-1).cpu().numpy())[0]
        am_chunk = st.pos["AM"][a0:b0]
        win_np = win.cpu().numpy()
        for r in rows_idx:
            for ki in np.nonzero(win_np[r])[0]:
                ki = int(ki)
                if t1_k[ki] == am_chunk[r]:
                    y_ = lab.get((a0 + int(r), ki))
                    if y_ == 1: tp[ki] += 1
                    elif y_ == 0: fp[ki] += 1
                    else: cross[ki] += 1
                else:
                    cross[ki] += 1
        del Hb, win
    for a0 in range(0, st.no, CH):
        b0 = min(a0 + CH, st.no)
        Hb = st.rows_other(np.arange(a0, b0)); z = torch.from_numpy(st.poso["Z"][a0:b0]).cuda()
        off += ((Hb @ Uk.T).float() > z[:, None]).sum(0).cpu().numpy()
        del Hb
    return {"n_positions": int(st.n), "n_other_positions": int(st.no), "per_token": {int(a): {"tp": int(tp[i]), "fp": int(fp[i]), "wins_on_other_candidates_positions": int(cross[i]), "wins_on_off_t1_sample": int(off[i])} for i, a in enumerate(ids_k)},
            "pooled_precision_on_own_t1_positions": float(tp.sum() / max(tp.sum() + fp.sum(), 1)), "pooled_recall_on_own_t1_positions_HOLD_and_FIT": None, "total_cross_wins": int(cross.sum()), "total_off_t1_sample_wins": int(off.sum()),
            "note": "positions of both splits pooled; a cross win = a kept row beating the base max where another token's t1 is the argmax (counts against that row's precision in free running)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "evaluate"])
    ap.add_argument("--corpus", default="runs/p5_select_greedy")
    ap.add_argument("--tokens", default="runs/p3/TS3-2982/tokens.json")
    ap.add_argument("--out", default="runs/p5/output_gate")
    ap.add_argument("--split", default="runs/p5/split.json")
    ap.add_argument("--constructions", default="R1v1,R1lda,R1c")
    ap.add_argument("--min-fit-pos", type=int, default=MIN_FIT_POS)
    ap.add_argument("--min-fit-neg", type=int, default=MIN_FIT_NEG)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / args.out
    if args.cmd == "build":
        build(ROOT / args.corpus, ROOT / args.tokens, out, ROOT / args.split)
    else:
        evaluate(out, [c for c in args.constructions.split(",") if c], args.min_fit_pos, args.min_fit_neg, args.limit)


if __name__ == "__main__":
    main()
