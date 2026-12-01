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
CV_FOLDS = 3                 # D35: 3 document-blocked folds (5 pre-registered; runtime), lambda grid unchanged
LDA_LAMBDA_SCALE = (1e-2, 1e-1, 1.0, 10.0)   # x tr(Sigma)/D
R1C_CV_MAX, R1C_PHI = 0.2, (-0.5, -0.25, 0.0, 0.25, 0.5)  # phi in units of sd(h.w) over FIT positives
LOGIT_CHUNK = 4096
FIT_NEG_CAP = 60_000        # FIT negatives used for FITTING (mu-, Sigma, CV); every FIT/HOLD position is still evaluated
XS_N = 100_000              # D34: fixed sample of store positions (argmax = some other t1) used as extended negatives of the X arms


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
def build(corpus: Path, tokens: Path, out: Path, split_path: Path | None, limit_docs: int = 0, longest: bool = False) -> dict:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    docs_all = load_select_greedy(corpus)
    sp = load_split(split_path) if split_path and split_path.exists() else write_split(docs_all, Path("runs/p5/split.json"), str(corpus))  # the split always covers the WHOLE corpus
    split_of = {q: 0 for q in sp["FIT"]}; split_of.update({q: 1 for q in sp["HOLD"]})
    assert set(split_of) == {d["qid"] for d in docs_all}, "split does not cover the corpus"
    docs = docs_all
    if limit_docs:  # smoke: the longest docs (memory) or the first ones
        docs = sorted(docs_all, key=lambda d: -len(d["ids"]))[:limit_docs] if longest else docs_all[:limit_docs]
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
            b = min(a + LOGIT_CHUNK, last + 1)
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
                # labels (positives: text continues with t1..tk; negatives: continues with t1 but not t2..tk; near-ties excluded)
                am_c = am[cand]
                for r in range(n):
                    p = int(sel[r]); t1 = int(am_c[r]); nxt = ids[p + 1] if p + 1 < T else None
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
    store = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_docs_corpus": len(docs_all), "limit_docs": limit_docs, "corpus": str(corpus.relative_to(ROOT)), "corpus_sha256": sha_file(corpus / "outputs.jsonl"), "tokens": str(tokens.relative_to(ROOT) if tokens.is_absolute() else tokens),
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
        self.perm = None  # P49: with a t1-ordered relayout (hidden_byt1.bin + perm.npy) rows are stored grouped by first token
        if (out / "perm.npy").exists() and (out / "hidden_byt1.bin").exists():
            self.H = np.memmap(out / "hidden_byt1.bin", dtype=np.uint16, mode="r", shape=(self.n, self.D))
            self.perm = np.load(out / "perm.npy")
        self.HO = np.memmap(out / "hidden_other.bin", dtype=np.uint16, mode="r", shape=(s["generated_positions"] // s["other_stride"] + 2, self.D))[: self.no]
        self._n_other_alloc = s["generated_positions"] // s["other_stride"] + 2
        self.pos = dict(np.load(out / "pos.npz")); self.poso = dict(np.load(out / "pos_other.npz")); self.pairs = dict(np.load(out / "pairs.npz"))
        self.cands, self.seqs = s["cands"], [tuple(x) for x in s["seqs"]]

    @staticmethod
    def _to_bf16(a: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).cuda()

    def rows(self, idx: np.ndarray):
        """bf16 hidden rows (n, D) on CUDA from the uint16 store (candidate positions); idx are ORIGINAL store positions."""
        if self.perm is not None:
            idx = self.perm[idx]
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


def _scores(blocks, w):
    """score ratio r = h.w / max logit for blocks = [(H bf16, z, y, fitmask)] -> concatenated r, y, fit (1-D tensors, no row copies)."""
    rs, ys, fs = [], [], []
    for H, z, y, fm in blocks:
        rs.append((H @ w.to(torch.bfloat16)).float() / torch.clamp(z, min=1e-3)); ys.append(y); fs.append(fm)
    return torch.cat(rs), torch.cat(ys), torch.cat(fs)


def _wins(blocks, E0, t1, alpha, gamma, w):
    """bf16 evaluation of U = (1-gamma) E0[t1] + alpha w over all rows of the blocks -> concatenated wins, U."""
    U = ((1.0 - gamma) * E0[t1].float() + alpha * w).to(torch.bfloat16)
    return torch.cat([(H @ U).float() > z for H, z, y, fm in blocks]), U


def _stats(wins, y, mask, own_slice=None):
    pos = (y == 1) & mask; neg = (y == 0) & mask
    tp, fp = int((wins & pos).sum()), int((wins & neg).sum())
    res = {"tp": tp, "fp": fp, "n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "precision": (tp / (tp + fp)) if (tp + fp) else None, "recall": (tp / int(pos.sum())) if int(pos.sum()) else None}
    if own_slice is not None:
        a, b = own_slice
        wo, yo, mo = wins[a:b], y[a:b], mask[a:b]
        po, no = (yo == 1) & mo, (yo == 0) & mo
        tpo, fpo = int((wo & po).sum()), int((wo & no).sum())
        res["own_t1"] = {"tp": tpo, "fp": fpo, "n_neg": int(no.sum()), "precision": (tpo / (tpo + fpo)) if (tpo + fpo) else None}
    return res


def sweep_fit(blocks, E0, t1, w, min_tp=MIN_TP_FIT):
    """D30 threshold selection on FIT (fitmask). blocks = [(H bf16, z, y, fitmask)]: own-t1 rows first, then the extended negatives.
    Every ladder point is evaluated in bf16 with the quantised U over ALL rows (FIT and HOLD); only the FIT statistics select the
    point. Returns (chosen point, HOLD stats at the chosen point, info)."""
    r, y, fit = _scores(blocks, w)
    pos = y == 1
    if not (pos & fit).any():
        return None, None, {"reason": "no FIT positives"}
    mp = float(r[pos & fit].mean())
    if mp <= 0:
        return None, None, {"reason": "no_separation (mean+ h.w <= 0)"}
    alpha = 1.0 / mp
    rneg = torch.sort(r[(y == 0) & fit], descending=True).values
    rpos_max = float(r[pos & fit].max())
    sd = float(r[pos & fit].std()) if int((pos & fit).sum()) > 1 else 1.0
    ladder = []
    chosen = hold = None
    for f in fp_ladder(int(((y == 0) & fit).sum()), int((pos & fit).sum())):
        theta = (float(rneg[0]) if len(rneg) else float(rpos_max)) if f == 0 else 0.5 * (float(rneg[f - 1]) + float(rneg[f]))
        gamma = theta * alpha
        wins, U = _wins(blocks, E0, t1, alpha, gamma, w)
        st_fit = _stats(wins, y, fit)
        ladder.append({"f": f, "theta": theta, **{k: st_fit[k] for k in ("tp", "fp", "precision", "recall")}})
        if chosen is None and st_fit["precision"] is not None and st_fit["precision"] >= PRECISION_MIN and st_fit["tp"] >= min_tp:
            chosen = {"f": f, "theta": theta, "alpha": alpha, "gamma": gamma, "fit": st_fit}
            hold = _stats(wins, y, ~fit, own_slice=(0, blocks[0][0].shape[0]))
            hold["keep"] = bool(hold["precision"] is not None and hold["precision"] >= PRECISION_MIN and hold["recall"] is not None and hold["recall"] >= RECALL_MIN)
            hold["U_norm_bf16"] = float(U.float().norm())
            break
    if chosen is None:
        return None, None, {"reason": f"no threshold with FIT precision >= {PRECISION_MIN} and >= {min_tp} true positives", "ladder": ladder, "alpha": alpha, "sd_pos": sd}
    return chosen, hold, {"sd_pos": sd}


def lda_fit(Hf, pos_f, folds, D, dev):
    """R1lda (reference arm, closed-form solver): pooled within-class covariance on the FIT rows, lambda by document-blocked CV
    (objective: mean held-out recall at precision >= 0.99; ties -> larger lambda). The rows are centred once with the full
    class means (P49: per-fold re-centring cost 2 fp32 copies per fold); returns (w, info)."""
    Xc = Hf.float(); Xc[pos_f] -= Hf[pos_f].float().mean(0); Xc[~pos_f] -= Hf[~pos_f].float().mean(0)
    Sigma = (Xc.T @ Xc) / max(Hf.shape[0] - 2, 1)
    tr = float(torch.diagonal(Sigma).mean())
    eye = torch.eye(D, device=dev)
    best = None
    for lam_scale in LDA_LAMBDA_SCALE:
        recs = []
        for fo in range(CV_FOLDS):
            tr_m, te_m = folds != fo, folds == fo
            if int((tr_m & pos_f).sum()) < 2 or int((tr_m & ~pos_f).sum()) < 2 or int((te_m & pos_f).sum()) < 1:
                recs.append(0.0); continue
            Xt = Xc[tr_m]; pt = pos_f[tr_m]
            S_t = (Xt.T @ Xt) / max(int(tr_m.sum()) - 2, 1)
            diff_t = Hf[tr_m][pt].float().mean(0) - Hf[tr_m][~pt].float().mean(0)
            w_t = torch.linalg.solve(S_t + lam_scale * tr * eye, diff_t)
            del Xt, S_t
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
    del Xc, Sigma
    return w, {"lambda_scale": best[1], "lambda": best[1] * tr, "cv_recall_at_precision": best[0], "folds": CV_FOLDS}


def shift_w(w, phi, sd, c, hc_mean):
    """R1c: constant score shift phi (units of sd of h.w over FIT positives) realised through the near-constant direction c."""
    return w + (phi * sd / hc_mean) * c


@torch.inference_mode()
def evaluate(out: Path, constructions: list[str], min_fit_pos: int = MIN_FIT_POS, min_fit_neg: int = MIN_FIT_NEG, limit: int = 0, xs_n: int = XS_N, results_dir: Path | None = None, save_w: bool = False) -> dict:
    """Per token: the pre-registered own-t1 arms (R1v1, R1lda, R1c) and — D34, added after the joint check of the smoke showed that
    own-t1 rows hijack off-t1 positions — the extended-negative arms (suffix X: R1v1X, R1ldaX) whose negatives are the own t1
    negatives PLUS a fixed sample of other candidate positions (argmax = some other t1) and the off-T1 sample. The keep rule of an X
    arm uses the precision over ALL its negatives. The surviving set = tokens kept by an X arm (safe by construction check)."""
    torch.backends.cuda.matmul.allow_tf32 = True  # P49: covariances of the LDA fits in TF32 (fp32 solve; the gate evaluation itself is bf16/fp32 unchanged)
    st = Store(out)
    base = engine()
    E0 = base.E
    D, dev = st.D, base.device
    cand, pidx, label = st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]
    order = np.argsort(cand, kind="stable"); cand, pidx, label = cand[order], pidx[order], label[order]
    bounds = np.searchsorted(cand, np.arange(len(st.cands) + 1))
    SPL = torch.from_numpy(st.pos["SPL"].astype(np.int64)).cuda(); Z = torch.from_numpy(st.pos["Z"]).cuda(); AM = st.pos["AM"]; DOC = st.pos["DOC"]
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(Path(base.model_dir) / "tokenizer.json"))
    texts = {a: hf.decode(list(seq), skip_special_tokens=False) for a, seq in zip(st.cands, st.seqs)}
    gen_hold = st.out_json["split"]["gen_tokens_HOLD"]
    # near-constant direction c (mean candidate state over a stride sample), CV of h.c
    samp = np.arange(0, st.n, max(1, st.n // 100_000))
    Hs = st.rows(samp).float()
    c = Hs.mean(0); hc = Hs @ c; hc_mean = float(hc.mean()); cv_c = float(hc.std() / hc_mean) if hc_mean != 0 else float("inf")
    del Hs
    use_c = "R1c" in constructions and cv_c <= R1C_CV_MAX
    print(json.dumps({"near_constant_direction": {"CV_h_c": round(cv_c, 4), "n_sample": int(len(samp)), "used_for_R1c": use_c}}), flush=True)
    # D34: fixed extended-negative sample (seeded), resident on the GPU: XS_N store positions + every off-T1 sample position
    use_x = any(n.endswith("X") for n in constructions)
    if use_x:
        rng = np.random.default_rng(0)
        xs_idx = np.sort(rng.choice(st.n, min(xs_n, st.n), replace=False))
        HX, ZX, AX, SX, DX = st.rows(xs_idx), Z[xs_idx], AM[xs_idx], SPL[xs_idx], torch.from_numpy(DOC[xs_idx].astype(np.int64)).cuda()
        doc_split = np.array([0 if d["split"] == "FIT" else 1 for d in st.out_json["per_doc"]])
        o_idx = np.arange(st.no)
        HO_all, ZO_t, SO, DO_t = st.rows_other(o_idx), torch.from_numpy(st.poso["Z"]).cuda(), torch.from_numpy(doc_split[st.poso["DOC"]]).cuda(), torch.from_numpy(st.poso["DOC"].astype(np.int64)).cuda()
        print(json.dumps({"extended_negatives": {"store_sample": int(len(xs_idx)), "off_t1_sample": int(st.no)}}), flush=True)
    per_token, U_keep = [], {}
    W_all: dict[str, dict[int, np.ndarray]] = {}  # arm -> new_id -> fitted direction (P5b' D38, --save-w)
    t0 = time.time()
    n_tok = len(st.cands) if not limit else min(limit, len(st.cands))
    # P49: candidates are processed grouped by their first token t1 — every candidate of a group labels the SAME positions, so the
    # group's hidden rows are read from the store once (a per-candidate loop re-read the 15 GB store 37x)
    groups: dict[int, list[int]] = {}
    for j in range(n_tok):
        groups.setdefault(st.seqs[j][0], []).append(j)
    n_done = 0
    for t1, js in groups.items():
        parts = [slice(int(bounds[j]), int(bounds[j + 1])) for j in js]  # the group's candidates are not contiguous in id order
        pg = np.concatenate([pidx[sl] for sl in parts]); lab_g = np.concatenate([label[sl] for sl in parts]).astype(np.int64)
        uniq, inv = np.unique(pg, return_inverse=True)
        Hg, zg, sg, dg = st.rows(uniq), Z[uniq], SPL[uniq], DOC[uniq]
        offs = np.cumsum([0] + [int(sl.stop - sl.start) for sl in parts])
        for gi, j in enumerate(js):
            a = st.cands[j]; seq = st.seqs[j]; k = len(seq)
            rec = {"new_id": a, "text": texts[a], "seq": list(seq), "k": k}
            rows_a = inv[offs[gi]:offs[gi + 1]]; y_a = lab_g[offs[gi]:offs[gi + 1]]
            # a position may carry several pair rows of the same candidate? (no: one label per (candidate, position)); keep the first
            if len(rows_a) == 0:
                rec["status"] = "no_occurrences"; per_token.append(rec); continue
            Hb = Hg[rows_a]; z = zg[rows_a]; spl = sg[rows_a]; dc = dg[rows_a]
            y = torch.from_numpy(y_a).cuda()
            blocks_own = [(Hb, z, y, spl, torch.from_numpy(dc.astype(np.int64)).cuda())]
            n_pf, n_nf, n_ph, n_nh = int((y[spl == 0] == 1).sum()), int((y[spl == 0] == 0).sum()), int((y[spl == 1] == 1).sum()), int((y[spl == 1] == 0).sum())
            rec.update({"n_pos_fit": n_pf, "n_neg_fit": n_nf, "n_pos_hold": n_ph, "n_neg_hold": n_nh,
                        "base_rate_fit": (n_pf / (n_pf + n_nf)) if (n_pf + n_nf) else None, "base_rate_hold": (n_ph / (n_ph + n_nh)) if (n_ph + n_nh) else None})
            if n_pf < min_fit_pos or n_nf < min_fit_neg:
                rec["status"] = "insufficient_fit"; per_token.append(rec); continue
            if n_ph < 1:
                rec["status"] = "no_hold_positives"; per_token.append(rec); continue
            rec["constructions"] = {}
            res_own = gate_arms(blocks_own, None, dc, len(rows_a), E0, t1, D, dev, j, [n for n in constructions if not n.endswith("X")], c, hc_mean, cv_c, use_c)
            best_name, best_point, best_w = res_own.pop("_best", (None, None, None))
            if save_w:
                for n_, w_ in res_own.pop("_ws", {}).items():
                    W_all.setdefault(n_, {})[a] = w_.float().cpu().numpy()
            rec["constructions"].update(res_own)
            if use_x:
                inv_rows = int((AX == t1).sum())  # store-sample rows whose argmax IS t1 duplicate the own positions -> invalidated (y = -1)
                y_x = torch.from_numpy(np.where(AX == t1, -1, 0)).long().cuda(); ok_x = y_x == 0
                blocks_ext = [(HX, ZX, y_x, SX, DX), (HO_all, ZO_t, torch.zeros(st.no, dtype=torch.long, device=dev), SO, DO_t)]
                rec["n_neg_ext_fit"] = int(((SX == 0) & ok_x).sum() + int((SO == 0).sum())); rec["n_neg_ext_hold"] = int(((SX == 1) & ok_x).sum() + int((SO == 1).sum()))
                res_x = gate_arms(blocks_own, blocks_ext, dc, len(rows_a), E0, t1, D, dev, j, [n for n in constructions if n.endswith("X")], c, hc_mean, cv_c, use_c)
                bx = res_x.pop("_best")
                if save_w:
                    for n_, w_ in res_x.pop("_ws", {}).items():
                        W_all.setdefault(n_, {})[a] = w_.float().cpu().numpy()
                rec["constructions"].update(res_x)
                if bx[0] is not None:
                    best_name, best_point, best_w = bx
            rec["info"] = {n: rec["constructions"][n].get("info") for n in rec["constructions"] if rec["constructions"][n].get("info")}
            if best_point is None:
                rec["status"] = "fails_fit"; per_token.append(rec); continue
            ch = rec["constructions"][best_name]
            rec.update({"status": "kept" if ch["hold"]["keep"] else "fails_hold", "chosen": best_name, "chosen_point": {kk: best_point[kk] for kk in ("f", "theta", "alpha", "gamma")}, "hold": ch["hold"], "fit": best_point["fit"]})
            if ch["hold"]["keep"]:
                U_keep[a] = ((1.0 - best_point["gamma"]) * E0[t1].float() + best_point["alpha"] * best_w).float().cpu().numpy()
            per_token.append(rec)
            n_done += 1
            if n_done % 100 == 0:
                print(f"[{time.time() - t0:.0f}s] {n_done}/{n_tok} tokens, kept so far {sum(1 for r in per_token if r.get('status') == 'kept')}", flush=True)
        del Hg, zg, sg
        torch.cuda.empty_cache()
    per_token.sort(key=lambda r: r["new_id"])
    kept = [r for r in per_token if r.get("status") == "kept"]
    res_dir = out if results_dir is None else results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "per_token.json").write_text(json.dumps(per_token, indent=0, ensure_ascii=False, default=float))  # P50: results on disk before any summary code
    np.savez(res_dir / "U_keep.npz", ids=np.array(sorted(U_keep), dtype=np.int64), U=np.stack([U_keep[a] for a in sorted(U_keep)]) if U_keep else np.zeros((0, D)))
    for n_, wd in W_all.items():  # fitted directions, NaN where a token has no fit for the arm
        M = np.full((len(st.cands), D), np.nan, dtype=np.float32)
        for a, w_ in wd.items():
            M[st.cands.index(a)] = w_
        np.savez(res_dir / f"rows_w_{n_}.npz", cands=np.array(st.cands, dtype=np.int64), w=M)
    return summarize(st, res_dir, per_token, kept, U_keep, constructions, min_fit_pos, min_fit_neg, cv_c, use_c, t0, xs_n if use_x else 0, c)


def summarize(st, out: Path, per_token, kept, U_keep, constructions, min_fit_pos, min_fit_neg, cv_c, use_c, t0, xs_n, c=None):
    gen_hold = st.out_json["split"]["gen_tokens_HOLD"]
    if cv_c is None:  # summarize path: recompute the near-constant-direction CV from a stride sample
        samp = np.arange(0, st.n, max(1, st.n // 50_000))
        Hs = st.rows(samp).float(); cc = Hs.mean(0); hc = Hs @ cc
        cv_c = float(hc.std() / float(hc.mean())) if float(hc.mean()) != 0 else float("inf"); del Hs

    def potential(rows):
        emitted = sum((r["hold"]["recall"] or 0) * r["n_pos_hold"] for r in rows)
        saved = sum((r["hold"]["recall"] or 0) * r["n_pos_hold"] * (r["k"] - 1) for r in rows)
        return {"saved_tokens_HOLD": saved, "gen_tokens_HOLD": gen_hold, "potential": (saved / gen_hold) if gen_hold else None, "n_tokens": len(rows), "emitted_HOLD": emitted, "fp_HOLD": sum(r["hold"]["fp"] for r in rows), "n_neg_HOLD": sum(r["hold"]["n_neg"] for r in rows)}

    cap = T3_RESERVOIR[0] + 1217 - 1
    summary = {"n_candidates": len(per_token), "status_counts": {s: sum(1 for r in per_token if r.get("status") == s) for s in sorted({str(r.get("status")) for r in per_token})},
               "kept": len(kept), "potential_all_kept": potential(kept), "potential_kept_within_cap_1217": potential([r for r in kept if r["new_id"] <= cap]),
               "construction_chosen_counts": {n: sum(1 for r in kept if r.get("chosen") == n) for n in constructions},
               "per_construction_pass_counts": {n: {"pass_fit": sum(1 for r in per_token if ((r.get("constructions") or {}).get(n) or {}).get("point") is not None), "pass_hold": sum(1 for r in per_token if ((r.get("constructions") or {}).get(n) or {}).get("hold") and r["constructions"][n]["hold"].get("keep"))} for n in constructions},
               "near_constant_direction": {"CV_h_c": round(cv_c, 4), "used_for_R1c": use_c}, "rules": {"precision_min": PRECISION_MIN, "recall_min": RECALL_MIN, "min_tp_fit": MIN_TP_FIT, "min_fit_pos": min_fit_pos, "min_fit_neg": min_fit_neg, "chosen_on": "FIT (max FIT recall; ties R1v1 < R1lda < R1c; X arms preferred over own-t1 arms when both pass FIT)", "fit_neg_cap": FIT_NEG_CAP, "extended_negative_sample": int(min(xs_n, st.n)) if xs_n else 0},
               "tokens_sha256": st.out_json.get("tokens_sha256"), "eval_split": "HOLD", "elapsed_s": round(time.time() - t0, 1)}
    summary["joint"] = joint_check(st, kept, U_keep) if kept else {"note": "no kept tokens"}
    ids_k = np.array([r["new_id"] for r in kept], dtype=np.int64)
    if kept:
        np.savez(out / "rows_U_kept.npz", ids=ids_k, U_out=np.stack([U_keep[int(a)] for a in ids_k]).astype(np.float32))
    gate = {"summary": summary, "per_token": per_token, "store": {k: st.out_json[k] for k in ("corpus", "corpus_sha256", "tokens", "tokens_sha256", "split", "candidate_positions", "pairs", "near_tie_positions_excluded", "reservoir_argmax_positions")}}
    (out / "output_gate.json").write_text(json.dumps(gate, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summary, default=float, ensure_ascii=False)[:3000])
    return gate


def gate_arms(blocks_own, blocks_ext, dc, n_own_rows, E0, t1, D, dev, j, names, c, hc_mean, cv_c, use_c):
    """The constructions of one token on one negative definition. blocks_own = [(H bf16 (n_own,), z, y, spl, doc)] of the own-t1
    positions; blocks_ext = [(H, z, split, doc)] extended negatives or None. The fit uses the FIT rows (positives + at most
    FIT_NEG_CAP negatives); the sweep evaluates every ladder point over all rows without copying them (P49)."""
    orig = {n.rstrip("X") if n.endswith("X") else n: n for n in names}  # X arms run the same constructions on the extended negatives
    names = list(orig)
    own_H, own_z, own_y, own_spl = (torch.cat([b[i] for b in blocks_own]) for i in range(4))
    n_own = own_H.shape[0]
    dc_np = np.concatenate([(b[4].cpu().numpy() if hasattr(b[4], "cpu") else np.asarray(b[4])) for b in blocks_own])
    if blocks_ext:  # blocks_ext = [(H, z, y_ext, split, doc)]: y_ext = 0 for valid extended negatives, -1 for invalidated rows
        ext_H = torch.cat([b[0] for b in blocks_ext]); ext_z = torch.cat([b[1] for b in blocks_ext]); ext_y = torch.cat([b[2] for b in blocks_ext]); ext_spl = torch.cat([b[3] for b in blocks_ext])
        dc_ext = np.concatenate([dc_np] + [(b[4].cpu().numpy() if hasattr(b[4], "cpu") else np.asarray(b[4])) for b in blocks_ext])
    else:
        ext_H = torch.zeros((0, D), dtype=torch.bfloat16, device=dev); ext_z = torch.zeros((0,), device=dev); ext_y = torch.zeros((0,), dtype=torch.long, device=dev); ext_spl = ext_y; dc_ext = dc_np
    y = torch.cat([own_y, ext_y]); fit = torch.cat([own_spl == 0, ext_spl == 0])
    eval_fit = fit & (y >= 0)  # every FIT row is EVALUATED (precision over all FIT negatives); invalidated rows (y = -1) never are
    fit_rows = eval_fit.clone()
    n_nf = int(((y == 0) & eval_fit).sum())
    if n_nf > FIT_NEG_CAP:  # bound the FITTING set only: keep every positive, subsample the FIT negatives (seeded) — P51
        neg_fit = np.nonzero(eval_fit.cpu().numpy() & (y.cpu().numpy() == 0))[0]
        keep = np.sort(np.random.default_rng(j).choice(neg_fit, FIT_NEG_CAP, replace=False))
        fit_rows = (y == 1) & eval_fit; fit_rows[torch.from_numpy(keep).cuda()] = True
    fi = fit_rows.nonzero().flatten()
    Hf = torch.cat([own_H[fi[fi < n_own]], ext_H[fi[fi >= n_own] - n_own]]); yf = y[fi]
    pos_f = yf == 1
    mu_p, mu_m = Hf[pos_f].float().mean(0), Hf[~pos_f].float().mean(0)
    diff = mu_p - mu_m
    info, ws = {}, {}
    if "R1v1" in names:
        ws["R1v1"] = diff
    if "R1lda" in names or use_c:
        docs_np = dc_ext[fi.cpu().numpy()]
        fold_of = {d: i % CV_FOLDS for i, d in enumerate(np.unique(docs_np))}
        folds = torch.from_numpy(np.array([fold_of[d] for d in docs_np])).cuda()
        w_lda, info["lda"] = lda_fit(Hf, pos_f, folds, D, dev)
        if "R1lda" in names:
            ws["R1lda"] = w_lda
    del Hf
    blocks = [(own_H, own_z, own_y, eval_fit[:n_own])] + ([(ext_H, ext_z, ext_y, eval_fit[n_own:])] if ext_H.shape[0] else [])
    out = {}
    best = (None, None, None)
    for name in list(ws) + (["R1c"] if use_c else []):
        if name == "R1c":
            base_w = w_lda; r0 = (own_H @ base_w.to(torch.bfloat16)).float(); sd = float(r0[(own_y == 1) & eval_fit[:n_own]].std()) or 1.0
            res = {}
            for phi in R1C_PHI:
                pt, hd, inf = sweep_fit(blocks, E0, t1, shift_w(base_w, phi, sd, c, hc_mean))
                res[str(phi)] = {"point": pt}
            ok = [(abs(float(p_)), float(p_)) for p_, v in res.items() if v["point"] is not None]
            if ok:
                phi_star = min(ok, key=lambda t: (-res[str(t[1])]["point"]["fit"]["recall"], t[0]))[1]
                pt, hd, w = res[str(phi_star)]["point"], res[str(phi_star)]["hold"], shift_w(base_w, phi_star, sd, c, hc_mean)
                out[orig[name]] = {"phi_grid": {p_: {"fit": v["point"]["fit"] if v["point"] else None} for p_, v in res.items()}, "chosen_phi": phi_star, "point": pt, "hold": hd, "info": {"CV_h_c": cv_c}}
            else:
                pt, hd, w = None, None, None
                out[orig[name]] = {"phi_grid": {p_: {"fit": v["point"]["fit"] if v["point"] else None} for p_, v in res.items()}, "point": None, "info": {"CV_h_c": cv_c}}
        else:
            w = ws[name]
            pt, hd, inf = sweep_fit(blocks, E0, t1, w)
            out[orig[name]] = {"point": pt, "hold": hd, "info": inf}
        if pt is not None:
            out[orig[name]]["hold"] = hd
            if best[1] is None or pt["fit"]["recall"] > best[1]["fit"]["recall"] + 1e-12:
                best = (orig[name], pt, w)
    out["_best"] = best
    out["_ws"] = {orig[n]: w for n, w in ws.items()}  # P5b' D38: the fitted directions (own-t1 arms and X arms under their own names)
    return out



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


def relayout(out: Path, chunk: int = 65536) -> dict:
    """P49: rewrite hidden.bin grouped by first token (positions sorted by (argmax, position)) so that every t1 group reads a
    contiguous range; random 4 KB reads of the 15 GB store were the bottleneck (10k IOPS). Original positions are kept via perm."""
    st = Store(out)
    perm = np.lexsort((np.arange(st.n), st.pos["AM"].astype(np.int64)))  # perm[old] = new position
    src = np.memmap(out / "hidden.bin", dtype=np.uint16, mode="r", shape=(st.out_json["generated_positions"], st.D))
    dst = np.memmap(out / "hidden_byt1.bin", dtype=np.uint16, mode="w+", shape=(st.n, st.D))
    t0 = time.time()
    for a in range(0, st.n, chunk):
        b = min(a + chunk, st.n)
        dst[perm[a:b]] = src[a:b]
        if (a // chunk) % 20 == 0:
            print(f"[{time.time() - t0:.0f}s] relayout {b}/{st.n}", flush=True)
    dst.flush(); del dst
    np.save(out / "perm.npy", perm)
    # verify a few rows
    chk = np.random.default_rng(0).choice(st.n, 1000, replace=False)
    assert (np.asarray(src[chk]) == np.asarray(np.memmap(out / "hidden_byt1.bin", dtype=np.uint16, mode="r", shape=(st.n, st.D))[perm[chk]])).all()
    print(json.dumps({"relayout": str(out / "hidden_byt1.bin"), "n": int(st.n), "elapsed_s": round(time.time() - t0, 1)}))
    return {"n": int(st.n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "evaluate", "relayout", "summarize"])
    ap.add_argument("--corpus", default="runs/p5_select_greedy")
    ap.add_argument("--tokens", default="runs/p3/TS3-2982/tokens.json")
    ap.add_argument("--out", default="runs/p5/output_gate")
    ap.add_argument("--split", default="runs/p5/split.json")
    ap.add_argument("--constructions", default="R1v1,R1lda,R1c,R1v1X,R1ldaX")
    ap.add_argument("--min-fit-pos", type=int, default=MIN_FIT_POS)
    ap.add_argument("--min-fit-neg", type=int, default=MIN_FIT_NEG)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--xs-n", type=int, default=XS_N)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--longest", action="store_true")
    ap.add_argument("--results-dir", default=None, help="P5b': write per_token.json / U_keep.npz / output_gate.json / rows_U_kept.npz / rows_w_*.npz here instead of the store directory")
    ap.add_argument("--save-w", action="store_true", help="P5b' D38: save the fitted direction of every arm (rows_w_<arm>.npz)")
    args = ap.parse_args()
    out = ROOT / args.out
    if args.cmd == "build":
        build(ROOT / args.corpus, ROOT / args.tokens, out, ROOT / args.split, args.limit_docs, args.longest)
    elif args.cmd == "relayout":
        relayout(out)
    elif args.cmd == "summarize":  # P50: rebuild output_gate.json from per_token.json + U_keep.npz (no model needed except the joint check)
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        st = Store(out)
        per_token = json.loads((out / "per_token.json").read_text())
        kept = [r for r in per_token if r.get("status") == "kept"]
        uk = np.load(out / "U_keep.npz")
        U_keep = {int(a): uk["U"][i] for i, a in enumerate(uk["ids"])}
        summarize(st, out, per_token, kept, U_keep, [n for n in ("R1v1", "R1lda", "R1c", "R1v1X", "R1ldaX") if any(n in (r.get("constructions") or {}) for r in per_token)], args.min_fit_pos, args.min_fit_neg, None, False, 0.0, 0)
    else:
        evaluate(out, [c for c in args.constructions.split(",") if c], args.min_fit_pos, args.min_fit_neg, args.limit, args.xs_n, (ROOT / args.results_dir) if args.results_dir else None, args.save_w)


if __name__ == "__main__":
    main()
