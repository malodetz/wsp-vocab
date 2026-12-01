"""P5' kernel tools (SPEC §8 amendment 2026-12-01): the offline gates of steps 2/3 exposed to a future editor session.

  check_output_precision(patch)   — OUTPUT role, no forward: the stored FIT states of the output gate (runs/p5/output_gate) are
                                    scored against the candidate's U rows (bf16, the model's own arithmetic). Nothing is fitted.
  check_input_agreement(patch)    — INPUT role, teacher-forced on FIT SELECT texts re-encoded with the session's merges:
                                    argmax agreement and KL vs the original encoding at the merged token's own position and the
                                    next 16 positions; charges forward budget by tokens (both encodings of every doc used).

Both evaluate a patch written with write_patch() (or the same dict form); the token set is the session's. FIT only — HOLD stays
the orchestrator's report-once split (D33). Guard stubs active in the kernel process: no solvers are used here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gates.input_gate import occurrences  # noqa: E402

OUT_GATE_DIR = ROOT / "runs/p5/output_gate"
SELECT_GREEDY = ROOT / "runs/p5_select_greedy"
AFTER = 16
LOGIT_ROWS = 2048


def _gate_store(kernel):
    from src.gates.output_gate import Store

    if not (OUT_GATE_DIR / "store.json").exists():
        raise kernel.guard.GuardViolation(f"output gate store missing: {OUT_GATE_DIR}/store.json (orchestrator: src/gates/output_gate.py build)")
    st = Store(OUT_GATE_DIR)
    src = Path(__import__("os").environ.get("WSP_SELECT_ANSWERS", SELECT_GREEDY / "outputs.jsonl"))
    want = ROOT / st.out_json["corpus"] / "outputs.jsonl"
    if src.resolve() != want.resolve():
        raise kernel.guard.GuardViolation(f"the gate store was built on {want}, the kernel's SELECT answers come from {src}; point WSP_SELECT_ANSWERS at the greedy SELECT run")
    return st


def check_output_precision(kernel, patch):
    """OUTPUT-role precision/recall of the candidate's U rows on the stored FIT candidate positions (no forward, no budget)."""
    import torch

    t0 = time.time()
    st = _gate_store(kernel)
    cand = kernel._load_candidate(patch)
    U = kernel._fpe.U_new  # (m, D) bf16, rows in sorted(new id) order
    disabled = set(kernel._fpe.disabled)
    cand_rows = {int(a): i for i, a in enumerate(sorted(kernel.patch.seq_of))}
    pos_of = {int(a): j for j, a in enumerate(st.cands)}
    pairs_c, pairs_p, pairs_y = st.pairs["cand"], st.pairs["pidx"], st.pairs["label"]
    order = np.argsort(pairs_c, kind="stable"); pairs_c, pairs_p, pairs_y = pairs_c[order], pairs_p[order], pairs_y[order]
    bounds = np.searchsorted(pairs_c, np.arange(len(st.cands) + 1))
    SPL = st.pos["SPL"]; Z = torch.from_numpy(st.pos["Z"]).cuda()
    per, tot = {}, {"tp": 0, "fp": 0, "n_pos": 0, "n_neg": 0}
    for a, i in cand_rows.items():
        rec = {"text": kernel.tok.decode([a]), "disabled": a in disabled}
        if a not in pos_of:
            rec["note"] = "not in the gate's candidate pool"; per[str(a)] = rec; continue
        lo, hi = int(bounds[pos_of[a]]), int(bounds[pos_of[a] + 1])
        idx_all = pairs_p[lo:hi]; fit = SPL[idx_all] == 0
        idx = idx_all[fit]; y = pairs_y[lo:hi][fit].astype(np.int64)
        rec.update({"n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "base_rate": (float((y == 1).mean()) if len(y) else None)})
        if len(idx) == 0:
            per[str(a)] = rec; continue
        Hb = st.rows(idx); z = Z[idx]
        wins = ((Hb @ U[i]).float() > z).cpu().numpy() if a not in disabled else np.zeros(len(idx), dtype=bool)
        tp, fp = int((wins & (y == 1)).sum()), int((wins & (y == 0)).sum())
        rec.update({"tp": tp, "fp": fp, "precision": (tp / (tp + fp)) if (tp + fp) else None, "recall": (tp / int((y == 1).sum())) if (y == 1).any() else None,
                    "false_emission_rate": (fp / int((y == 0).sum())) if (y == 0).any() else None})
        for k in ("tp", "fp", "n_pos", "n_neg"):
            tot[k] += rec[k]
        per[str(a)] = rec
    overall = {**tot, "precision": (tot["tp"] / (tot["tp"] + tot["fp"])) if (tot["tp"] + tot["fp"]) else None, "recall": (tot["tp"] / tot["n_pos"]) if tot["n_pos"] else None,
               "false_emission_rate": (tot["fp"] / tot["n_neg"]) if tot["n_neg"] else None}
    kernel.log("check_output_precision", patch=cand.get("patch_dir"), tokens=len(per), overall=overall, elapsed_s=round(time.time() - t0, 2))
    return {"split": "FIT", "rule": "a wins iff h.U_bf16 > base max logit at positions where the base argmax is t1 (teacher-forced greedy SELECT texts); precision = tp/(tp+fp), recall = tp/n_pos, false_emission_rate = fp/n_neg",
            "overall": overall, "per_token": per, "elapsed_s": round(time.time() - t0, 2), "forwards_left": kernel.fwd.left}


def check_input_agreement(kernel, patch, max_docs: int = 6, occ_per_doc: int = 200, after: int = AFTER):
    """INPUT-role agreement of the candidate's E_in rows: FIT SELECT texts re-encoded with the session's merges vs the original
    encoding (full context), at the merged token's own position (j=0) and the next `after` positions. Charges tokens of both
    encodings to the forward budget."""
    import torch

    t0 = time.time()
    from src.gates.common import load_select_greedy, load_split

    if not (SELECT_GREEDY / "outputs.jsonl").exists():
        raise kernel.guard.GuardViolation(f"greedy SELECT corpus missing: {SELECT_GREEDY}/outputs.jsonl")
    cand = kernel._load_candidate(patch)
    docs = load_select_greedy(SELECT_GREEDY)
    sp = load_split(ROOT / "runs/p5/split.json")
    fit_q = set(sp["FIT"])
    fit_docs = [d for d in docs if d["qid"] in fit_q]
    # choose docs that contain occurrences of the session's sequences, spread over the split (even stride), at most max_docs
    with_occ = [d for d in fit_docs if occurrences(kernel.patch, d["ids"][d["prompt_len"]:])]
    if not with_occ:
        raise kernel.guard.GuardViolation("no occurrences of the session's sequences in the FIT SELECT texts")
    stride = max(1.0, len(with_occ) / max_docs)
    chosen = [with_occ[int(q * stride)] for q in range(min(max_docs, len(with_occ)))]
    base, fpe = kernel.base, kernel._fpe
    E = base.E
    ids_new = sorted(kernel.patch.seq_of)
    acc = {a: {"n": 0, "cnt": [0] * (after + 1), "agree": [0] * (after + 1), "kl": [[] for _ in range(after + 1)]} for a in ids_new}
    tokens_charged = 0
    for d in chosen:
        gen = d["ids"][d["prompt_len"]:]
        occ = sorted(occurrences(kernel.patch, gen))
        if len(occ) > occ_per_doc:
            s = len(occ) / occ_per_doc; occ = [occ[int(q * s)] for q in range(occ_per_doc)]
        plen = d["prompt_len"]
        merged, spans, last = [], [], 0
        for i, k, a in occ:
            merged += gen[last:i]; spans.append((len(merged), k, a, i)); merged.append(a); last = i + k
        merged += gen[last:]
        ids_m = d["ids"][:plen] + merged
        pos_o, pos_m, tok_list = [], [], []
        for m, k, a, i in spans:
            for j in range(after + 1):
                po, pm = plen + i + k - 1 + j, plen + m + j
                if po < len(d["ids"]) and pm < len(ids_m):
                    pos_o.append(po); pos_m.append(pm); tok_list.append((a, j))
        if not pos_o:
            continue
        tokens_charged += len(d["ids"]) + len(ids_m)
        kernel._charge_tokens(len(d["ids"]) + len(ids_m))
        h_o = base.hidden(d["ids"])[0][pos_o]
        h_m = fpe.hidden(ids_m)[0][pos_m]
        am_o = torch.empty(len(pos_o), dtype=torch.long, device=base.device)
        am_m = torch.empty_like(am_o); kl = torch.empty(len(pos_o), device=base.device)
        for a0 in range(0, len(pos_o), LOGIT_ROWS):
            zo = (h_o[a0:a0 + LOGIT_ROWS] @ E.T).float(); zm = fpe.logits_from_hidden(h_m[a0:a0 + LOGIT_ROWS]).float()
            lpo = zo - torch.logsumexp(zo, dim=-1, keepdim=True); lpm = zm - torch.logsumexp(zm, dim=-1, keepdim=True)
            am_o[a0:a0 + len(lpo)] = zo.argmax(-1); am_m[a0:a0 + len(lpo)] = zm.argmax(-1)
            kl[a0:a0 + len(lpo)] = (lpo.exp() * (lpo - lpm[:, : lpo.shape[1]])).sum(-1)  # KL(p_orig || p_merged) on the original vocabulary's support
            del zo, zm, lpo, lpm
        agree = am_o == am_m
        for q, (a, j) in enumerate(tok_list):
            r = acc[a]; r["n"] += 1 if j == 0 else 0; r["cnt"][j] += 1; r["agree"][j] += int(agree[q]); r["kl"][j].append(float(kl[q]))
        del h_o, h_m
        kernel._clear_cache()
    per = {}
    tot = {"n": 0, "cnt": [0] * (after + 1), "agree": [0] * (after + 1), "kl": [[] for _ in range(after + 1)]}
    for a in ids_new:
        r = acc[a]
        per[str(a)] = {"text": kernel.tok.decode([a]), "n_occ": r["n"], "agree0": (r["agree"][0] / r["cnt"][0]) if r["cnt"][0] else None,
                       "agree_next": (float(np.mean([r["agree"][j] / r["cnt"][j] for j in range(1, after + 1) if r["cnt"][j]])) if any(r["cnt"][1:]) else None), "kl0": (float(np.mean(r["kl"][0])) if r["kl"][0] else None)}
        for j in range(after + 1):
            tot["cnt"][j] += r["cnt"][j]; tot["agree"][j] += r["agree"][j]; tot["kl"][j] += r["kl"][j]
        tot["n"] += r["n"]
    overall = {"n_occ": tot["n"], "agree0": (tot["agree"][0] / tot["cnt"][0]) if tot["cnt"][0] else None, "agree_next": (float(np.mean([tot["agree"][j] / tot["cnt"][j] for j in range(1, after + 1) if tot["cnt"][j]])) if any(tot["cnt"][1:]) else None),
               "kl0": (float(np.mean(tot["kl"][0])) if tot["kl"][0] else None), "docs_used": [d["qid"] for d in chosen], "tokens_charged": tokens_charged}
    kernel.log("check_input_agreement", patch=cand.get("patch_dir"), overall=overall, elapsed_s=round(time.time() - t0, 2))
    return {"split": "FIT", "rule": "j=0: the merged token's own position (predicts the next token); j=1..16: the next 16 positions; agree = argmax equality vs the original encoding, KL(p_orig || p_merged) over the vocabulary",
            "overall": overall, "per_token": per, "elapsed_s": round(time.time() - t0, 2), "forwards_left": kernel.fwd.left}
