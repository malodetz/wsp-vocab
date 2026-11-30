"""Free-running emission classification against M0's text (user request 2026-11-29).

For every emission of a merged token in an arm's answer, compare with M0's text at the same position (same prefix):
  (a) correct   : M0's text continues with exactly this sequence here  -> a later divergence is an INPUT-role failure
  (b) spurious  : M0's text does not continue with this sequence here -> OUTPUT-role free-running false positive
  (after)       : the emission lies after the first divergence (no common prefix) -> not classified
Emission positions come from the recorded generated IDs (`gen_ids`, exact) or, for older runs, from re-tokenising the
arm's text with the patched tokenizer (approximate: BPE context effects).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.tok.patch import TokenPatch  # noqa: E402


def decode_piece(hf, patch, t):
    return hf.decode(patch.expand([t]), skip_special_tokens=False) if t in patch.seq_of else hf.decode([t], skip_special_tokens=False)


def spans_from_gen_ids(gen_ids, patch, hf):
    """-> (spans, emissions): spans[i] = (start, end) char span of generated token i in the decoded text;
    emissions = [{'tok_index', 'new_id', 'start', 'end', 'text'}] for merged tokens."""
    spans, pos, em = [], 0, []
    for i, t in enumerate(gen_ids):
        piece = decode_piece(hf, patch, t)
        spans.append((pos, pos + len(piece)))
        if t in patch.seq_of and t not in patch.disabled:
            em.append({"tok_index": i, "new_id": t, "start": pos, "end": pos + len(piece), "text": piece})
        pos += len(piece)
    return spans, em


def spans_from_text(text, hf, patch):
    """Approximate (older runs): greedy re-tokenisation of the arm's own text."""
    enc = hf.encode(text, add_special_tokens=False)
    ids, offs = list(enc.ids), enc.offsets
    spans, em, i, n, L, k_idx = [], [], 0, len(ids), patch._maxlen, 0
    while i < n:
        hit = None
        for k in range(min(L, n - i), 1, -1):
            nid = patch.id_of.get(tuple(ids[i:i + k]))
            if nid is not None and nid not in patch.disabled:
                hit = (nid, k); break
        if hit:
            em.append({"tok_index": k_idx, "new_id": hit[0], "start": offs[i][0], "end": offs[i + hit[1] - 1][1], "text": hf.decode(patch.expand([hit[0]]), skip_special_tokens=False)})
            spans.append((offs[i][0], offs[i + hit[1] - 1][1]))
            i += hit[1]
        else:
            spans.append(offs[i]); i += 1
        k_idx += 1
    return spans, em


def first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def classify(emissions, m0_text, div):
    """adds 'cls' in {'correct','spurious','after'} to each emission dict."""
    for e in emissions:
        s, t = e["start"], e["end"]
        if s > div:  # the texts already differed before this emission: no common prefix to compare against
            e["cls"] = "after"
        elif m0_text[s:t] == e["text"]:
            e["cls"] = "correct"
        else:
            e["cls"] = "spurious"
    return emissions


def first_emissions(per_answer):
    """P5' step 0b (D21 fix): the FIRST merged emission of every answer that has one (lowest tok_index), with its class.
    The first emission is the only one that is guaranteed to lie on the common prefix with M0 (before any divergence the
    arm has caused itself), so 'spurious' first emissions count output-role false positives without the 'after' sink that
    made the P4' spurious_rate_of_emitted (150 / 29,983 = 0.5 %) pass a hijacked arm."""
    out = []
    for a in per_answer:
        em = [e for e in a["emissions"] if e["cls"] in ("correct", "spurious")]
        if em:
            e = min(em, key=lambda x: x["tok_index"])
            out.append({"cls": e["cls"], "new_id": e["new_id"], "tok_index": e["tok_index"], "text": e["text"]})
    return out


def first_emission_precision(per_answer):
    """(i) of D21 (P5'): share of answers with >= 1 classified emission whose FIRST merged emission matches M0's text.
    Returns {'n_answers_with_emission', 'first_correct', 'first_spurious', 'first_emission_precision', 'per_token_first_spurious'}."""
    fe = first_emissions(per_answer)
    n = len(fe)
    c = sum(1 for e in fe if e["cls"] == "correct")
    per = {}
    for e in fe:
        if e["cls"] == "spurious":
            per[str(e["new_id"])] = per.get(str(e["new_id"]), 0) + 1
    return {"n_answers_with_emission": n, "first_correct": c, "first_spurious": n - c, "first_emission_precision": (c / n) if n else None, "per_token_first_spurious": per}


def offline_false_emission(gate_json, tokens_sha256=None, rows_sha256=None):
    """(ii) of D21 (P5'): the teacher-forced false-emission rate of the arm's output rows, precomputed on greedy SELECT
    texts by the offline output gate (src/gates/output_gate.py -> runs/p5/output_gate.json): per token the HOLD false
    positives / HOLD negatives (positions where the base argmax is t1 and the text does NOT continue with the sequence),
    overall = sum FP / sum negatives. `gate_json` may be a gate result file or a run directory containing one; the
    tokens/rows sha256 are checked against the file when given (the gate must describe the exported patch)."""
    p = Path(gate_json)
    if p.is_dir():
        cand = sorted(p.glob("*output_gate*.json"))
        if not cand:
            return {"error": f"no output gate file in {p}"}
        p = cand[0]
    g = json.loads(p.read_text())
    per_tok = g.get("per_token") or g.get("tokens") or {}
    if isinstance(per_tok, list):
        per_tok = {str(t.get("new_id")): t for t in per_tok}
    fp = neg = 0
    per = {}
    for a, t in per_tok.items():
        h = t.get("hold") or t.get("HOLD") or {}
        if h.get("n_neg") is None:
            continue
        fp += int(h.get("fp", 0) or 0)
        neg += int(h.get("n_neg", 0) or 0)
        per[str(a)] = {"fp": int(h.get("fp", 0) or 0), "n_neg": int(h.get("n_neg", 0) or 0), "rate": (h["fp"] / h["n_neg"]) if h.get("n_neg") else None}
    res = {"file": str(p), "tokens_sha256": g.get("tokens_sha256"), "rows_sha256": g.get("rows_sha256"), "split": g.get("eval_split", "HOLD"),
           "false_positives": fp, "negatives": neg, "false_emission_rate": (fp / neg) if neg else None, "per_token": per}
    if tokens_sha256 is not None and g.get("tokens_sha256") not in (None, tokens_sha256):
        res["error"] = f"gate file describes tokens sha256 {g.get('tokens_sha256')}, the run uses {tokens_sha256}"
    return res


def summarize(per_answer, patch, toktext=None):
    """per_answer: list of {'broken': bool, 'passes': bool, 'emissions': [...]} -> per-token and overall counts.
    Overall keys: correct / spurious / after (all emissions), first-emission precision (D21 P5' (i)), and the LEGACY
    false_emission_rate = spurious / all classified emissions (the P4' 'spurious_rate_of_emitted' denominator; kept for
    comparability, no longer a promotion criterion)."""
    per = {}

    def tok(nid):
        if nid not in per:
            per[nid] = {"correct": 0, "spurious": 0, "after": 0, "correct_broken": 0, "correct_passing": 0, "spurious_broken": 0, "spurious_passing": 0}
        return per[nid]
    tot = {"correct": 0, "spurious": 0, "after": 0, "answers_with_spurious": 0, "answers_with_correct_broken": 0}
    for a in per_answer:
        has_sp = False
        for e in a["emissions"]:
            p = tok(e["new_id"]); p[e["cls"]] += 1; tot[e["cls"]] += 1
            if e["cls"] == "spurious":
                has_sp = True
                p["spurious_broken" if a["broken"] else "spurious_passing"] += 1
            if e["cls"] == "correct" and a["broken"]:
                p["correct_broken"] += 1
            if e["cls"] == "correct" and a["passes"]:
                p["correct_passing"] += 1
        tot["answers_with_spurious"] += has_sp
    for nid, p in per.items():
        p["text"] = (toktext or {}).get(nid)
        p["emissions"] = p["correct"] + p["spurious"] + p["after"]
        p["false_emission_rate"] = p["spurious"] / p["emissions"] if p["emissions"] else None
        p["harm_rate_correct"] = p["correct_broken"] / p["correct"] if p["correct"] else None
    tot["emissions"] = tot["correct"] + tot["spurious"] + tot["after"]
    tot["false_emission_rate"] = tot["spurious"] / tot["emissions"] if tot["emissions"] else None
    tot["first_emission"] = first_emission_precision(per_answer)  # D21 (i)
    for e in first_emissions(per_answer):
        if e["cls"] == "spurious":
            tok(e["new_id"]).setdefault("first_spurious", 0)
            tok(e["new_id"])["first_spurious"] += 1
    return per, tot
