"""Free-running emission classification against M0's text (user request 2026-11-29).

For every emission of a merged token in an arm's answer, compare with M0's text at the same position (same prefix):
  (a) correct   : M0's text continues with exactly this sequence here  -> a later divergence is an INPUT-role failure
  (b) spurious  : M0's text does not continue with this sequence here -> OUTPUT-role free-running false positive
  (after)       : the emission lies after the first divergence (no common prefix) -> not classified
Emission positions come from the recorded generated IDs (`gen_ids`, exact) or, for older runs, from re-tokenising the
arm's text with the patched tokenizer (approximate: BPE context effects).
"""
from __future__ import annotations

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


def summarize(per_answer, patch, toktext=None):
    """per_answer: list of {'broken': bool, 'passes': bool, 'emissions': [...]} -> per-token and overall counts."""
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
    return per, tot
