"""Loop detector for thinking-model answers (P7', D42 in SPEC §8 amendment 2026-12-11).

An answer is *in a loop* from position `onset` on when a sliding window of W = 1,024 generated tokens (stride 1, on the
generated ids, EOS excluded) has an **8-gram repetition share > 0.5**: the share of window positions that are covered by
an 8-gram occurring at least twice INSIDE the window. `onset` = start of the first such window. The *loop share* of an
answer = (generated tokens from the onset to the end) / generated tokens. Labels: `loop` (loop share >= 0.25),
`borderline` (> 0), `clean` (0). An answer shorter than W + 7 tokens cannot loop under this definition (labelled from
the last window that fits, i.e. none -> `clean`); an answer whose loop starts inside the last window is detected at the
earliest window start that reaches the share.

The repetition share is computed for every window in O(n) with a rolling count of 8-gram multiplicities and a
rolling "covered positions" count (a position is covered when its 8-gram occurs >= 2x in the window).

CLI:
  python src/eval/loops.py --run-id <run> [--run-id ...] [--json out.json]   per-answer labels + summary for SGLang runs
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WINDOW = 1_024
N = 8
THRESH = 0.5
T3_EOS_ID = 124_900
LOOP_LABEL_SHARE = 0.25


def ngram_repetition_profile(ids: list[int], w: int = WINDOW, n: int = N) -> list[float]:
    """rep[i] = 8-gram repetition share of the window ids[i : i + w] (i = 0 .. len(ids) - w), O(len(ids)).

    A position p in the window is covered iff the n-gram starting at p occurs at least twice in the window.
    share = covered positions / (w - n + 1)."""
    L = len(ids)
    if L < w:
        return []
    nw = w - n + 1  # number of n-gram start positions in a window
    # hash the n-grams once (tuple hashing is O(n) per step otherwise); python ints are exact
    keys = [hash(tuple(ids[i : i + n])) for i in range(L - n + 1)]
    from collections import Counter

    cnt = Counter(keys[:nw])
    cov = sum(c for c in cnt.values() if c >= 2)  # covered start positions (each occurrence counts)
    rep = [cov / nw]
    for i in range(1, L - w + 1):
        # window i covers n-gram starts [i, i + nw)
        out_k, in_k = keys[i - 1], keys[i + nw - 1]
        c = cnt[out_k]
        if c == 2:
            cov -= 2  # both occurrences become uncovered
        elif c >= 3:
            cov -= 1
        if c == 1:
            del cnt[out_k]
        else:
            cnt[out_k] = c - 1
        c = cnt.get(in_k, 0)
        if c == 1:
            cov += 2
        elif c >= 2:
            cov += 1
        cnt[in_k] = c + 1
        rep.append(cov / nw)
    return rep


def analyse_ids(ids: list[int], w: int = WINDOW, n: int = N, thresh: float = THRESH, eos_id: int | None = T3_EOS_ID) -> dict:
    """Per-answer loop statistics of generated ids (the trailing EOS is dropped when present)."""
    g = [int(t) for t in ids]
    if eos_id is not None and g and g[-1] == eos_id:
        g = g[:-1]
    rep = ngram_repetition_profile(g, w, n)
    onset = next((i for i, r in enumerate(rep) if r > thresh), None)
    n_gen = len(g)
    share = ((n_gen - onset) / n_gen) if (onset is not None and n_gen) else 0.0
    if share >= LOOP_LABEL_SHARE:
        label = "loop"
    elif share > 0:
        label = "borderline"
    else:
        label = "clean"
    return {"n_gen": n_gen, "onset": onset, "loop_share": share, "label": label,
            "max_rep": max(rep) if rep else 0.0, "rep_end": rep[-1] if rep else None,
            "n_windows": len(rep), "n_looping_windows": sum(1 for r in enumerate(rep) if r[1] > thresh) if rep else 0}


def loop_period(ids: list[int], onset: int, n: int = N) -> int | None:
    """Median period (tokens) of the repeating unit after the onset: for n-grams that occur >= 2x in the loop segment,
    the median distance between consecutive occurrences. Whole-step / line / block loops differ by this scale."""
    seg = [int(t) for t in ids][onset:]
    if len(seg) < 2 * n:
        return None
    from collections import defaultdict

    pos = defaultdict(list)
    for i in range(len(seg) - n + 1):
        pos[hash(tuple(seg[i : i + n]))].append(i)
    gaps = [b - a for ps in pos.values() if len(ps) >= 2 for a, b in zip(ps, ps[1:])]
    return int(statistics.median(gaps)) if gaps else None


def unit_kind(period: int | None) -> str:
    if period is None:
        return "n/a"
    if period <= 2:
        return "token-pair"
    if period <= 16:
        return "phrase"
    if period <= 120:
        return "line"
    if period <= 1_000:
        return "step/paragraph"
    return "block"


def analyse_run(run_dir: Path) -> dict:
    """Per-answer labels and the summary of one SGLang run directory (outputs.jsonl)."""
    rows = [json.loads(l) for l in (run_dir / "outputs.jsonl").read_text().splitlines() if l.strip()]
    per = []
    for r in rows:
        g = r.get("gen_ids")
        if g is None:  # older runs without stored ids: re-encode the text (canonical BPE)
            from src.model.base import t3_model_dir

            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(t3_model_dir())
            g = tok.encode(r["text"], add_special_tokens=False)
        a = analyse_ids(g)
        per.append({"question_id": r["question_id"], "finish": r["finish"], "truncated": r["truncated"], "out_tokens": r["out_tokens"], **a,
                    "nfe_tgt": (r.get("nfe") or {}).get("nfe_tgt"), "period": loop_period(g, a["onset"]) if a["onset"] is not None else None})
    return {"run": run_dir.name, "n": len(per), "per_answer": per, "summary": summarize(per)}


def summarize(per: list[dict]) -> dict:
    n = len(per)
    toks = sum(p["n_gen"] for p in per)
    after = sum(int(p["loop_share"] * p["n_gen"]) for p in per)
    loopers = [p for p in per if p["label"] == "loop"]
    onsets = sorted(p["onset"] for p in loopers if p["onset"] is not None)
    q = lambda xs, f: (xs[min(len(xs) - 1, int(f * len(xs)))] if xs else None)  # noqa: E731
    kinds = {}
    for p in loopers:
        k = unit_kind(p.get("period"))
        kinds[k] = kinds.get(k, 0) + 1
    return {
        "n": n, "tokens": toks, "loop_tokens_after_onset": after, "loop_token_share": after / toks if toks else None,
        "n_loop": len(loopers), "n_borderline": sum(p["label"] == "borderline" for p in per), "n_clean": sum(p["label"] == "clean" for p in per),
        "looper_share": len(loopers) / n if n else None,
        "onset_median": statistics.median(onsets) if onsets else None, "onset_p90": q(onsets, 0.9), "onset_p10": q(onsets, 0.1), "onset_max": max(onsets) if onsets else None,
        "loop_share_of_loopers_mean": statistics.mean(p["loop_share"] for p in loopers) if loopers else None,
        "loop_unit_kinds": kinds,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", action="append", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = {}
    for rid in args.run_id:
        res = analyse_run(ROOT / "runs" / rid)
        out[rid] = res
        print(rid, json.dumps(res["summary"]))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
