"""P5b' step 3 — D37 oracle NFE replay (SPEC §8 amendment 2026-12-01 (b)). CPU only.

  .venv/bin/python src/gates/oracle_rounds.py --trace runs/p5b_roundtrace/rounds.jsonl --out runs/p5b/oracle [--greedy-m 64,256,1217]

Model (upper bound): rejection points stay at the same text positions; the drafter is as good in merged units. A RUN = the
tokens between two consecutive rejections (a round that committed fewer tokens than its verify length allowed) or the request end;
cap-hit rounds continue the run. rounds(run, B) = ceil(len_merged(run) / B); a merged token that straddles a run end belongs to
the run of its first constituent. References: rounds_base(B) = sum ceil(len_orig(run) / B) (B = block max reproduces the
observed round count up to end-of-request rounds; B = 1 = tokens). Saving(B) = 1 - rounds_merged(B) / rounds_base(B).
Sets: X2 TS3-64/256/1217/2982, the 165 output-kept, the Step 1 survivors, the Step 4 sets; plus a rounds-aware greedy selection
(rank by rounds saved at B = 9 on the traced HOLD texts, iterative, overlap-aware: take the best, mark its matches consumed,
recount — lazy evaluation of the marginal gains), ceilings at m = 64 / 256 / 1217.
Per-doc raw results are written before the summary (runs/p5b/oracle/per_doc.jsonl, oracle.json).
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.tok.patch import TokenPatch  # noqa: E402

V = 128_000
KMAX = 4


# ---------------------------------------------------------------------------------------------- trace
def load_trace(path: Path) -> list[dict]:
    docs = []
    for l in path.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        rounds = [int(c) for c in r["rounds"]]
        scd = r.get("sched_correct_drafts") or []
        svl = r.get("sched_verify_len") or []
        sct = r.get("sched_cap_trim") or []
        if len(scd) == len(rounds) and len(svl) == len(rounds):
            # rejection = fewer correct drafts than the verify row allowed (not a cap trim); the last round ends the request anyway
            rej = [int(c) < int(v) - 1 for c, v, t in zip(scd, svl, sct)] if all(int(t) == 0 for t in sct) else [int(c) + int(t) < int(v) - 1 for c, v, t in zip(scd, svl, sct)]
        else:
            cap = max(rounds) if rounds else 1
            rej = [c < cap for c in rounds]
        rej[-1] = True  # request end
        docs.append({"qid": r["question_id"], "gen": np.asarray(r["gen_ids"], dtype=np.int64), "rounds": rounds, "rejection": rej, "finish": r["finish"], "spec_verify_ct": r.get("spec_verify_ct")})
    return docs


def run_bounds(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """(run_end positions in ORIGINAL coordinates (exclusive), run lengths in original tokens)."""
    ends = np.cumsum(d["rounds"])
    sel = np.asarray(d["rejection"], dtype=bool)
    b = ends[sel]
    if len(b) == 0 or b[-1] != len(d["gen"]):
        b = np.append(b, len(d["gen"]))
    starts = np.concatenate([[0], b[:-1]])
    return b, b - starts


# ---------------------------------------------------------------------------------------------- merges
def seq_keys(seqs: dict[int, tuple]) -> dict:
    by_k = {}
    for a, s in seqs.items():
        by_k.setdefault(len(s), {})[tuple(int(t) for t in s)] = a
    return by_k


def spans_in_doc(gen: np.ndarray, by_k: dict) -> list[tuple[int, int, int]]:
    """non-overlapping left-to-right longest-match merges of the sequences in by_k: (start, k, id)."""
    n = len(gen)
    pairs = gen[:-1] * V + gen[1:]
    pset = np.asarray(sorted({s[0] * V + s[1] for kk in by_k for s in by_k[kk]}), dtype=np.int64)
    xs = np.nonzero(np.isin(pairs, pset))[0]
    out, nxt = [], 0
    g = gen.tolist()
    for x in xs.tolist():
        if x < nxt:
            continue
        for k in (4, 3, 2):
            if k in by_k and x + k <= n and tuple(g[x:x + k]) in by_k[k]:
                out.append((x, k, by_k[k][tuple(g[x:x + k])])); nxt = x + k
                break
    return out


def occ_single(gen: np.ndarray, seq: tuple) -> np.ndarray:
    """starts of the non-overlapping occurrences of ONE sequence (self-overlap resolved left-to-right)."""
    n, k = len(gen), len(seq)
    if n < k:
        return np.zeros(0, dtype=np.int64)
    m = np.ones(n - k + 1, dtype=bool)
    for j, t in enumerate(seq):
        m &= gen[j:n - k + 1 + j] == t
    xs = np.nonzero(m)[0]
    if len(xs) > 1 and k > 1:
        keep, last = [], -10**9
        for x in xs.tolist():
            if x >= last + k:
                keep.append(x); last = x
        xs = np.asarray(keep, dtype=np.int64)
    return xs


# ---------------------------------------------------------------------------------------------- replay
def merged_lengths(spans_starts: np.ndarray, spans_k: np.ndarray, bounds: np.ndarray, n_orig: int) -> np.ndarray:
    """merged length of every run [b_{i-1}, b_i) (bounds = exclusive run ends, original coordinates): merged tokens are counted by
    their START position — single tokens not covered by a span, and spans. spans must be sorted and non-overlapping."""
    bounds = np.asarray(bounds, dtype=np.int64)
    if len(spans_starts) == 0:
        return np.diff(np.concatenate([[0], bounds]))
    starts = np.asarray(spans_starts, dtype=np.int64); ks = np.asarray(spans_k, dtype=np.int64)
    cum_k = np.concatenate([[0], np.cumsum(ks)])
    n_full = np.searchsorted(starts + ks, bounds, side="right")     # spans entirely before b (start + k <= b)
    n_before = np.searchsorted(starts, bounds, side="left")          # spans starting before b
    covered = cum_k[n_full].copy()                                      # original positions < b covered by full spans
    part = n_before > n_full                                            # at most one partial span (start < b < start + k)
    if part.any():
        j = np.maximum(n_before - 1, 0)
        covered[part] += (bounds[part] - starts[j[part]])
    merged_before = (bounds - covered) + n_before                      # singles + spans
    return np.diff(np.concatenate([[0], merged_before]))


def replay(doc_structs: list[dict], spans_of: dict, Bs: list[int]) -> dict:
    """spans_of: qid -> (starts, ks). Returns per-B base/merged rounds and token counts."""
    out = {"rounds_observed": 0, "tokens_orig": 0, "tokens_merged": 0, "runs": 0, "base": {B: 0 for B in Bs}, "merged": {B: 0 for B in Bs}}
    for ds in doc_structs:
        q = ds["qid"]
        starts, ks = spans_of.get(q, (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
        lo = ds["len_orig"]
        lm = merged_lengths(starts, ks, ds["bounds"], ds["n"])
        out["rounds_observed"] += len(ds["rounds"]); out["runs"] += len(lo)
        out["tokens_orig"] += ds["n"]; out["tokens_merged"] += int(lm.sum())  # every merged token belongs to exactly one run
        for B in Bs:
            out["base"][B] += int(np.ceil(lo / B).sum()); out["merged"][B] += int(np.ceil(lm / B).sum())
    return out


def prepare(docs: list[dict]) -> list[dict]:
    st = []
    for d in docs:
        b, lo = run_bounds(d)
        st.append({"qid": d["qid"], "rounds": d["rounds"], "bounds": b, "len_orig": lo, "n": len(d["gen"]), "gen": d["gen"], "finish": d["finish"]})
    return st


def summarise(rep: dict, Bs: list[int], n_docs: int, cap: int | None) -> dict:
    res = {"n_docs": n_docs, "rounds_observed": rep["rounds_observed"], "tokens_orig": rep["tokens_orig"], "tokens_merged": rep["tokens_merged"], "token_saving": 1 - rep["tokens_merged"] / max(rep["tokens_orig"], 1), "runs": rep["runs"]}
    res["by_B"] = {}
    for B in Bs:
        rb, rm = rep["base"][B], rep["merged"][B]
        res["by_B"][str(B)] = {"rounds_base": rb, "rounds_merged": rm, "saving": (1 - rm / rb) if rb else None, "base_minus_observed": rb - rep["rounds_observed"]}
    res["note"] = f"rounds_base(B) = sum ceil(len_orig/B) over rejection-delimited runs; at the engine cap ({cap}) it differs from the observed round count only by the final rounds the EOS / length cap cut short"
    return res


# ---------------------------------------------------------------------------------------------- greedy selection
def greedy_rounds(docs_st: list[dict], cands: dict[int, tuple], B: int, sizes: list[int], log) -> list[dict]:
    """iterative overlap-aware greedy on rounds saved at B: take the candidate with the largest marginal saving, mark its greedy
    matches consumed (spans of the selected set block later overlaps), recount — lazy evaluation of the marginal gains."""
    occ = {a: {ds["qid"]: occ_single(ds["gen"], s) for ds in docs_st} for a, s in cands.items()}  # a -> qid -> starts (self-non-overlapping)
    sel_sorted = {ds["qid"]: (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)) for ds in docs_st}   # selected spans per doc: sorted (starts, ks)
    def spans_with(a: int | None):
        """selected spans (+ the non-overlapping occurrences of a, excluding self-overlap and overlap with the selection) per doc,
        vectorised: an occurrence at x of length k is free iff no selected span starts in [x - k + 1, x + k - 1] and x is >= the previous
        kept occurrence + k (occ_single is already self-non-overlapping, so only the selected spans and the candidates own earlier
        occurrences matter; the latter are handled by the running 'last end')."""
        out = {}
        for ds in docs_st:
            q = ds["qid"]; ss = sel_sorted[q]
            if a is not None and len(occ[a][q]):
                k_ = len(cands[a]); xs = occ[a][q]
                if len(ss[0]):
                    # overlap with a selected span: span start in [x - k + 1, x + k - 1] and span end >= x  (spans are short: check the window)
                    lo = np.searchsorted(ss[0], xs - k_ + 1, side="left"); hi = np.searchsorted(ss[0], xs + k_ - 1, side="right")
                    blocked = np.zeros(len(xs), dtype=bool)
                    for i_ in range(len(xs)):
                        if hi[i_] > lo[i_] and np.any(ss[0][lo[i_]:hi[i_]] + ss[1][lo[i_]:hi[i_]] > xs[i_]):
                            blocked[i_] = True
                    xs = xs[~blocked]
                if len(xs):  # self-overlap among the kept occurrences (left-to-right)
                    keep = np.ones(len(xs), dtype=bool); last = -10**9
                    for i_, x in enumerate(xs.tolist()):
                        if x < last + k_:
                            keep[i_] = False
                        else:
                            last = x
                    xs = xs[keep]
                if len(xs):
                    add = (xs, np.full(len(xs), k_, dtype=np.int64))
                    st_ = np.concatenate([ss[0], add[0]]); kk_ = np.concatenate([ss[1], add[1]])
                    o = np.argsort(st_, kind="stable"); ss = (st_[o], kk_[o])
            out[q] = (ss[0], ss[1])
        return out
    def merged_rounds(spans_of):
        tot = 0
        for ds in docs_st:
            s_, k_ = spans_of[ds["qid"]]
            lm = merged_lengths(s_, k_, ds["bounds"], ds["n"])
            tot += int(np.ceil(lm / B).sum())
        return tot
    t0 = time.time()
    base_rounds = merged_rounds(spans_with(None))
    heap = []
    for i, a in enumerate(cands):
        g = base_rounds - merged_rounds(spans_with(a))
        heapq.heappush(heap, (-g, i, a))
    log(f"initial marginal gains for {len(cands)} candidates in {time.time() - t0:.0f}s")
    chosen, cur = [], base_rounds
    results = []
    sizes = sorted(sizes)
    n_eval = len(cands)
    while heap and len(chosen) < sizes[-1]:
        negg, i, a = heapq.heappop(heap)
        g = cur - merged_rounds(spans_with(a)); n_eval += 1
        if heap and g < -heap[0][0] - 1e-12:  # stale: another candidate's stored gain now exceeds this one's true gain
            heapq.heappush(heap, (-g, i, a)); continue
        if g <= 0:
            break
        chosen.append({"new_id": a, "seq": list(cands[a]), "marginal_rounds_saved": g})
        cur -= g
        sp_a = spans_with(a)
        for ds in docs_st:
            sel_sorted[ds["qid"]] = sp_a[ds["qid"]]
        if len(chosen) in sizes:
            sp = spans_with(None)
            rep = replay(docs_st, sp, [B])
            results.append({"m": len(chosen), "rounds_base": rep["base"][B], "rounds_merged": rep["merged"][B], "saving": 1 - rep["merged"][B] / rep["base"][B], "tokens_merged": rep["tokens_merged"], "token_saving": 1 - rep["tokens_merged"] / rep["tokens_orig"], "ids": [c["new_id"] for c in chosen]})
            log(f"greedy m={len(chosen)}: saving at B={B} {results[-1]['saving']:.4f} (tokens {results[-1]['token_saving']:.4f}), evals {n_eval}, {time.time() - t0:.0f}s")
    return results


# ---------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="runs/p5b_roundtrace/rounds.jsonl")
    ap.add_argument("--tokens", default="runs/p3/TS3-2982/tokens.json")
    ap.add_argument("--kept-rows", default="runs/p5/output_gate/rows_U_kept.npz")
    ap.add_argument("--sets", default="", help="name=path(.json tokens | .npz rows | .txt ids) comma list of extra sets")
    ap.add_argument("--greedy-m", default="64,256,1217")
    ap.add_argument("--B", default="9,10,4,2,1")
    ap.add_argument("--out", default="runs/p5b/oracle")
    ap.add_argument("--no-greedy", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(m, flush=True)  # noqa: E731
    docs = load_trace(ROOT / args.trace)
    docs_st = prepare(docs)
    Bs = [int(b) for b in args.B.split(",")]
    rt = json.loads((ROOT / args.trace).parent.joinpath("round_trace.json").read_text()) if (ROOT / args.trace).parent.joinpath("round_trace.json").exists() else {}
    cap = rt.get("block_max_observed")
    full = TokenPatch.load(ROOT / args.tokens)
    seqs_all = {a: tuple(full.seq_of[a]) for a in sorted(full.seq_of)}
    sets: dict[str, dict[int, tuple]] = {}
    for m in (64, 256, 1217, 2982):
        p = ROOT / f"runs/p3/TS3-{m}/tokens.json"
        if p.exists():
            tp = TokenPatch.load(p); sets[f"TS3-{m}"] = {a: tuple(tp.seq_of[a]) for a in sorted(tp.seq_of)}
    if (ROOT / args.kept_rows).exists():
        ids = [int(a) for a in np.load(ROOT / args.kept_rows)["ids"]]
        sets["output_kept_165"] = {a: seqs_all[a] for a in ids}
    for spec in [s for s in args.sets.split(",") if s]:
        name, path = spec.split("=", 1)
        p = ROOT / path
        if p.suffix == ".npz":
            ids = [int(a) for a in np.load(p)["ids"]]
        elif p.suffix == ".json":
            txt = p.read_text()
            ids = sorted(int(a) for a in TokenPatch.load(p).seq_of) if '"tokens"' in txt else [int(x) for x in json.loads(txt)]  # TokenPatch file or a bare id list
        else:
            ids = [int(x) for x in p.read_text().split()]
        sets[name] = {a: seqs_all[a] for a in ids}
    results, per_doc_rows = {}, []
    for name, seqs in sets.items():
        by_k = seq_keys(seqs)
        spans_of = {}
        for ds in docs_st:
            sp = spans_in_doc(ds["gen"], by_k)
            spans_of[ds["qid"]] = (np.asarray([s[0] for s in sp], dtype=np.int64), np.asarray([s[1] for s in sp], dtype=np.int64))
            per_doc_rows.append({"set": name, "qid": ds["qid"], "n_orig": ds["n"], "rounds_observed": len(ds["rounds"]), "n_merged_tokens": len(sp), "spans": sp})
        rep = replay(docs_st, spans_of, Bs)
        results[name] = summarise(rep, Bs, len(docs_st), cap) | {"n_tokens": len(seqs)}
        log(f"{name}: {json.dumps({k: v for k, v in results[name].items() if k != 'by_B'})} saving by B: {json.dumps({b: round(results[name]['by_B'][b]['saving'], 4) if results[name]['by_B'][b]['saving'] is not None else None for b in results[name]['by_B']})}")
    with (out / "per_doc.jsonl").open("w") as f:  # raw before summary
        for r in per_doc_rows:
            f.write(json.dumps(r) + "\n")
    greedy = None
    if not args.no_greedy:
        sizes = [int(m) for m in args.greedy_m.split(",")]
        greedy = greedy_rounds(docs_st, seqs_all, 9, sizes, log)
        (out / "greedy_rounds_aware.json").write_text(json.dumps(greedy, indent=1, ensure_ascii=False))
    summary = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "trace": args.trace, "n_docs": len(docs_st), "block_max_observed": cap, "Bs": Bs,
               "totals": {"rounds_observed": sum(len(ds["rounds"]) for ds in docs_st), "tokens_orig": sum(ds["n"] for ds in docs_st), "runs": sum(len(ds["len_orig"]) for ds in docs_st), "finish_eos": sum(1 for ds in docs_st if ds["finish"] == "eos")},
               "model": "rejection points fixed in text coordinates; drafter perfect in merged units; rounds(run) = ceil(len_merged(run)/B); a merged token straddling a run end belongs to the run of its first constituent",
               "sets": results, "greedy_rounds_aware_B9": greedy, "elapsed_s": round(time.time() - t0, 1)}
    (out / "oracle.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    log(f"wrote {out / 'oracle.json'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
