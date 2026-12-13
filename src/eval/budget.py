"""P8' Step 0 (P67): the thinking-budget driver of D15 as a module that can be unit-tested without a server.

  python src/eval/sglang_run.py ... --budget B [--continuation-tokens 4096] [--budget-mode batched|serial] [--chunk 32]

Phase 1: every request runs with max_new_tokens = B. A request that stopped at the cap without '</think>' is *forced*:
the closing tag `\\n</think>\\n\\n` is appended to its prompt and it continues for <= continuation_tokens (phase 2).
Target forwards of a forced request = spec_verify_ct(phase 1) + spec_verify_ct(phase 2); the continuation prefill is one
extra forward per forced request, reported separately (D15).

What P67 fixed (the P1'/P7' driver posted every request of both phases one at a time and rebuilt the response of a
forced request from `text` + a hand-made meta_info):
  * throughput: both phases are now sent in chunks of `--chunk` requests per server call (`batched`, the default);
    `serial` keeps the old one-request-per-call behaviour as the control for P58 (batch-composition noise);
  * cross-check: the merged response of a forced request carries the concatenated output ids of both phases, so the D28
    check (completion_tokens == len(output_ids) [+ 1 at EOS]) is ids-based for budget runs too (the text of a forced
    request contains the injected closing tag, which the engine never committed and which is NOT in gen_ids);
  * per-phase accounting: spec_verify_ct / completion_tokens / correct+proposed drafts are summed per phase and the
    engine's own per-round record (`spec_correct_drafts_histogram`) must sum to spec_verify_ct of each phase
    (checked on 876 raw responses of six P7' runs: exact for 100 % of them, retracted or not).
Nothing else changes: the continuation prompt is still built from the re-encoded phase-1 text (as in every A1b number
of REPORT §14 / §18), the same closing tag, the same continuation cap.
"""
from __future__ import annotations

import time

THINK_END = "</think>"
CLOSE_TEXT = "\n" + THINK_END + "\n\n"
MODES = ("batched", "serial")


def close_ids_of(encode) -> list[int]:
    return list(encode(CLOSE_TEXT))


def is_forced(text1: str, finish_type: str) -> bool:
    """D15: the cap was hit and the thinking block is still open."""
    return (THINK_END not in text1) and finish_type == "length"


def phase_record(mi: dict, phase: str) -> dict:
    rec = {"phase": phase, "completion_tokens": int(mi["completion_tokens"]), "spec_verify_ct": mi.get("spec_verify_ct"), "finish": mi["finish_reason"]["type"],
           "num_retractions": int(mi.get("num_retractions") or 0)}
    for k in ("spec_num_correct_drafts", "spec_num_proposed_drafts"):
        if mi.get(k) is not None:
            rec[k] = mi[k]
    hist = mi.get("spec_correct_drafts_histogram")
    if hist is not None:  # the engine's per-round record: one entry per accepted-draft count (0..block-1)
        rec["verify_hist_sum"] = int(sum(hist))
        rec["verify_hist_ok"] = int(sum(hist)) == int(mi.get("spec_verify_ct") or 0)
    return rec


def merge_forced(r1: dict, r2: dict, n_close: int) -> dict:
    """Merged response of a forced request: text = phase-1 text + closing tag + phase-2 text; output_ids = the ids the
    engine committed in both phases (the injected closing tag is prompt of phase 2, not a committed token)."""
    mi1, mi2 = r1["meta_info"], r2["meta_info"]
    ids1, ids2 = list(r1.get("output_ids") or []), list(r2.get("output_ids") or [])
    p1, p2 = phase_record(mi1, "think"), phase_record(mi2, "continuation")
    p2["continuation_prefill_tokens"] = int(mi2["prompt_tokens"]); p2["continuation_prefill_forwards"] = 1; p2["injected_close_tokens"] = int(n_close)
    mi = {"completion_tokens": p1["completion_tokens"] + p2["completion_tokens"], "prompt_tokens": mi1["prompt_tokens"], "finish_reason": mi2["finish_reason"],
          "spec_verify_ct": (p1["spec_verify_ct"] or 0) + (p2["spec_verify_ct"] or 0), "num_retractions": p1["num_retractions"] + p2["num_retractions"],
          "spec_accept_rate": None, "reasoning_tokens": None, "e2e_latency": (mi1.get("e2e_latency") or 0) + (mi2.get("e2e_latency") or 0), "_phases": [p1, p2]}
    for k in ("spec_num_correct_drafts", "spec_num_proposed_drafts"):
        if (k in p1) and (k in p2):
            mi[k] = p1[k] + p2[k]
    r = {"text": r1["text"] + CLOSE_TEXT + r2["text"], "meta_info": mi}
    if ids1 or ids2:
        r["output_ids"] = ids1 + ids2
    return r


def tag_unforced(r1: dict) -> dict:
    return {**r1, "meta_info": {**r1["meta_info"], "_phases": [phase_record(r1["meta_info"], "think")]}}


def run_budget(prompts: list[dict], generate, encode, *, budget: int, cont_tokens: int, sp: dict, chunk: int = 32, mode: str = "batched",
               n: int = 1, say=None, clock=time.time) -> dict:
    """prompts: [{question_id, prompt_token_ids}]; generate(payload) -> response dict (serial) or list of them (batched);
    encode(text) -> ids without special tokens. Returns {"recs": [(prompt, response, None)...], "n_forced": int, "stats": {...}}
    with recs in prompt order (n samples per prompt, consecutive)."""
    assert mode in MODES, mode
    assert budget > 0 and cont_tokens > 0
    say = say or (lambda *_: None)
    close_ids = close_ids_of(encode)
    flat = [p for p in prompts for _ in range(n)]
    step = 1 if mode == "serial" else (chunk or len(flat))
    recs, n_forced = [], 0
    stats = {"calls_phase1": 0, "calls_phase2": 0, "requests_phase2": 0, "phase_time_s": [0.0, 0.0]}
    for c0 in range(0, len(flat), step):
        part = flat[c0 : c0 + step]
        t = clock(); t_chunk = t
        if mode == "serial":
            out = [generate({"input_ids": p["prompt_token_ids"], "sampling_params": {**sp, "max_new_tokens": budget}}) for p in part]
            stats["calls_phase1"] += len(part)
        else:
            out = generate({"input_ids": [p["prompt_token_ids"] for p in part], "sampling_params": [{**sp, "max_new_tokens": budget} for _ in part]})
            out = out if isinstance(out, list) else [out]
            stats["calls_phase1"] += 1
        stats["phase_time_s"][0] += clock() - t
        assert len(out) == len(part), (len(out), len(part))
        forced_idx = [j for j, r in enumerate(out) if is_forced(r["text"], r["meta_info"]["finish_reason"]["type"])]
        outs2: list = []
        if forced_idx:
            t = clock()
            cps = [part[j]["prompt_token_ids"] + list(encode(out[j]["text"])) + close_ids for j in forced_idx]
            if mode == "serial":
                outs2 = [generate({"input_ids": cp, "sampling_params": {**sp, "max_new_tokens": cont_tokens}}) for cp in cps]
                stats["calls_phase2"] += len(cps)
            else:
                outs2 = generate({"input_ids": cps, "sampling_params": [{**sp, "max_new_tokens": cont_tokens} for _ in cps]})
                outs2 = outs2 if isinstance(outs2, list) else [outs2]
                stats["calls_phase2"] += 1
            stats["phase_time_s"][1] += clock() - t
            assert len(outs2) == len(cps), (len(outs2), len(cps))
            stats["requests_phase2"] += len(cps)
        n_forced += len(forced_idx)
        k = 0
        for j, r in enumerate(out):
            if k < len(forced_idx) and forced_idx[k] == j:
                recs.append((part[j], merge_forced(r, outs2[k], len(close_ids)), None)); k += 1
            else:
                recs.append((part[j], tag_unforced(r), None))
        say(f"{min(c0 + step, len(flat))}/{len(flat)} requests ({mode}, chunk {step}) in {clock() - t_chunk:.0f} s (phase 1 {stats['phase_time_s'][0]:.0f} s, phase 2 {stats['phase_time_s'][1]:.0f} s cumulative); forced so far: {n_forced}")
    return {"recs": recs, "n_forced": n_forced, "stats": stats}


def budget_cross_check(row: dict) -> dict:
    """Ids-based check of one budget row (D28): completion_tokens == len(gen_ids) [+ 1 at EOS per phase], and per phase the
    engine's round record sums to its verify count. `row` is an outputs.jsonl row of sglang_run.py."""
    phases = row["nfe"].get("phases") or []
    n_g = len(row["gen_ids"]) if row.get("gen_ids") is not None else None
    eos = sum(1 for p in phases if p["finish"] == "stop")
    diff = (row["out_tokens"] - n_g) if n_g is not None else None
    hist_ok = all(p.get("verify_hist_ok", True) for p in phases)
    return {"len_gen_ids": n_g, "completion_tokens": row["out_tokens"], "completion_minus_gen_ids": diff, "eos_phases": eos,
            "ids_ok": (diff is not None) and (0 <= diff <= eos), "hist_ok": hist_ok, "verify_le_committed": all((p["spec_verify_ct"] is None) or (p["spec_verify_ct"] <= p["completion_tokens"]) for p in phases)}
