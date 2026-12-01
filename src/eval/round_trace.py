"""P5b' step 2 — D36 round trace under DSpark (SPEC §8 amendment 2026-12-01 (b)).

  .venv/bin/python src/eval/round_trace.py run     --run-id p5b_roundtrace [--smoke 3] [--chunk 32] [--url http://127.0.0.1:30000]
  .venv/bin/python src/eval/round_trace.py analyze --run-id p5b_roundtrace

The server (src/eval/sglang_server.sh start <name> --dspark --context-length 32768 --mem-fraction-static 0.85 --stream-interval 1)
must run with SGLANG_DSPARK_DEBUG_DUMP=reqs so that /server_info carries the scheduler's own per-round record
(internal_states[].dspark_info_record.records[].reqs[]: rid, prefix_len, verify_len, acc_len, correct_drafts, cap_trim, bonus_token).

run: the 106 HOLD problems of runs/p5/split.json in the A0 configuration (greedy, per-request cap 32768 - prompt - 64, chunks of 32,
prompts in problems.jsonl order = the corpus run's order), `stream: true` with per-request `stream_interval: 1`. Every SSE event is
written to <run>/stream_events.jsonl AS IT ARRIVES (raw results on disk before any aggregation). The final (finish_reason) event of
every request is re-assembled into <run>/raw_responses.jsonl in the sglang_run.py format; the scheduler's per-round record is saved to
<run>/dspark_info_record.json.
analyze: per request the round lengths from the stream (delta of len(output_ids) between consecutive events), validated against
spec_verify_ct / completion_tokens and against the scheduler record; the concatenated ids against the corpus gen_ids
(runs/p5_select_greedy/outputs.jsonl); accepted-length histogram, cap-hit share, rejection share. Output <run>/round_trace.json and
<run>/rounds.jsonl (one line per request: qid, finish, rounds [committed tokens per round], gen_ids).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.sglang_run import TARGET_REPO, TARGET_REV, git_commit, load_problems, split_output  # noqa: E402

T3_EOS_ID = 124_900


def get(url: str, timeout: int = 60) -> dict:
    return json.loads(urllib.request.urlopen(url, timeout=timeout).read())


def post_json(url: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def hold_prompts(split: Path, part: str, smoke: int) -> list[dict]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(TARGET_REPO, revision=TARGET_REV, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap)
    sp = json.loads(split.read_text())
    hold = set(sp["HOLD"])
    problems = [q for q in load_problems(part) if q["question_id"] in hold]  # problems.jsonl order = the corpus run's order
    if smoke:
        problems = problems[:smoke]
    out = []
    for q in problems:
        ids = tok.apply_chat_template(lcb_messages(q), add_generation_prompt=True, tokenize=True, return_dict=False)
        out.append({"question_id": q["question_id"], "prompt_token_ids": [int(i) for i in ids]})
    return out


def run(run_id: str, split: Path, part: str, smoke: int, chunk: int, context: int, url: str, server_log: str | None) -> None:
    rdir = ROOT / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    log = (rdir / "log.txt").open("a")

    def say(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    server = get(f"{url}/server_info")
    si = server.get("server_args", server)
    info = {k: si.get(k) for k in ("speculative_algorithm", "speculative_num_draft_tokens", "speculative_num_steps", "stream_interval", "incremental_streaming_output", "mem_fraction_static", "max_running_requests", "context_length", "disable_radix_cache", "random_seed") if k in si}
    info["dspark_debug_dump_env"] = __import__("os").environ.get("SGLANG_DSPARK_DEBUG_DUMP")
    cfg = {"run_id": run_id, "engine": "sglang", "server": url, "server_info": info, "model": TARGET_REPO, "revision": TARGET_REV, "part": part, "split": str(split), "smoke": smoke,
           "n_problems": None, "max_new_tokens_rule": f"auto = {context} - prompt - 64", "decoding": "greedy (temperature 0), stream_interval 1 (server flag and per-request)",
           "chunk": chunk, "code_version": git_commit(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    prompts = hold_prompts(split, part, smoke)
    cfg["n_problems"] = len(prompts)
    (rdir / "config.json").write_text(json.dumps(cfg, indent=2))
    say(f"start {len(prompts)} HOLD prompts, chunk {chunk}, server {json.dumps(info)}")
    t0 = time.time()
    final: dict[str, dict] = {}
    qid_of_rid: dict[str, str] = {}
    n_events = 0
    incremental = bool(info.get("incremental_streaming_output"))
    last_len: dict[str, int] = {}
    with (rdir / "stream_events.jsonl").open("w") as fe:
        for c0 in range(0, len(prompts), chunk):
            pc = prompts[c0 : c0 + chunk]
            payload = {"input_ids": [p["prompt_token_ids"] for p in pc], "sampling_params": [{"temperature": 0.0, "top_p": 1.0, "max_new_tokens": context - len(p["prompt_token_ids"]) - 64, "stream_interval": 1} for p in pc], "stream": True}
            t1 = time.time()
            req = urllib.request.Request(f"{url}/generate", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            resp = urllib.request.urlopen(req, timeout=7200)
            buf = b""
            for raw in resp:
                buf += raw
                while b"\n\n" in buf:
                    block, buf = buf.split(b"\n\n", 1)
                    for line in block.split(b"\n"):
                        if not line.startswith(b"data: "):
                            continue
                        data = line[6:]
                        if data == b"[DONE]":
                            continue
                        ev = json.loads(data)
                        if "error" in ev:
                            raise RuntimeError(f"stream error: {ev['error']}")
                        mi = ev["meta_info"]
                        rid = mi["id"]
                        idx = mi.get("index")
                        ids_now = ev.get("output_ids") or []
                        if mi.get("finish_reason") is not None:
                            final[rid] = ev
                        # on disk: only the NEW ids of this round (cumulative mode: slice; incremental mode: as is)
                        if incremental:
                            new_ids = ids_now
                        else:
                            prev = last_len.get(rid, 0)
                            new_ids = ids_now[prev:]
                            last_len[rid] = len(ids_now)
                        rec = {"id": rid, "index": idx, "n_new": len(new_ids), "new_ids": new_ids, "prompt_tokens": mi.get("prompt_tokens"), "completion_tokens": mi.get("completion_tokens"), "finish_reason": mi.get("finish_reason"), "spec_verify_ct": mi.get("spec_verify_ct"), "_t": time.time()}
                        fe.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_events += 1
                        if idx is not None and rid not in qid_of_rid:
                            qid_of_rid[rid] = pc[idx]["question_id"]
                        if mi.get("finish_reason") is not None:
                            final[rid] = ev
            fe.flush()
            say(f"chunk {c0 // chunk + 1}: {len(pc)} requests in {time.time() - t1:.0f} s, events so far {n_events}, finished {len(final)}")
            # index may be absent in stream chunks: fall back to the order of first appearance per chunk is unreliable -> use prompt_tokens + matching by / generate 'index' when present
    t_gen = time.time() - t0
    say(f"generation done in {t_gen:.0f} s; events {n_events}; finished {len(final)}")
    # rid -> qid: SGLang's stream chunks carry meta_info.index for batched requests; if absent, match by prompt_tokens and final output_ids length is impossible, so record what we have
    missing = [rid for rid in final if rid not in qid_of_rid]
    if missing:
        say(f"WARNING: {len(missing)} rids without index in the stream chunks")
    with (rdir / "raw_responses.jsonl").open("w") as f:
        for p in prompts:
            hits = [rid for rid, q in qid_of_rid.items() if q == p["question_id"] and rid in final]
            if not hits:
                say(f"WARNING: no final event for {p['question_id']}")
                continue
            rid = hits[0]
            f.write(json.dumps({"question_id": p["question_id"], "prompt_token_ids": p["prompt_token_ids"], "rid": rid, "response": {"text": final[rid]["text"], "output_ids": final[rid]["output_ids"], "meta_info": {k: v for k, v in final[rid]["meta_info"].items() if k != "index"}}}, ensure_ascii=False) + "\n")
    (rdir / "rids.json").write_text(json.dumps(qid_of_rid, indent=0))
    try:
        si = get(f"{url}/server_info", timeout=300)
        recs = [st.get("dspark_info_record") for st in (si.get("internal_states") or [])]
        (rdir / "dspark_info_record.json").write_text(json.dumps({"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "records": recs}))
        n_rec = sum(len(r["records"]) for r in recs if r)
        say(f"scheduler record fetched: {n_rec} step records from {len(recs)} internal states")
    except Exception as e:  # noqa: BLE001
        say(f"WARNING: could not fetch the scheduler record: {type(e).__name__}: {e}")
    if server_log and Path(server_log).exists():
        sl = Path(server_log).read_text(errors="ignore")
        (rdir / "server_log_counts.json").write_text(json.dumps({"path": server_log, "retract_lines": sl.count("retract"), "preempt_lines": sl.count("Preempt") + sl.count("preempt")}))
    (rdir / "generation_done.json").write_text(json.dumps({"wall_s": round(t_gen, 1), "events": n_events, "finished": len(final), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))


def analyze(run_id: str, corpus: str = "p5_select_greedy", split: str = "runs/p5/split.json", rdir: Path | None = None, corpus_rows: dict | None = None) -> dict:
    """Round lengths per request from the stream (one SSE event per verify round at stream_interval 1; the prefill's first token is
    its own event, P57), validated against meta_info (spec_verify_ct, completion_tokens) and the scheduler's per-round record;
    the committed ids against the corpus gen_ids. rid -> question_id: rids.json / raw_responses (when the stream carried an index),
    else the prompt length (events that store prompt_tokens, or the prefill record's prefix_len in the scheduler record), else the
    longest common prefix with the corpus (fallback)."""
    rdir = rdir or (ROOT / "runs" / run_id)
    cfg = json.loads((rdir / "config.json").read_text())
    qid_of_rid: dict[str, str] = json.loads((rdir / "rids.json").read_text()) if (rdir / "rids.json").exists() else {}
    raw = [json.loads(l) for l in (rdir / "raw_responses.jsonl").read_text().splitlines() if l.strip()] if (rdir / "raw_responses.jsonl").exists() else []
    qid_of_rid.update({r["rid"]: r["question_id"] for r in raw if r.get("rid")})
    if corpus_rows is None:
        corpus_rows = {}
        cpath = ROOT / "runs" / corpus / "outputs.jsonl"
        if cpath.exists():
            for l in cpath.read_text().splitlines():
                if l.strip():
                    rr = json.loads(l)
                    gen = [int(t) for t in rr["gen_ids"]]
                    if rr["finish"] == "eos" and gen[-1] != T3_EOS_ID:
                        gen.append(T3_EOS_ID)
                    corpus_rows[rr["question_id"]] = {"gen": gen, "spec_verify_ct": rr["nfe"]["spec_verify_ct"], "completion_tokens": rr["out_tokens"], "finish": rr["finish"], "prompt_tokens": rr["prompt_tokens"]}
    hold = json.loads((ROOT / split).read_text())["HOLD"] if (ROOT / split).exists() else list(corpus_rows)
    by_prompt_len: dict[int, list[str]] = {}
    for q in hold:
        if q in corpus_rows:
            by_prompt_len.setdefault(corpus_rows[q]["prompt_tokens"], []).append(q)
    # stream events grouped by rid (arrival order preserved)
    events: dict[str, list[dict]] = {}
    for l in (rdir / "stream_events.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        ev = json.loads(l)
        events.setdefault(ev.get("id") or ev["meta_info"]["id"], []).append(ev)
    # scheduler record (SGLANG_DSPARK_DEBUG_DUMP=reqs): rid -> [(forward_ct, prefix_len, verify_len, acc_len, correct_drafts, cap_trim, bonus_token)]
    sched: dict[str, list[dict]] = {}
    sched_meta = None
    if (rdir / "dspark_info_record.json").exists():
        d = json.loads((rdir / "dspark_info_record.json").read_text())
        for rec in d["records"]:
            if not rec:
                continue
            sched_meta = {k: rec.get(k) for k in ("mode", "gamma", "verify_num_draft_tokens", "components", "simulate_acc_len")} if "gamma" in rec else sched_meta
            for step in rec["records"]:
                for r in step.get("reqs") or []:
                    if r.get("rid") is not None:
                        sched.setdefault(r["rid"], []).append({"forward_ct": step["forward_ct"], **r})
        for rid in sched:
            sched[rid].sort(key=lambda x: x["forward_ct"])
    # ---- per request
    per_req, rounds_out, unmapped = [], [], []
    rids_with_finish = [rid for rid, evs in events.items() if any((e.get("finish_reason") or (e.get("meta_info") or {}).get("finish_reason")) for e in evs)]
    hist_all, sched_hist, sched_cap_hits, sched_reject, sched_prefill = Counter(), Counter(), 0, 0, 0
    mism = []
    for rid, evs in events.items():
        fin = next((e for e in evs if (e.get("finish_reason") or (e.get("meta_info") or {}).get("finish_reason"))), None)
        if fin is None:
            unmapped.append(rid); continue
        mi = fin.get("meta_info") or fin
        if "n_new" in evs[0]:
            deltas = [int(e["n_new"]) for e in evs]
        else:  # raw SSE format (cumulative output_ids)
            lens = [len(e.get("output_ids") or []) for e in evs]
            deltas = [b - a for a, b in zip([0] + lens[:-1], lens)]
            if any(d < 0 for d in deltas):
                deltas = lens
        ids = [int(t) for e in evs for t in (e.get("new_ids") if "n_new" in e else [])] or [int(t) for t in (evs[-1].get("output_ids") or [])]
        completion, verify = int(mi["completion_tokens"]), mi.get("spec_verify_ct")
        finish = "eos" if mi["finish_reason"]["type"] == "stop" else "length"
        s = sched.get(rid, [])
        s_prefill = [x for x in s if x["prefix_len"] == mi.get("prompt_tokens")] if (s and mi.get("prompt_tokens")) else []
        # the prefill's first token is its own event; spec_verify_ct counts verify rounds only (P57)
        # the prefill's first token is streamed alone (n_new 1, completion_tokens 1) before any verify round (P57)
        n_prefill = 1 if (verify is not None and deltas and deltas[0] == 1 and evs[0].get("completion_tokens") == 1) else 0
        n_zero = sum(1 for d in deltas if d == 0)  # retraction / preemption artefacts: an event without new ids
        rounds = [d for d in deltas[n_prefill:] if d > 0]
        # the EOS may be committed in a final round but absent from output_ids (older servers): a one-token shortfall beyond the
        # prefill token; it belongs to a separate final round (verify_ct = rounds + 1) or to the last round
        short = completion - sum(deltas)
        n_eos_missing = 1 if (finish == "eos" and short == 1) else 0
        if n_eos_missing:
            if verify is not None and verify == len(rounds) + 1:
                rounds.append(1)
            else:
                rounds[-1] += 1
        committed = ids + ([T3_EOS_ID] if n_eos_missing else [])
        # rid -> qid
        qid, how = qid_of_rid.get(rid), ("rids.json/raw_responses" if rid in qid_of_rid else None)
        plen = mi.get("prompt_tokens") or (s[0]["prefix_len"] if s else None)
        if qid is None and plen in by_prompt_len and len(by_prompt_len[plen]) == 1:
            qid, how = by_prompt_len[plen][0], "prompt_length"
        if qid is None:
            cands = by_prompt_len.get(plen, hold) if plen else hold
            best, best_n = None, -1
            for q in cands:
                g = corpus_rows.get(q, {}).get("gen") or []
                n = 0
                while n < min(len(committed), len(g)) and committed[n] == g[n]:
                    n += 1
                if n > best_n:
                    best, best_n = q, n
            if best is not None and (best_n >= 16 or len(cands) == 1):
                qid, how = best, "common_prefix"
        if qid is None and len(unmapped_candidates := [q for q in (by_prompt_len.get(plen, hold) if plen else hold) if q not in set(qid_of_rid.values())]) == 1 and sum(1 for r_ in rids_with_finish if r_ not in qid_of_rid) == 1:
            qid, how = unmapped_candidates[0], "elimination"  # the last unmapped rid is the last unmapped HOLD problem
        if qid is None:
            unmapped.append(rid); continue
        qid_of_rid[rid] = qid
        # scheduler record: every record is a verify round (the first one starts at prefix_len == prompt length: the prefill's
        # token is the verify row's current token); the engine emits one more record after the stop (discarded commit), and the
        # last real round keeps its pre-trim acc_len when the EOS / the length cap cut it (P57, observed on the smoke)
        s_rounds = s
        s_acc = [int(x["acc_len"]) for x in s_rounds]
        sched_prefix = [int(x["prefix_len"]) for x in s_rounds]
        s_prefix_ok = all(b - a == k for a, b, k in zip(sched_prefix[:-1], sched_prefix[1:], s_acc[:-1])) if s_rounds else None
        eq_full = (rounds == s_acc[: len(rounds)]) if s_rounds else None
        eq_except_final = (rounds[:-1] == s_acc[: len(rounds) - 1]) if (s_rounds and len(rounds) >= 1) else None
        c = corpus_rows.get(qid)
        cmp = None
        if c:
            first_div = next((i for i, (x, y) in enumerate(zip(committed, c["gen"][: len(committed)])) if x != y), None)
            if first_div is None:
                first_div = None if len(committed) == len(c["gen"]) else min(len(committed), len(c["gen"]))
            cmp = {"identical": first_div is None, "first_divergence": first_div, "len_trace": len(committed), "len_corpus": len(c["gen"]), "corpus_spec_verify_ct": c["spec_verify_ct"], "corpus_completion_tokens": c["completion_tokens"], "corpus_finish": c["finish"]}
            if not cmp["identical"]:
                mism.append(qid)
        rec = {"question_id": qid, "rid": rid, "mapped_by": how, "finish": finish, "prompt_tokens": plen, "completion_tokens": completion, "spec_verify_ct": verify, "len_output_ids": len(ids),
               "stream_events": len(evs), "prefill_events": n_prefill, "zero_delta_events": n_zero, "stream_rounds": len(rounds), "stream_sum": sum(rounds), "eos_missing_in_output_ids": bool(n_eos_missing),
               "rounds_eq_verify_ct": (len(rounds) == verify) if verify is not None else None, "sum_eq_completion": (sum(rounds) + n_prefill) == completion,
               "sched_records": len(s), "sched_round_records": len(s_rounds), "sched_post_stop_records": (len(s) - verify) if verify is not None else None, "sched_records_eq_verify_ct": (len(s) - verify in (0, 1)) if verify is not None else None, "sched_prefix_consistent": s_prefix_ok,
               "stream_rounds_eq_sched": eq_full, "stream_rounds_eq_sched_except_final": eq_except_final, "sched_final_acc": s_acc[-1] if s_acc else None, "final_round": rounds[-1] if rounds else None,
               "round_lengths": rounds, "sched_acc_len": s_acc, "sched_correct_drafts": [int(x["correct_drafts"]) for x in s_rounds], "sched_verify_len": [int(x["verify_len"]) for x in s_rounds],
               "sched_cap_trim": [int(x["cap_trim"]) for x in s_rounds], "corpus_comparison": cmp}
        per_req.append(rec)
        hist_all.update(rounds); sched_hist.update(s_acc)
        for x in s_rounds:
            if int(x["correct_drafts"]) + int(x["cap_trim"]) == int(x["verify_len"]) - 1:
                sched_cap_hits += 1
            if int(x["correct_drafts"]) + int(x["cap_trim"]) < int(x["verify_len"]) - 1:
                sched_reject += 1
        rounds_out.append({"question_id": qid, "rid": rid, "finish": finish, "prompt_tokens": plen, "completion_tokens": completion, "spec_verify_ct": verify, "rounds": rounds, "sched_acc_len": s_acc,
                           "sched_correct_drafts": [int(x["correct_drafts"]) for x in s_rounds], "sched_verify_len": [int(x["verify_len"]) for x in s_rounds], "sched_cap_trim": [int(x["cap_trim"]) for x in s_rounds], "gen_ids": committed, "eos_appended": bool(n_eos_missing)})
    per_req.sort(key=lambda r: r["question_id"]); rounds_out.sort(key=lambda r: r["question_id"])
    (rdir / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rounds_out))  # raw per-request rounds BEFORE the summary
    if not raw and per_req:
        with (rdir / "raw_responses.jsonl").open("w") as f:  # sglang_run-format byproduct (text not needed for the trace; P57)
            for r, o in zip(per_req, rounds_out):
                f.write(json.dumps({"question_id": r["question_id"], "rid": r["rid"], "mapped_by": r["mapped_by"], "response": {"output_ids": o["gen_ids"][:-1] if o["eos_appended"] else o["gen_ids"], "meta_info": {"completion_tokens": r["completion_tokens"], "spec_verify_ct": r["spec_verify_ct"], "finish_reason": {"type": "stop" if r["finish"] == "eos" else "length"}}}}) + "\n")
        (rdir / "rids.json").write_text(json.dumps({r["rid"]: r["question_id"] for r in per_req}))
    n = len(per_req)
    cap = max(hist_all) if hist_all else None
    tot_rounds = sum(r["stream_rounds"] for r in per_req)
    tot_tok = sum(r["completion_tokens"] for r in per_req)
    tau = [r["completion_tokens"] / r["stream_rounds"] for r in per_req if r["stream_rounds"]]
    divs = [r["corpus_comparison"]["first_divergence"] for r in per_req if r["corpus_comparison"] and not r["corpus_comparison"]["identical"]]
    qs = lambda x: ([sorted(x)[int(q * (len(x) - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if x else None)  # noqa: E731
    summary = {
        "run_id": run_id, "n_requests": n, "n_stream_rids": len(events), "smoke": cfg.get("smoke"), "server_info": cfg.get("server_info"), "scheduler_record_meta": sched_meta,
        "rounds_source": "stream (one SSE event per verify round at stream_interval 1; the prefill's first token is its own event and not a round — P57)",
        "rid_mapping": dict(Counter(str(r.get("mapped_by")) for r in per_req)), "unmapped_rids": unmapped,
        "validation": {"rounds_eq_spec_verify_ct": sum(1 for r in per_req if r["rounds_eq_verify_ct"]), "sum_eq_completion_tokens": sum(1 for r in per_req if r["sum_eq_completion"]),
                       "requests": n, "prefill_events": sum(1 for r in per_req if r["prefill_events"]), "requests_with_zero_delta_events": sum(1 for r in per_req if r.get("zero_delta_events")), "zero_delta_events_total": sum(r.get("zero_delta_events") or 0 for r in per_req), "sched_records_available": sum(1 for r in per_req if r["sched_records"]), "sched_post_stop_records_total": sum((r["sched_post_stop_records"] or 0) for r in per_req),
                       "sched_round_records_eq_verify_ct": sum(1 for r in per_req if r["sched_records_eq_verify_ct"]), "sched_prefix_consistent": sum(1 for r in per_req if r["sched_prefix_consistent"]),
                       "stream_rounds_eq_sched": sum(1 for r in per_req if r["stream_rounds_eq_sched"]), "stream_rounds_eq_sched_except_final": sum(1 for r in per_req if r["stream_rounds_eq_sched_except_final"]),
                       "eos_missing_in_output_ids": sum(1 for r in per_req if r["eos_missing_in_output_ids"])},
        "corpus_comparison": {"corpus": corpus, "n_with_corpus_row": sum(1 for r in per_req if r["corpus_comparison"]), "identical": sum(1 for r in per_req if r["corpus_comparison"] and r["corpus_comparison"]["identical"]),
                              "mismatch_share": (len(mism) / max(sum(1 for r in per_req if r["corpus_comparison"]), 1)), "mismatch_qids": mism, "first_divergence_quantiles_10_25_50_75_90": qs(divs),
                              "note": "the corpus run (runs/p5_select_greedy, 32 requests per chunk) and this trace are separate greedy runs; bf16 batched kernels depend on the batch composition, so near-ties flip and the texts diverge — the traced ids are the text of the Step 3 replay"},
        "totals": {"rounds": tot_rounds, "committed_tokens": tot_tok, "tau_mean": (sum(tau) / len(tau)) if tau else None, "tau_pooled": (tot_tok / tot_rounds) if tot_rounds else None, "finish_eos": sum(1 for r in per_req if r["finish"] == "eos"), "finish_length": sum(1 for r in per_req if r["finish"] == "length")},
        "accepted_length_histogram": {str(k): hist_all[k] for k in sorted(hist_all)}, "block_max_observed": cap,
        "cap_hit_share": (hist_all[cap] / tot_rounds) if cap and tot_rounds else None, "rejection_share": (1 - hist_all[cap] / tot_rounds) if cap and tot_rounds else None,
        "scheduler_record": {"hist_acc_len": {str(k): sched_hist[k] for k in sorted(sched_hist)}, "n_rounds": sum(sched_hist.values()), "cap_hits_all_drafts_accepted": sched_cap_hits, "rejections": sched_reject,
                             "cap_hit_share": (sched_cap_hits / sum(sched_hist.values())) if sched_hist else None, "rejection_share": (sched_reject / sum(sched_hist.values())) if sched_hist else None,
                             "note": "all records are verify rounds; the engine emits one post-stop record per request (discarded commit) and the last real round keeps its pre-trim acc_len when the EOS / the length cap cut it"},
        "per_request": per_req,
    }
    (rdir / "round_trace.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("n_requests", "rid_mapping", "validation", "corpus_comparison", "totals", "accepted_length_histogram", "block_max_observed", "cap_hit_share", "rejection_share")} | {"sched": {k: v for k, v in summary["scheduler_record"].items() if k not in ("hist_acc_len", "note")}}, default=str))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--run-id", default="p5b_roundtrace")
    ap.add_argument("--part", default="select")
    ap.add_argument("--split", default="runs/p5/split.json")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--corpus", default="p5_select_greedy")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.run_id, ROOT / args.split, args.part, args.smoke, args.chunk, args.context, args.url, args.server_log)
    else:
        analyze(args.run_id, args.corpus, args.split)


if __name__ == "__main__":
    main()
