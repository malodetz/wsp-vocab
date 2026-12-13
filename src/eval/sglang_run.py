"""Generation with SGLang — the T3 NFE engine (SPEC §8 amendment 2026-11-29, P0' steps 4/6).

  .venv/bin/python src/eval/sglang_run.py --run-id <id> --part dev_val|select|dev_edit [--max-new-tokens 12288] [--temperature 0] [--n 1] [--limit N] [--batch-1] [--sanity-20]
                                        [--budget B --continuation-tokens 4096 --budget-mode batched|serial]   (thinking budget, D15; driver = src/eval/budget.py, P67)
  (talks to a running server, default http://127.0.0.1:30000 — start it with src/eval/sglang_server.sh; the client holds no GPU)

* prompts: stock LCB messages rendered by the pinned tokenizer ( LiquidAI/LFM2.5-2.6B @7141b56; the template ends with
  '<|im_start|>assistant\\n<think>', the model always thinks) and sent as input_ids.
* per-request NFE from the engine's meta_info: spec_verify_ct = number of target verify steps (each = one target forward;
  a verify step with zero accepted drafts still commits one token and is counted), completion_tokens = committed tokens,
  tau = completion_tokens / spec_verify_ct. Without a drafter (baseline) NFE_tgt = completion_tokens (one forward per
  token) and spec_verify_ct is absent. Cross-check on 5 prompts: len(tokenize(text)) == completion_tokens and
  spec_verify_ct <= completion_tokens (reported in metrics.json["nfe"]["cross_check"]).
* thinking model: code = last fenced block AFTER '</think>' (answer part); tokens are split into think / prose / code by
  character offsets (think = up to and including '</think>'; code = inside fenced blocks of the answer; prose = rest).
* sampling: greedy (temperature 0) by default; --temperature 0.2 --n 2 for the sampled smoke. Requests are sent as one
  batch (the server runs max_running_requests at a time; forwards are shared) or one by one (--batch-1).
Writes runs/<run-id>/: config.json, outputs.jsonl (same fields as runner.py + nfe/think-prose-code), outputs.json,
custom_outputs.json (stock evaluator input), metrics.json, nfe_summary.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import extract_code_openai_chat, lcb_messages  # noqa: E402
from src.model.base import USED_IDS  # noqa: E402

TARGET_REPO, TARGET_REV = "LiquidAI/LFM2.5-2.6B", "7141b56cd4650af95c7c7b86983443aed050c96a"
EVAL_PROMPT = "stock LCB (system=SYSTEM_MESSAGE_GENERIC, user=get_generic_question_template_answer)"
THINK_END = "</think>"
A1A_SUFFIX = (  # P1 A1a (D13): the SPEC P1 concise prompt adapted to a model that always thinks; frozen text, sha256 recorded in config.json
    "\n\nKeep your reasoning brief. After you finish thinking, output only the final Python code in one code block (```python ... ```), "
    "with no explanation before or after it."
)
import hashlib  # noqa: E402
FENCE = re.compile(r"```.*?```", re.S)

SANITY_PROMPTS = [  # 20 short code prompts (HumanEval-like) for the acceptance sanity check (step 4)
    ("is_prime", "Write a Python function is_prime(n) that returns True if n is prime, using trial division."),
    ("fib", "Write a Python function fib(n) returning the n-th Fibonacci number iteratively."),
    ("gcd", "Write a Python function gcd(a, b) using the Euclidean algorithm."),
    ("lcs", "Write a Python function lcs(a, b) returning the length of the longest common subsequence of strings a and b."),
    ("sort_pairs", "Write a Python function sort_pairs(pairs) that sorts a list of (int, str) tuples by the int descending."),
    ("roman", "Write a Python function to_roman(num) converting an integer to a Roman numeral string."),
    ("two_sum", "Write a Python function two_sum(nums, target) returning the indices of the two numbers that add to target."),
    ("valid_parens", "Write a Python function valid_parens(s) returning True if the string of brackets is balanced."),
    ("binary_search", "Write a Python function binary_search(arr, x) returning the index of x in a sorted list or -1."),
    ("merge_intervals", "Write a Python function merge_intervals(intervals) merging overlapping intervals."),
    ("top_k_freq", "Write a Python function top_k_freq(words, k) returning the k most frequent words."),
    ("matrix_transpose", "Write a Python function transpose(m) returning the transpose of a rectangular matrix."),
    ("dedupe_keep_order", "Write a Python function dedupe(items) removing duplicates while keeping first-occurrence order."),
    ("flatten", "Write a Python function flatten(nested) recursively flattening arbitrarily nested lists."),
    ("caesar", "Write a Python function caesar(s, k) applying a Caesar shift of k to letters only."),
    ("ip_valid", "Write a Python function valid_ipv4(s) checking whether s is a valid dotted-quad IPv4 address."),
    ("word_wrap", "Write a Python function word_wrap(text, width) greedily wrapping text to the given width."),
    ("lru", "Write a Python class LRUCache with get and put in O(1) using OrderedDict."),
    ("csv_parse", "Write a Python function parse_csv(text) parsing simple comma-separated lines with quoted fields."),
    ("bigint_mul", "Write a Python function mul(a, b) multiplying two non-negative integers given as strings, returning a string."),
]


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def load_problems(part: str) -> list[dict]:
    path = ROOT / "data" / part / "problems.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def post(url: str, payload: dict | list, timeout: int = 7200) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def get(url: str, timeout: int = 30) -> dict:
    return json.loads(urllib.request.urlopen(url, timeout=timeout).read())


def split_output(tok, text: str) -> dict:
    """think / prose / code token counts of a thinking model's output (character offsets of the fast tokenizer)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs, ids = enc["offset_mapping"], enc["input_ids"]
    te = text.find(THINK_END)
    think_end = (te + len(THINK_END)) if te >= 0 else len(text)      # no '</think>' -> everything is (truncated) thinking
    answer_start = think_end
    code_spans = [(m.start(), m.end()) for m in FENCE.finditer(text[answer_start:])]
    code_spans = [(a + answer_start, b + answer_start) for a, b in code_spans]
    think = prose = code = 0
    for (s, e) in offs:
        if e <= think_end:
            think += 1
        elif any(a <= s < b for a, b in code_spans):
            code += 1
        else:
            prose += 1
    return {"tok_think": think, "tok_prose": prose, "tok_code": code, "has_think_end": te >= 0, "n_fences": len(code_spans)}


def extract_code_thinking(text: str) -> str:
    """Code block after '</think>' (the answer part); a truncated answer still inside the thinking block yields ''."""
    te = text.find(THINK_END)
    answer = text[te + len(THINK_END):] if te >= 0 else ""
    return extract_code_openai_chat(answer)


def cross_check_row(r: dict) -> dict:
    """P5' step 0c (patch-aware): the engine's committed-token count vs the returned output ids (the real check) and vs the
    BPE-canonical re-encoding of the decoded text (informational)."""
    g = r.get("gen_ids")
    n_g = len(g) if g else None
    base_len = n_g if n_g is not None else r["out_tokens_T0"]
    return {"question_id": r["question_id"], "len_gen_ids": n_g, "len_tokenize_text": r["out_tokens_T0"], "out_tokens_expanded": r.get("out_tokens_expanded"), "completion_tokens": r["out_tokens"], "spec_verify_ct": r["nfe"]["spec_verify_ct"],
            "verify_le_committed": (r["nfe"]["spec_verify_ct"] is None) or (r["nfe"]["spec_verify_ct"] <= r["out_tokens"]), "completion_minus_gen_ids": (r["out_tokens"] - base_len) if base_len is not None else None,
            "completion_minus_text_tokens": r["out_tokens"] - r["out_tokens_T0"], "canonical_reencode_gap": (r["out_tokens_expanded"] - r["out_tokens_T0"]) if r.get("out_tokens_expanded") is not None else None}


def cross_check_ok(xc: list[dict]) -> bool:
    return all(((x["completion_minus_gen_ids"] in (0, 1)) if x["completion_minus_gen_ids"] is not None else True) and x["verify_le_committed"] for x in xc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--part", default=None, choices=["select", "dev_edit", "dev_val"])
    ap.add_argument("--sanity-20", action="store_true", help="the 20 hand-written code prompts of step 4 instead of an LCB part")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids-file", default=None, help="P7': JSON list of question ids, or a dict with 'loopers'/'nonloopers' (runs/p7/screen_set.json) -> run only those problems of --part (order: as in the file)")
    ap.add_argument("--max-new-tokens", type=int, default=12288, help="per-request cap; 0 = 'auto': context_length - prompt_len - 64 (D13 A0 reference)")
    ap.add_argument("--context", type=int, default=32768, help="server context length, used for the auto cap")
    ap.add_argument("--a1a", action="store_true", help="P1 A1a: concise prompt for a thinking model (system suffix, text + sha256 frozen in config.json)")
    ap.add_argument("--budget", type=int, default=0, help="P1 A1b: thinking budget B (pre-registered 4096 | 8192). Phase 1 generates with max_new_tokens=B; if '</think>' is missing, append '\\n</think>\\n\\n' and continue for up to --continuation-tokens")
    ap.add_argument("--continuation-tokens", type=int, default=4096)
    ap.add_argument("--budget-mode", default="batched", choices=["batched", "serial"], help="P67: 'batched' sends both phases in chunks of --chunk requests per server call (the fix); 'serial' = the P1'/P7' one-request-per-call driver (control for P58)")
    ap.add_argument("--corpus", default=None, help="P2-lite: write samples to data/corpus_v2/<name>.jsonl + .manifest.json (gitignored)")
    ap.add_argument("--server-log", default=None, help="server log path, to count retractions/preemptions during the run")
    ap.add_argument("--patch", default=None, help="D20: tokens.json of a (replace-mode) token set; outputs are decoded client-side with the patched decoder (server must run with --skip-tokenizer-init)")
    ap.add_argument("--m0-run", default=None, help="run id of the stock-prompt M0 on the same part, for spurious-emission classification (default: lfm2_a0_<part>_ctx32k)")
    ap.add_argument("--output-gate", default=None, help="P5' D21 (ii): output-gate result (runs/p5/output_gate.json or a directory holding one) of the exported patch, for the offline teacher-forced false-emission rate")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1, help="samples per problem (sampled smoke: 2)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-1", action="store_true", help="send the requests one at a time")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--postprocess-only", action="store_true", help="P45: no server; rebuild outputs/metrics of an existing run from runs/<run-id>/raw_responses.jsonl")
    ap.add_argument("--chunk", type=int, default=32, help="requests per batched server call (0 = all at once)")
    args = ap.parse_args()
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    log = (rdir / "log.txt").open("a")

    def say(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(TARGET_REPO, revision=TARGET_REV, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap)
    patch, ptok = None, None
    if args.patch:  # D20: original prompt ids, merged output ids decoded here (never by SGLang's detokenizer)
        import hashlib as _hl
        from tokenizers import Tokenizer as _Tok
        from src.tok.patch import PatchedTokenizer, TokenPatch

        patch = TokenPatch.load(args.patch)
        ptok = PatchedTokenizer(_Tok.from_file(str(Path(snap) / "tokenizer.json")), patch)
        assert patch.mode == "replace", f"ladder arms use replace-mode patches (got {patch.mode})"
    try:
        server = get(f"{args.url}/get_server_info")
    except Exception as e:  # noqa: BLE001
        server = {"error": f"{type(e).__name__}: {e}"}
    spec_alg = server.get("speculative_algorithm") if isinstance(server, dict) else None  # server info is flat (the server args at top level)
    mem_info = ((server.get("internal_states") or [{}])[0] if isinstance(server, dict) else {}).get("memory_usage")
    sa_keys = ("speculative_algorithm", "speculative_draft_model_path", "speculative_draft_attention_backend", "attention_backend", "mem_fraction_static", "max_running_requests", "context_length", "disable_radix_cache", "random_seed", "dtype", "cuda_graph_max_bs")
    if args.sanity_20:
        items = [("sanity:" + n, [{"role": "user", "content": p + " Reply with one code block only."}]) for n, p in SANITY_PROMPTS]
    else:
        assert args.part, "--part or --sanity-20"
        problems = load_problems(args.part)
        if args.qids_file:
            qj = json.loads(Path(args.qids_file).read_text())
            if isinstance(qj, dict):
                qj = list(qj.get("loopers", [])) + list(qj.get("nonloopers", []))
            want = {str(q) for q in qj}
            by_id = {q["question_id"]: q for q in problems}
            missing = want - set(by_id)
            assert not missing, f"qids not in part {args.part}: {sorted(missing)[:5]}"
            problems = [by_id[q] for q in map(str, qj) if q in by_id]
        if args.limit:
            problems = problems[: args.limit]
        items = [(q["question_id"], lcb_messages(q)) for q in problems]
    if args.a1a:
        items = [(qid, [{**m, "content": m["content"] + (A1A_SUFFIX if m["role"] == "system" else "")} for m in msgs]) for qid, msgs in items]
    prompts = []
    for qid, msgs in items:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        prompts.append({"question_id": qid, "prompt_token_ids": [int(i) for i in ids]})
    per_req_cap = lambda n_prompt: (args.context - n_prompt - 64) if args.max_new_tokens == 0 else args.max_new_tokens  # noqa: E731
    sp = {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens}  # per-request `seed` is not a field of this SGLang version (400: unknown field); sampling is governed by the server's --random-seed
    cfg = {
        "run_id": args.run_id, "arm": args.arm or args.run_id, "engine": "sglang", "server": args.url, "server_info": {k: server.get(k) for k in sa_keys} if isinstance(server, dict) else server, "server_memory_usage": mem_info, "max_total_num_tokens": server.get("max_total_num_tokens") if isinstance(server, dict) else None,
        "model": TARGET_REPO, "revision": TARGET_REV, "part": args.part or "sanity-20", "n_problems": len(prompts), "max_old_tokens": args.max_new_tokens,
        "decoding": "greedy (temperature 0)" if args.temperature == 0 else f"sampled T={args.temperature} top_p={args.top_p} n={args.n}", "reasoning": "always on (chat template ends with <think>)", "prompt": EVAL_PROMPT,
        "prompt_ids": "chat template of the pinned tokenizer, sent as input_ids", "qids_file": args.qids_file, "sampling_params": sp, "n": args.n,
        "batch": ((f"budget driver (P67, src/eval/budget.py): phase 1 and the forced continuations (phase 2) in chunks of {args.chunk or 'all'} requests per server call" if args.budget_mode == "batched" else "budget driver (P67): serial — one request per server call in both phases (the P1'/P7' behaviour)") if args.budget else (1 if args.batch_1 else f"batched requests in chunks of {args.chunk or 'all'} (server max_running_requests)")), "seed": args.seed,
        "server_random_seed": server.get("random_seed") if isinstance(server, dict) else None,
        "prompt_variant": {"name": "A1a-concise-thinking" if args.a1a else "stock LCB", "a1a_suffix": A1A_SUFFIX if args.a1a else None, "a1a_suffix_sha256": hashlib.sha256(A1A_SUFFIX.encode()).hexdigest() if args.a1a else None,
                           "first_prompt_sha256": hashlib.sha256(tok.decode(prompts[0]["prompt_token_ids"]).encode()).hexdigest()},
        "max_new_tokens_rule": (f"budget B = {args.budget} per request (phase 1); forced continuations <= {args.continuation_tokens}" if args.budget else ("auto = context - prompt - 64" if args.max_new_tokens == 0 else str(args.max_new_tokens))), "context": args.context,
        "thinking_budget_B": args.budget or None, "continuation_tokens": args.continuation_tokens if args.budget else None, "budget_mode": args.budget_mode if args.budget else None,
        "code_version": git_commit(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "encoding_policy": "D20: prompts = ORIGINAL token ids (no merges); only model-generated text uses merged ids; output ids decoded client-side with the patched decoder (src/tok/patch.py), never by SGLang's detokenizer (patched servers run with --skip-tokenizer-init)",
        "patch": ({"file": args.patch, "sha256": hashlib.sha256((ROOT / args.patch).read_bytes()).hexdigest() if (ROOT / args.patch).exists() else None, "m": patch.m, "mode": patch.mode, "reservoir": list(patch.reservoir) if patch.reservoir else None, "disabled": sorted(patch.disabled)} if patch else None),
        "nfe_method": "per request: spec_verify_ct (target verify steps = target forwards) and completion_tokens (committed tokens) from meta_info; without a drafter NFE_tgt = completion_tokens",
    }
    (rdir / "config.json").write_text(json.dumps(cfg, indent=2))
    say(f"start {json.dumps({k: cfg[k] for k in ('engine','part','n_problems','max_old_tokens','decoding','batch')})} spec={spec_alg}")
    t0 = time.time()
    recs = []
    if args.postprocess_only:  # P45: re-run the post-processing of a finished generation from its raw responses
        raw = [json.loads(l) for l in (rdir / "raw_responses.jsonl").read_text().splitlines() if l.strip()]
        recs = [({"question_id": r_["question_id"], "prompt_token_ids": r_["prompt_token_ids"]}, r_["response"], None) for r_ in raw]
        say(f"postprocess-only: {len(recs)} raw responses")
    elif args.budget:
        # P67: the D15 budget driver lives in src/eval/budget.py (both phases chunked; forced responses keep their output ids)
        from src.eval.budget import run_budget

        gen = lambda payload: post(f"{args.url}/generate", payload)  # noqa: E731
        res = run_budget(prompts, gen, lambda text: tok.encode(text, add_special_tokens=False), budget=args.budget, cont_tokens=args.continuation_tokens, sp=sp, chunk=args.chunk,
                         mode=args.budget_mode, n=args.n, say=say)
        recs, n_forced, budget_stats = res["recs"], res["n_forced"], res["stats"]
        budget_stats = {**budget_stats, "n_forced": n_forced, "n_requests": len(recs), "mode": args.budget_mode, "budget": args.budget, "continuation_tokens": args.continuation_tokens}
        (rdir / "budget_stats.json").write_text(json.dumps(budget_stats, indent=1))
        say(f"budget driver: forced continuations {n_forced}/{len(prompts)}; {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in budget_stats.items()})}")
    elif args.batch_1:
        for i, p in enumerate(prompts):
            for s in range(args.n):
                t1 = time.time()
                r = post(f"{args.url}/generate", {"input_ids": p["prompt_token_ids"], "sampling_params": {**sp, "max_new_tokens": per_req_cap(len(p["prompt_token_ids"]))}})
                recs.append((p, r, time.time() - t1))
                if (i + 1) % 10 == 0:
                    say(f"{i + 1}/{len(prompts)} done")
    elif False:
        pass
    else:
        flat = [p for p in prompts for s in range(args.n)]
        # batched GenerateReqInput, in chunks of --chunk requests: the server returns a chunk only when all its requests
        # finished, so smaller chunks bound what accumulates on the server side (the 151-at-once baseline was aborted by the
        # RAM watchdog after 12 min, REPORT P36)
        step = args.chunk or len(flat)
        for c0 in range(0, len(flat), step):
            chunk = flat[c0 : c0 + step]
            t1 = time.time()
            out = post(f"{args.url}/generate", {"input_ids": [p["prompt_token_ids"] for p in chunk], "sampling_params": [{**sp, "max_new_tokens": per_req_cap(len(p["prompt_token_ids"]))} for p in chunk]})
            out = out if isinstance(out, list) else [out]
            assert len(out) == len(chunk), (len(out), len(chunk))
            recs += [(p, r, None) for p, r in zip(chunk, out)]
            say(f"chunk {c0 // step + 1}: {len(chunk)} requests in {time.time() - t1:.0f} s")
    t_gen = time.time() - t0
    say(f"generation done in {t_gen:.0f} s")
    # P45: the raw engine responses are written BEFORE any post-processing (a post-processing crash must never cost the generation)
    with (rdir / "raw_responses.jsonl").open("w") as f:
        for p_, r_, _ in recs:
            f.write(json.dumps({"question_id": p_["question_id"], "prompt_token_ids": p_["prompt_token_ids"], "response": r_}, ensure_ascii=False) + "\n")
    rows = postprocess(recs, args, rdir, cfg, tok, patch, ptok, t_gen, say, spec_alg)


def postprocess(recs, args, rdir, cfg, tok, patch, ptok, t_gen, say, spec_alg=None):
    """rows + outputs.jsonl/json + custom_outputs.json + metrics.json / nfe_summary.json from (prompt, response) pairs (P5' P45)."""
    t0 = time.time() - t_gen
    rows = []
    m0_texts = {}
    if args.patch:
        m0_id = args.m0_run or f"lfm2_a0_{args.part}_ctx32k"
        mp = ROOT / "runs" / m0_id / "outputs.jsonl"
        if mp.exists():
            for l in mp.read_text().splitlines():
                if l.strip():
                    rr = json.loads(l); m0_texts[rr["question_id"]] = rr["text"]
    for p, r, _ in recs:
        mi = r["meta_info"]
        ids_out = r.get("output_ids")
        if patch is not None and ids_out is not None:
            text = ptok.decode(list(ids_out))  # client-side patched decoding (D20)
        elif ids_out is not None and not r.get("text"):
            text = tok.decode(list(ids_out), skip_special_tokens=False)
        else:
            text = r["text"]
        finish = "eos" if mi["finish_reason"]["type"] == "stop" else "length"
        n_tok = int(mi["completion_tokens"])
        verify = mi.get("spec_verify_ct")
        n_merged = int(sum(1 for t in (ids_out or []) if t in patch.seq_of)) if patch else 0
        n_expanded = len(patch.expand(list(ids_out))) if (patch and ids_out is not None) else n_tok
        opportunities = 0
        if patch and ids_out is not None:
            opportunities = int(sum(1 for t in patch.replace(patch.expand(list(ids_out))) if t in patch.seq_of))  # re-encode of the expanded ids = merge opportunities
        code = extract_code_thinking(text)
        try:
            ast.parse(code)
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        rows.append({
            "question_id": p["question_id"], "prompt_tokens": int(mi["prompt_tokens"]), "in_tokens": int(mi["prompt_tokens"]), "out_tokens": n_tok,
            "out_tokens_T0": len(tok.encode(text, add_special_tokens=False)), "out_tokens_expanded": n_expanded, "finish": finish, "truncated": finish == "length", "stop_reason": mi["finish_reason"],
            "text": text, "code": code, "syntax_ok": syntax_ok, "n_gen_ids_ge_used": None, "gen_ids": list(ids_out) if ids_out is not None else None,
            "n_merged_emitted": n_merged, "merge_opportunities": opportunities, "use_rate": (n_merged / opportunities) if opportunities else None,
            "bytes": len(text.encode("utf-8")), "bytes_per_fwd": (len(text.encode("utf-8")) / int(mi["spec_verify_ct"] if mi.get("spec_verify_ct") is not None else mi["completion_tokens"])),
            "nfe": {"spec_verify_ct": verify, "completion_tokens": n_tok, "nfe_tgt": int(verify) if verify is not None else n_tok, "tau": (n_tok / verify) if verify else None,
                    "spec_num_correct_drafts": mi.get("spec_num_correct_drafts"), "spec_num_proposed_drafts": mi.get("spec_num_proposed_drafts"), "spec_accept_rate": mi.get("spec_accept_rate"),
                    "reasoning_tokens": mi.get("reasoning_tokens"), "num_retractions": mi.get("num_retractions"), "e2e_latency_s": mi.get("e2e_latency"), "phases": mi.get("_phases")},
            **split_output(tok, text),
        })
    with (rdir / "outputs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (rdir / "outputs.json").write_text(json.dumps([{"question_id": r["question_id"], "output_list": [r["text"]], "code_list": [r["code"]]} for r in rows], indent=1, ensure_ascii=False))
    if not args.sanity_20:
        by_id = {r["question_id"]: r for r in rows}
        (rdir / "custom_outputs.json").write_text(json.dumps([{"question_id": q["question_id"], "code_list": [by_id[q["question_id"]]["code"] if q["question_id"] in by_id else ""]} for q in load_problems(args.part)], indent=1, ensure_ascii=False))
    steps = [r["out_tokens"] for r in rows]
    nfe = [r["nfe"]["nfe_tgt"] for r in rows]
    taus = [r["nfe"]["tau"] for r in rows if r["nfe"]["tau"] is not None]
    tot_tok, tot_nfe = sum(steps), sum(nfe)
    # cross-check on the first 5 prompts (P5' step 0c, patch-aware): the engine's committed-token count must equal the number of
    # returned output ids [+ 1 at EOS]; spec_verify_ct <= committed. For patched runs the text-level comparison
    # (len(tokenize(text)) vs completion_tokens) is NOT a check any more: the decoded text re-encoded by the ORIGINAL tokenizer is the
    # BPE-canonical segmentation, which can be far shorter than the ids the model actually committed (P4' R1 3312: +8,317, abc338_a:
    # +11,616 — loops of '2' / ' code' / ',' / ' and' re-encode into longer merges). It is reported as canonical_reencode_gap.
    xc = [cross_check_row(r) for r in rows[:5]]
    xc_all_ok = cross_check_ok([cross_check_row(r) for r in rows])
    budget_xc = None
    if args.budget:  # P67: budget rows are checked on the ids of both phases and on the engine's per-phase round record
        from src.eval.budget import budget_cross_check

        xb = [budget_cross_check(r) for r in rows]
        budget_xc = {"rule": "P67: per request completion_tokens == len(gen_ids) [+ 1 per phase that ended at EOS]; per phase sum(spec_correct_drafts_histogram) == spec_verify_ct; the injected closing tag of a forced request is prompt of phase 2, not a committed token (it is in the text, not in gen_ids)",
                     "n_rows": len(xb), "n_forced_rows": sum(1 for r in rows if len(r["nfe"].get("phases") or []) > 1), "ids_ok_all": all(x["ids_ok"] for x in xb), "hist_ok_all": all(x["hist_ok"] for x in xb),
                     "completion_minus_gen_ids_hist": {str(k): sum(1 for x in xb if x["completion_minus_gen_ids"] == k) for k in sorted({x["completion_minus_gen_ids"] for x in xb}, key=str)}, "first5": xb[:5]}
        xc_all_ok = xc_all_ok and budget_xc["ids_ok_all"] and budget_xc["hist_ok_all"]
    metrics = {
        "n": len(rows), "label": None, "out_tokens_mean": statistics.mean(steps), "out_tokens_median": statistics.median(steps), "out_tokens_max": max(steps), "out_tokens_total": tot_tok,
        "out_tokens_T0_total": sum(r["out_tokens_T0"] for r in rows), "in_tokens_total": sum(r["in_tokens"] for r in rows),
        "truncated_share": sum(r["truncated"] for r in rows) / len(rows), "finish_eos_share": sum(r["finish"] == "eos" for r in rows) / len(rows),
        "syntax_ok_share": sum(r["syntax_ok"] for r in rows) / len(rows), "empty_code_share": sum(1 for r in rows if not r["code"]) / len(rows),
        "no_think_end_share": sum(1 for r in rows if not r["has_think_end"]) / len(rows),
        "tok_split": {"think_total": sum(r["tok_think"] for r in rows), "prose_total": sum(r["tok_prose"] for r in rows), "code_total": sum(r["tok_code"] for r in rows),
                      "think_share": sum(r["tok_think"] for r in rows) / max(tot_tok, 1), "prose_share": sum(r["tok_prose"] for r in rows) / max(tot_tok, 1), "code_share": sum(r["tok_code"] for r in rows) / max(tot_tok, 1)},
        "wall_s_total": round(t_gen, 1), "wall_s_mean": round(t_gen / max(len(rows), 1), 3), "elapsed_s": round(time.time() - t0, 1),
        "nfe": {
            "definition": cfg["nfe_method"], "drafter": spec_alg or "none", "batch": cfg["batch"],
            "target_forwards_per_request_mean": round(statistics.mean(nfe), 2), "target_forwards_per_request_median": statistics.median(nfe), "target_forwards_total": tot_nfe,
            "tokens_per_forward_tau_mean": round(statistics.mean(taus), 4) if taus else None, "tokens_per_forward_tau_median": round(statistics.median(taus), 4) if taus else None,
            "tokens_per_forward_pooled": round(tot_tok / tot_nfe, 4) if tot_nfe else None,
            "engine_wall_s": round(t_gen, 1), "decode_tokens_per_s": round(tot_tok / t_gen, 2), "target_forwards_per_s": round(tot_nfe / t_gen, 2),
            "spec_accept_rate_mean": (statistics.mean([r["nfe"]["spec_accept_rate"] for r in rows if r["nfe"]["spec_accept_rate"] is not None]) if any(r["nfe"]["spec_accept_rate"] is not None for r in rows) else None),
            "cross_check_first5": xc, "cross_check_ok": xc_all_ok, "cross_check_rule": "P5' step 0c (patch-aware): completion_tokens == len(output_ids) [+1 at EOS] for every request and spec_verify_ct <= completion_tokens; the text-level completion_minus_text_tokens is informational (canonical BPE re-encoding of the decoded text, see canonical_reencode_gap)", "completion_tokens_include_eos": True,
        },
    }
    if budget_xc is not None:
        metrics["nfe"]["cross_check_budget"] = budget_xc
    metrics["retractions_total"] = sum(int(r["nfe"]["num_retractions"] or 0) for r in rows)
    metrics["bytes_per_fwd_mean"] = round(statistics.mean(r["bytes_per_fwd"] for r in rows), 3)
    metrics["bytes_per_fwd_pooled"] = round(sum(r["bytes"] for r in rows) / max(sum(r["nfe"]["nfe_tgt"] for r in rows), 1), 3)
    if patch is not None:  # D23: use_rate and emissions (v1 rule: an emission before the first divergence from M0 is spurious if M0's text does not contain the sequence there); D21 (P5' fix): first-emission precision + offline false-emission rate
        from src.eval.emissions import classify, first_divergence, offline_false_emission, spans_from_gen_ids, summarize

        per_answer = []
        for r in rows:
            if r["question_id"] in m0_texts and r.get("gen_ids"):
                spans, em = spans_from_gen_ids(r["gen_ids"], patch, ptok.hf)
                em = classify(em, m0_texts[r["question_id"]], first_divergence(r["text"], m0_texts[r["question_id"]]))
                r["n_spurious_emissions"] = sum(1 for e in em if e["cls"] == "spurious"); r["n_correct_emissions"] = sum(1 for e in em if e["cls"] == "correct")
                per_answer.append({"broken": False, "passes": False, "emissions": em})
        toktext = {nid: ptok.hf.decode(patch.expand([nid]), skip_special_tokens=False) for nid in patch.seq_of}
        per, tot = summarize(per_answer, patch, toktext) if per_answer else ({}, {})
        tot["answers_with_spurious"] = sum(1 for r in rows if r.get("n_spurious_emissions"))
        emitted = sum(r["n_merged_emitted"] for r in rows); opp = sum(r["merge_opportunities"] for r in rows)
        fe = tot.get("first_emission") or {}
        metrics["merged_tokens"] = {"emitted": emitted, "opportunities": opp, "use_rate_pooled": (emitted / opp) if opp else None, "use_rate_mean": (statistics.mean([r["use_rate"] for r in rows if r["use_rate"] is not None]) if any(r["use_rate"] is not None for r in rows) else None),
                                    "spurious_emissions": tot.get("spurious"), "correct_emissions": tot.get("correct"), "after_divergence": tot.get("after"),
                                    "first_emission_precision": fe.get("first_emission_precision"), "answers_with_emission": fe.get("n_answers_with_emission"), "first_correct": fe.get("first_correct"), "first_spurious": fe.get("first_spurious"), "per_token_first_spurious": fe.get("per_token_first_spurious"),
                                    "false_emission_rate": tot.get("false_emission_rate"),
                                    "spurious_rate_of_emitted": (tot.get("spurious", 0) / emitted) if emitted else None, "spurious_rate_of_emitted_note": "LEGACY (P4' D21): spurious / all emitted merged tokens; every emission after the first divergence is counted in the denominator, so a hijacked arm passed at 0.5 %. Not a criterion any more.",
                                    "answers_with_spurious": tot.get("answers_with_spurious"), "m0_run": args.m0_run or f"lfm2_a0_{args.part}_ctx32k"}
        if args.output_gate:  # (ii) offline teacher-forced false-emission rate of the exported rows (must match the patch)
            og = offline_false_emission(ROOT / args.output_gate, tokens_sha256=(cfg["patch"] or {}).get("sha256"))
            metrics["merged_tokens"]["offline_false_emission"] = og
        off = (metrics["merged_tokens"].get("offline_false_emission") or {}).get("false_emission_rate")
        metrics["d21"] = {"rule": "D21 (P5' corrected, D27): pass@1 vs A0 >= -3 pp AND steps per solve < A0 AND first-emission precision >= 0.99 AND offline teacher-forced false-emission rate <= 0.01 (when an output gate is given); legacy spurious_rate_of_emitted is reported only",
                          "first_emission_precision": fe.get("first_emission_precision"), "first_emission_ok": (fe.get("first_emission_precision") is not None and fe["first_emission_precision"] >= 0.99),
                          "offline_false_emission_rate": off, "offline_false_emission_ok": (off is not None and off <= 0.01) if off is not None else None, "pass_at_1_and_steps": "see metrics_eval.json (src/eval/metrics.py vs the A0 run)"}
        with (rdir / "outputs.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metrics["forced_continuations"] = sum(1 for r in rows if len(r["nfe"].get("phases") or []) > 1)
    if args.server_log and Path(args.server_log).exists():
        sl = Path(args.server_log).read_text(errors="ignore")
        metrics["server_log"] = {"path": args.server_log, "retract_lines": sl.count("retract"), "preempt_lines": sl.count("Preempt") + sl.count("preempt")}
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (rdir / "nfe_summary.json").write_text(json.dumps(metrics["nfe"], indent=2))
    if args.corpus:
        cdir = ROOT / "data" / "corpus_v2"
        cdir.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for k, r in enumerate(rows):
            rows_out.append({"question_id": r["question_id"], "sample": k % args.n, "text": r["text"], "token_ids": tok.encode(r["text"], add_special_tokens=False), "completion_tokens": r["out_tokens"], "spec_verify_ct": r["nfe"]["spec_verify_ct"],
                             "finish": r["finish"], "prompt_tokens": r["prompt_tokens"], "split": {kk: r[kk] for kk in ("tok_think", "tok_prose", "tok_code", "has_think_end")}})
        cpath = cdir / f"{args.corpus}.jsonl"
        with cpath.open("w") as f:
            for ro in rows_out:
                f.write(json.dumps(ro, ensure_ascii=False) + "\n")
        man = {"name": args.corpus, "part": args.part, "n_problems": len(prompts), "n_per_problem": args.n, "n_samples": len(rows), "temperature": args.temperature, "top_p": args.top_p, "server_random_seed": cfg["server_random_seed"],
               "drafter": spec_alg, "max_new_tokens_rule": cfg["max_new_tokens_rule"], "context": args.context, "truncated_share": metrics["truncated_share"], "out_tokens_total": metrics["out_tokens_total"],
               "tokens_per_forward_tau_mean": metrics["nfe"]["tokens_per_forward_tau_mean"], "tok_split": metrics["tok_split"], "model": TARGET_REPO, "revision": TARGET_REV, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "file": str(cpath.relative_to(ROOT)), "sha256": hashlib.sha256(cpath.read_bytes()).hexdigest(), "run_id": args.run_id}
        (cdir / f"{args.corpus}.manifest.json").write_text(json.dumps(man, indent=1))
        say(f"corpus written: {json.dumps({k: man[k] for k in ('file', 'n_samples', 'server_random_seed', 'truncated_share', 'tokens_per_forward_tau_mean')})}")
    say(f"done: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items() if k not in ('nfe',)})}")
    say(f"nfe: {json.dumps(metrics['nfe'])}")


if __name__ == "__main__":
    main()
