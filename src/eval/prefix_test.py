"""P5' step 3 generation test on SGLang (SPEC §8 amendment 2026-12-01, D31): input role only.

  .venv/bin/python src/eval/prefix_test.py --run-id p5_prefix40 --tokens runs/p5/input_gate/tokens_surviving.json --corpus p5_select_greedy --split runs/p5/split.json
                                         [--n 40] [--prefix 2048] [--total 8192] [--url http://127.0.0.1:30000]

The server must run the DISABLED export of the surviving set (tools/rows_t3.py --disable-all -> tools/export_t3.py --untie), so the
kept tokens are readable as input but never produced (their output rows are the original reservoir rows). For the first n HOLD
problems (split order) whose greedy answer has >= --prefix generated tokens: prefix = prompt ids + first --prefix generated ids;
pass A ('base') sends the prefix with original ids, pass B ('merged') re-encodes the generated part with the kept merges (D20);
both continue greedy to --total generated tokens. Per problem: continuation ids, first-divergence length (tokens after the prefix),
8-gram repetition share of the continuation, pass@1 of the full text (stock evaluator on runs/<run-id>/{base,merged}).
D31 pass: pass@1(merged) >= pass@1(base) - 10 pp AND median 8-gram repetition share(merged) <= base + 0.05.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.sglang_run import git_commit, get, post  # noqa: E402
from src.gates.common import load_select_greedy, load_split  # noqa: E402
from src.tok.patch import PatchedTokenizer, TokenPatch  # noqa: E402


def ngram_repetition_share(ids: list[int], n: int = 8) -> float:
    if len(ids) < n + 1:
        return 0.0
    c = Counter(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    return sum(v for v in c.values() if v > 1) / (len(ids) - n + 1)


def first_div_ids(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p5_prefix40")
    ap.add_argument("--tokens", required=True, help="surviving set (replace-mode tokens.json); its merges build the 'merged' prefix")
    ap.add_argument("--corpus", default="p5_select_greedy")
    ap.add_argument("--split", default="runs/p5/split.json")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--prefix", type=int, default=2048)
    ap.add_argument("--total", type=int, default=8192)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--batch-1", action="store_true")
    ap.add_argument("--chunk", type=int, default=8)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    from src.model.base import t3_model_dir

    snap = t3_model_dir()
    tok = AutoTokenizer.from_pretrained(snap)
    patch = TokenPatch.load(ROOT / args.tokens)
    from tokenizers import Tokenizer as _Tok

    ptok = PatchedTokenizer(_Tok.from_file(str(Path(snap) / "tokenizer.json")), patch)
    docs = {d["qid"]: d for d in load_select_greedy(ROOT / "runs" / args.corpus)}
    sp = load_split(ROOT / args.split)
    hold = [q for q in sp["order"] if q in set(sp["HOLD"])]
    probs = []
    for q in hold:
        if len(probs) >= args.n:
            break
        d = docs[q]
        if d["n_gen"] >= args.prefix and d["finish"] in ("eos", "length"):
            probs.append(q)
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    log = (rdir / "log.txt").open("a")

    def say(m):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    server = get(f"{args.url}/get_server_info")
    cfg = {"run_id": args.run_id, "part": "select", "test": "P5' step 3 input-role generation test (D31)", "server_info": {k: server.get(k) for k in ("speculative_algorithm", "speculative_draft_model_path", "context_length", "mem_fraction_static", "max_running_requests", "skip_tokenizer_init")},
           "model": "LiquidAI/LFM2.5-2.6B", "revision": "7141b56cd4650af95c7c7b86983443aed050c96a", "corpus": args.corpus, "split": {"seed": sp["seed"], "rule": "first n HOLD problems (split order) with >= prefix generated tokens"},
           "problems": probs, "n": len(probs), "prefix_tokens": args.prefix, "total_generated_tokens": args.total, "decoding": "greedy (temperature 0)", "encoding_policy": "D20: prompt = chat template ids + first <prefix> generated ids (base pass) or their merged re-encoding (merged pass); outputs decoded client-side with the patched decoder",
           "patch": {"file": args.tokens, "sha256": hashlib.sha256((ROOT / args.tokens).read_bytes()).hexdigest(), "m": patch.m, "disabled": sorted(patch.disabled)}, "code_version": git_commit(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (rdir / "config.json").write_text(json.dumps(cfg, indent=2))
    say(f"start: {len(probs)} problems, prefix {args.prefix}, total {args.total}, m={patch.m}")
    max_new = args.total - args.prefix
    results = {}
    for mode in ("base", "merged"):
        mdir = rdir / mode; mdir.mkdir(exist_ok=True)
        reqs = []
        for q in probs:
            d = docs[q]
            gen = d["ids"][d["prompt_len"]:]
            g = gen[: args.prefix]
            g_eff = patch.replace(g) if mode == "merged" else list(g)
            reqs.append({"question_id": q, "prompt_token_ids": d["ids"][: d["prompt_len"]] + g_eff, "prefix_len": len(d["ids"][: d["prompt_len"]] + g_eff), "n_merged_in_prefix": (len(g) - len(g_eff))})
        recs = []
        t0 = time.time()
        if args.batch_1:
            for r in reqs:
                out = post(f"{args.url}/generate", {"input_ids": r["prompt_token_ids"], "sampling_params": {"temperature": 0, "max_new_tokens": max_new}})
                recs.append((r, out)); say(f"{mode}: {len(recs)}/{len(reqs)}")
        else:
            for c0 in range(0, len(reqs), args.chunk):
                chunk = reqs[c0:c0 + args.chunk]
                out = post(f"{args.url}/generate", {"input_ids": [r["prompt_token_ids"] for r in chunk], "sampling_params": [{"temperature": 0, "max_new_tokens": max_new} for _ in chunk]})
                out = out if isinstance(out, list) else [out]
                recs += list(zip(chunk, out)); say(f"{mode}: chunk {c0 // args.chunk + 1} done ({time.time() - t0:.0f} s)")
        rows = []
        for r, o in recs:
            mi = o["meta_info"]; ids_out = list(o.get("output_ids") or [])
            cont_text = ptok.decode(ids_out) if ids_out else (o.get("text") or "")
            prefix_text = tok.decode(r["prompt_token_ids"], skip_special_tokens=False)
            full = prefix_text + cont_text
            from src.eval.sglang_run import extract_code_thinking

            code = extract_code_thinking(full)
            rows.append({"question_id": r["question_id"], "mode": mode, "prefix_len": r["prefix_len"], "n_merged_in_prefix": r["n_merged_in_prefix"], "continuation_ids": ids_out, "continuation_text": cont_text, "text": full, "code": code,
                         "out_tokens": int(mi["completion_tokens"]), "finish": "eos" if mi["finish_reason"]["type"] == "stop" else "length", "spec_verify_ct": mi.get("spec_verify_ct"),
                         "rep8": ngram_repetition_share(ids_out), "n_reservoir_ids_in_continuation": sum(1 for t in ids_out if t >= 125018)})
        (mdir / "outputs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        (mdir / "outputs.json").write_text(json.dumps([{"question_id": x["question_id"], "output_list": [x["text"]], "code_list": [x["code"]]} for x in rows], indent=1, ensure_ascii=False))
        # the stock evaluator needs every question of the part: empty code for the others
        from src.eval.sglang_run import load_problems

        by_id = {x["question_id"]: x for x in rows}
        (mdir / "custom_outputs.json").write_text(json.dumps([{"question_id": q["question_id"], "code_list": [by_id[q["question_id"]]["code"] if q["question_id"] in by_id else ""]} for q in load_problems("select")], indent=1, ensure_ascii=False))
        (mdir / "config.json").write_text(json.dumps({**cfg, "mode": mode, "n": len(rows)}, indent=2))
        results[mode] = rows
        say(f"{mode} done: mean continuation tokens {statistics.mean(x['out_tokens'] for x in rows):.0f}, reservoir ids emitted {sum(x['n_reservoir_ids_in_continuation'] for x in rows)}")
    b, m = {x["question_id"]: x for x in results["base"]}, {x["question_id"]: x for x in results["merged"]}
    comp = []
    for q in probs:
        x, y = b[q], m[q]
        comp.append({"question_id": q, "n_merged_in_prefix": y["n_merged_in_prefix"], "first_div_tokens": first_div_ids(x["continuation_ids"], y["continuation_ids"]), "cont_len_base": len(x["continuation_ids"]), "cont_len_merged": len(y["continuation_ids"]),
                     "rep8_base": x["rep8"], "rep8_merged": y["rep8"], "finish_base": x["finish"], "finish_merged": y["finish"], "nfe_base": x["spec_verify_ct"], "nfe_merged": y["spec_verify_ct"]})
    res = {"n": len(comp), "first_div_tokens_median": statistics.median(c["first_div_tokens"] for c in comp), "first_div_tokens_mean": statistics.mean(c["first_div_tokens"] for c in comp),
           "identical_continuation": sum(1 for c in comp if c["first_div_tokens"] >= min(c["cont_len_base"], c["cont_len_merged"])), "rep8_median_base": statistics.median(c["rep8_base"] for c in comp), "rep8_median_merged": statistics.median(c["rep8_merged"] for c in comp),
           "rep8_mean_base": statistics.mean(c["rep8_base"] for c in comp), "rep8_mean_merged": statistics.mean(c["rep8_merged"] for c in comp), "truncated_base": sum(c["finish_base"] == "length" for c in comp), "truncated_merged": sum(c["finish_merged"] == "length" for c in comp),
           "nfe_base_total": sum(c["nfe_base"] or 0 for c in comp), "nfe_merged_total": sum(c["nfe_merged"] or 0 for c in comp), "merged_tokens_in_prefix_total": sum(c["n_merged_in_prefix"] for c in comp),
           "pass_rule": "pass@1(merged) >= pass@1(base) - 10 pp AND median rep8(merged) <= base + 0.05 (pass@1 filled in by src/eval/prefix_test_score.py after the evaluator)", "per_problem": comp}
    (rdir / "compare.json").write_text(json.dumps(res, indent=1))
    say("done: " + json.dumps({k: v for k, v in res.items() if k != "per_problem"}))


if __name__ == "__main__":
    main()
