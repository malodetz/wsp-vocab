"""Generation with vLLM (SPEC v2 §8 P0 / §5): M0 and drafter arms on a frozen split, NFE counted from the engine.

  .venv_vllm/bin/python src/eval/vllm_run.py --run-id m0_dev_val_vllm --part dev_val --max-tokens 4096 [--mtp] [--max-num-seqs 16]

* prompts: stock LCB messages (src/eval/prompts.lcb_messages) rendered by the tokenizer of the pinned checkpoint
  (Qwen/Qwen3.5-4B @ 851bf6e, enable_thinking=False) and passed as prompt_token_ids -> identical prompt ids to v1/MLX.
* greedy (temperature 0), seed 0, max-tokens = answer-length limit (counted like v1: generated tokens, EOS excluded).
* NFE_tgt from the engine, never from response length: a recorder around engine_core.get_output() sees every
  EngineCoreOutputs (one per engine step = one target forward) with the per-request new_token_ids and the scheduler's
  spec-decoding counters. Per request: nfe_steps = number of engine steps that committed >= 1 token for the request
  (the first of them is the prefill forward, which yields the first token); tau = committed tokens / nfe_steps. A verify
  step with zero accepted drafts still commits one token and is counted. Engine totals (all forwards, wall-clock) are
  reported separately because batching shares forwards between requests.
Writes runs/<run_id>/: config.json, outputs.jsonl (appended at the end; same fields as runner.py + nfe_*), outputs.json,
custom_outputs.json (stock evaluator input), metrics.json, nfe_steps.jsonl (one line per engine step), nfe_summary.json.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import extract_code_openai_chat, lcb_messages  # noqa: E402
from src.model.base import HF_REPO, HF_REVISION, USED_IDS  # noqa: E402

EVAL_PROMPT = "stock LCB (system=SYSTEM_MESSAGE_GENERIC, user=get_generic_question_template_answer)"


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


class StepRecorder:
    """Wraps engine_core.get_output(): one record per engine step (target forward) with the per-request committed
    tokens and the scheduler stats of that step."""

    def __init__(self, llm):
        self.ec = llm.llm_engine.engine_core
        self._orig = self.ec.get_output
        self.steps: list[dict] = []
        self.per_req: dict[str, dict] = {}

    def install(self) -> None:
        def wrapped():
            out = self._orig()
            rec = {"step": len(self.steps), "t": time.time(), "reqs": {}, "running": None, "waiting": None, "spec": None}
            for eo in out.outputs:
                n = len(eo.new_token_ids)
                if n:
                    rec["reqs"][eo.request_id] = n
                    r = self.per_req.setdefault(eo.request_id, {"first_step": rec["step"], "steps": 0, "tokens": 0, "tokens_first_step": None, "max_tokens_in_step": 0, "last_step": None})
                    r["steps"] += 1
                    r["tokens"] += n
                    if r["tokens_first_step"] is None:
                        r["tokens_first_step"] = n
                    r["max_tokens_in_step"] = max(r["max_tokens_in_step"], n)
                    r["last_step"] = rec["step"]
            ss = out.scheduler_stats
            if ss is not None:
                rec["running"], rec["waiting"] = ss.num_running_reqs, getattr(ss, "num_waiting_reqs", None)
                sd = getattr(ss, "spec_decoding_stats", None)
                if sd is not None:
                    rec["spec"] = {"num_drafts": sd.num_drafts, "num_draft_tokens": sd.num_draft_tokens, "num_accepted_tokens": sd.num_accepted_tokens}
            self.steps.append(rec)
            return out

        self.ec.get_output = wrapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--part", required=True, choices=["select", "dev_edit", "dev_val"])
    ap.add_argument("--arm", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="SPEC §7 says 0.85; on this 12 GB card Windows holds ~1 GB and the 8.56 GB model leaves no KV cache at 0.85 (P0, measured)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048, help="caps the activation peak (profiling run); prompts are ~600 tokens, 8192 left no KV cache at all")
    ap.add_argument("--enforce-eager", action="store_true", help="no CUDA graphs: saves their GPU memory on the 12 GB card at some decode speed")
    ap.add_argument("--max-num-seqs", type=int, default=16, help="concurrent sequences (batch); 1 = one request at a time")
    ap.add_argument("--mtp", action="store_true", help="native multi-token prediction: --speculative-config method=mtp, num_speculative_tokens=1")
    ap.add_argument("--num-speculative-tokens", type=int, default=1)
    ap.add_argument("--a0", action="store_true", help="A1 concise-prompt arm (P1); appended to the system message like runner.py")
    args = ap.parse_args()
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    log = (rdir / "log.txt").open("a")

    def say(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    problems = load_problems(args.part)
    if args.limit:
        problems = problems[: args.limit]
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = snapshot_download(HF_REPO, revision=HF_REVISION, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap)
    prompts = []
    for q in problems:
        msgs = lcb_messages(q, a0=args.a0)
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
        prompts.append({"question_id": q["question_id"], "prompt_token_ids": [int(i) for i in ids]})
    for p in prompts:  # sanity: the chat template yields a flat id list
        assert p["prompt_token_ids"] and isinstance(p["prompt_token_ids"][0], int)

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = None
    if args.mtp:
        spec = {"method": "mtp", "num_speculative_tokens": args.num_speculative_tokens}
    t0 = time.time()
    llm = LLM(model=HF_REPO, revision=HF_REVISION, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens, seed=0, speculative_config=spec, enable_prefix_caching=False, enforce_eager=args.enforce_eager)
    t_load = time.time() - t0
    rec = StepRecorder(llm)
    rec.install()
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=0, logprobs=None, detokenize=True)
    cfg = {
        "run_id": args.run_id, "arm": args.arm or args.run_id, "engine": "vllm", "vllm_version": vllm.__version__, "model": HF_REPO, "revision": HF_REVISION,
        "part": args.part, "n_problems": len(problems), "max_old_tokens": args.max_tokens, "decoding": "greedy (temperature 0)", "reasoning": "off (enable_thinking=False)",
        "prompt": EVAL_PROMPT + (" + A1 concise suffix" if args.a0 else ""), "prompt_ids": "chat template of the pinned tokenizer, passed as prompt_token_ids",
        "speculative_config": spec, "max_num_seqs": args.max_num_seqs, "max_num_batched_tokens": args.max_num_batched_tokens, "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization, "enforce_eager": args.enforce_eager,
        "seed": 0, "code_version": git_commit(), "model_load_s": round(t_load, 1), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nfe_method": "engine steps with >=1 committed token per request (recorder on engine_core.get_output); prefill forward = first step",
    }
    (rdir / "config.json").write_text(json.dumps(cfg, indent=2))
    say(f"start {json.dumps({k: cfg[k] for k in ('engine','part','n_problems','max_old_tokens','speculative_config','max_num_seqs','model_load_s')})}")
    t1 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p["prompt_token_ids"]) for p in prompts], sp, use_tqdm=True)
    t_gen = time.time() - t1
    say(f"generation done in {t_gen:.0f} s")
    recs = []
    for p, o in zip(prompts, outs):
        assert p["question_id"] not in {r["question_id"] for r in recs}
        toks = list(o.outputs[0].token_ids)
        text = o.outputs[0].text
        finish = "eos" if o.outputs[0].finish_reason == "stop" else "length"
        n_tok = len(toks)
        pr = rec.per_req.get(o.request_id, {"first_step": None, "steps": 0, "tokens": 0, "tokens_first_step": None, "max_tokens_in_step": 0, "last_step": None})
        code = extract_code_openai_chat(text)
        try:
            ast.parse(code)
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        q = next(qq for qq in problems if qq["question_id"] == p["question_id"])
        recs.append({
            "question_id": q["question_id"], "platform": q["platform"], "difficulty": q["difficulty"],
            "prompt_tokens": len(p["prompt_token_ids"]), "in_tokens": len(p["prompt_token_ids"]),
            "out_tokens": n_tok, "out_tokens_T0": len(tok.encode(text, add_special_tokens=False)), "out_old_expanded": n_tok,
            "finish": finish, "truncated": finish == "length", "stop_reason": o.outputs[0].stop_reason,
            "t_prefill_s": None, "t_decode_s": None, "tok_per_s_decode": None, "wall_s": round(t_gen, 3),
            "text": text, "code": code, "syntax_ok": syntax_ok, "gen_ids": toks,
            "n_padding_ids_emitted": sum(1 for t in toks if USED_IDS <= t < USED_IDS + 250), "n_gen_ids_ge_used": sum(1 for t in toks if t >= USED_IDS),
            "nfe": {"engine_first_step": pr["first_step"], "engine_last_step": pr["last_step"], "steps_with_tokens": pr["steps"], "tokens_committed": pr["tokens"], "tokens_at_first_step": pr["tokens_first_step"], "max_tokens_in_step": pr["max_tokens_in_step"], "tau": (pr["tokens"] / pr["steps"]) if pr["steps"] else None},
        })
    (rdir / "outputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
    (rdir / "outputs.json").write_text(json.dumps([{"question_id": r["question_id"], "output_list": [r["text"]], "code_list": [r["code"]]} for r in recs], indent=1, ensure_ascii=False))
    by_id = {r["question_id"]: r for r in recs}
    (rdir / "custom_outputs.json").write_text(json.dumps([{"question_id": q["question_id"], "code_list": [by_id[q["question_id"]]["code"] if q["question_id"] in by_id else ""]} for q in load_problems(args.part)], indent=1, ensure_ascii=False))
    with (rdir / "nfe_steps.jsonl").open("w") as f:
        for s in rec.steps:
            f.write(json.dumps({"step": s["step"], "n_reqs_with_tokens": len(s["reqs"]), "running": s["running"], "waiting": s["waiting"], "spec": s["spec"]}) + "\n")
    steps = [r["out_tokens"] for r in recs]
    taus = [r["nfe"]["tau"] for r in recs if r["nfe"]["tau"] is not None]
    n_engine_steps = len(rec.steps)
    spec_tot = {"num_drafts": sum((s["spec"] or {}).get("num_drafts", 0) for s in rec.steps), "num_draft_tokens": sum((s["spec"] or {}).get("num_draft_tokens", 0) for s in rec.steps), "num_accepted_tokens": sum((s["spec"] or {}).get("num_accepted_tokens", 0) for s in rec.steps)} if args.mtp else None
    tot_tokens = sum(steps)
    tot_steps = sum(r["nfe"]["steps_with_tokens"] for r in recs)
    metrics = {
        "n": len(recs), "label": None, "out_tokens_mean": statistics.mean(steps), "out_tokens_median": statistics.median(steps), "out_tokens_max": max(steps), "out_tokens_total": tot_tokens,
        "out_tokens_T0_total": sum(r["out_tokens_T0"] for r in recs), "in_tokens_total": sum(r["in_tokens"] for r in recs),
        "truncated_share": sum(r["truncated"] for r in recs) / len(recs), "finish_eos_share": sum(r["finish"] == "eos" for r in recs) / len(recs),
        "syntax_ok_share": sum(r["syntax_ok"] for r in recs) / len(recs), "empty_code_share": sum(1 for r in recs if not r["code"]) / len(recs),
        "tok_per_s_decode_mean": None, "tok_per_s_decode_median": None, "prefill_s_mean": None, "prefill_s_first": None,
        "wall_s_total": round(t_gen, 1), "wall_s_mean": round(t_gen / max(len(recs), 1), 3),
        "n_padding_ids_emitted_total": sum(r["n_padding_ids_emitted"] for r in recs), "n_gen_ids_ge_used_total": sum(r["n_gen_ids_ge_used"] for r in recs),
        "elapsed_s": round(time.time() - t0, 1),
        "nfe": {
            "definition": cfg["nfe_method"], "batching": f"max_num_seqs={args.max_num_seqs} (forwards shared between concurrent requests)",
            "engine_steps_total": n_engine_steps, "engine_steps_with_tokens": sum(1 for s in rec.steps if s["reqs"]), "engine_steps_without_tokens": sum(1 for s in rec.steps if not s["reqs"]),
            "target_forwards_per_request_mean": round(tot_steps / len(recs), 3), "target_forwards_per_request_median": statistics.median(r["nfe"]["steps_with_tokens"] for r in recs),
            "target_forwards_per_request_total": tot_steps, "tokens_per_forward_tau_mean": round(statistics.mean(taus), 4) if taus else None, "tokens_per_forward_tau_median": round(statistics.median(taus), 4) if taus else None,
            "tokens_per_forward_pooled": round(tot_tokens / tot_steps, 4) if tot_steps else None,
            "tokens_at_first_step_counts": {str(k): sum(1 for r in recs if r["nfe"]["tokens_at_first_step"] == k) for k in sorted({r["nfe"]["tokens_at_first_step"] for r in recs})},
            "engine_wall_s": round(t_gen, 1), "engine_decode_tokens_per_s": round(tot_tokens / t_gen, 2), "engine_steps_per_s": round(n_engine_steps / t_gen, 3),
            "spec_decoding_totals": spec_tot, "spec_acceptance_rate": (spec_tot["num_accepted_tokens"] / spec_tot["num_draft_tokens"]) if spec_tot and spec_tot["num_draft_tokens"] else None,
            "engine_forwards_per_committed_token": round(n_engine_steps / tot_tokens, 4) if tot_tokens else None,
        },
    }
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (rdir / "nfe_summary.json").write_text(json.dumps(metrics["nfe"], indent=2))
    say(f"done: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items() if k != 'nfe'})}")
    say(f"nfe: {json.dumps(metrics['nfe'])}")


if __name__ == "__main__":
    main()
