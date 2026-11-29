"""Our own generation runner for LiveCodeBench (SPEC §3.2 / §7.1).

  python src/eval/runner.py --run-id m0_dev_val --engine base --part dev_val [--limit N] [--max-old-tokens 2048]

Greedy decoding (temperature 0), reasoning off, stock LCB prompt. The answer-length limit is
counted in OLD tokens after expansion, identically for every arm. Writes runs/<run_id>/ with
config.json, outputs.jsonl (one line per problem, appended as soon as it is done -> resumable),
outputs.json (list), custom_outputs.json (stock evaluator input), metrics.json, log.txt.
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
from src.model.base import USED_IDS, BaseEngine, base_sha256  # noqa: E402


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_problems(part: str) -> list[dict]:
    path = ROOT / "data" / part / "problems.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def make_engine(spec: str, share=None):
    """'base' -> original model. 'patch:<path>' -> patched model (src/model/patched.py, E2). share=<engine> reuses its
    weights (one copy per process, P17)."""
    if spec == "base":
        return BaseEngine()
    if spec.startswith("patch:"):
        from src.model.patched import PatchedEngine

        return PatchedEngine(Path(spec.split(":", 1)[1]), share=share)
    raise ValueError(spec)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--engine", default="base")
    ap.add_argument("--part", required=True, choices=["select", "dev_edit", "dev_val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (debugging)")
    ap.add_argument("--max-old-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--a0", action="store_true", help="control A0: compact-code system prompt (SPEC E1)")
    ap.add_argument("--arm", default=None, help="arm label recorded in config.json (M0, mean, exp, stat, ridge, ed-glm, ...)")
    ap.add_argument("--subset-from-eos", default=None, help="A10 DEV-VAL-fast: generate only on the problems where this run (e.g. m0_dev_val) ended with eos")
    ap.add_argument("--redo-truncated", action="store_true", help="drop records with finish=length and regenerate them with the current --max-old-tokens (greedy prefixes are deterministic, so finished records stay valid)")
    args = ap.parse_args()

    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    log = (rdir / "log.txt").open("a")

    def say(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    problems_all = load_problems(args.part)
    problems = problems_all
    subset_qids = None
    if args.subset_from_eos:
        m0_path = ROOT / "runs" / args.subset_from_eos / "outputs.jsonl"
        subset_qids = [json.loads(l)["question_id"] for l in m0_path.read_text().splitlines() if l.strip() and json.loads(l).get("finish") == "eos"]
        problems = [q for q in problems_all if q["question_id"] in set(subset_qids)]
    if args.limit:
        problems = problems[: args.limit]
    done: dict[str, dict] = {}
    if (rdir / "outputs.jsonl").exists():
        for l in (rdir / "outputs.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["question_id"]] = r
    if args.redo_truncated and done:
        keep = {k: v for k, v in done.items() if v.get("finish") != "length"}
        dropped = len(done) - len(keep)
        with (rdir / "outputs.jsonl").open("w") as f:
            for q in problems:
                if q["question_id"] in keep:
                    f.write(json.dumps(keep[q["question_id"]], ensure_ascii=False) + "\n")
        done = {k: v for k, v in keep.items() if k in {q["question_id"] for q in problems}}
        (rdir / "log.txt").open("a").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] --redo-truncated: dropped {dropped} truncated records, kept {len(done)}\n")
    engine = make_engine(args.engine)
    patch_sha = None
    if args.engine.startswith("patch:"):
        pdir = Path(args.engine.split(":", 1)[1])
        patch_sha = sha256_file(pdir / "delta.safetensors") if (pdir / "delta.safetensors").exists() else None
    config = {
        "run_id": args.run_id, "arm": args.arm or args.run_id, "engine": args.engine, "part": args.part, "n_problems": len(problems),
        "max_old_tokens": args.max_old_tokens, "decoding": "greedy (temperature 0)", "reasoning": "off (enable_thinking=False)",
        "seed": args.seed, "base_sha256": base_sha256(), "patch_sha256": patch_sha, "code_version": git_commit(),
        "label": ("DEV-VAL-fast" if subset_qids else None), "subset": ({"rule": f"problems where {args.subset_from_eos} ended with eos", "n": len(subset_qids), "question_ids": subset_qids} if subset_qids else None),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model_dir": engine.model_dir,
        "prompt": "stock LCB (system=SYSTEM_MESSAGE_GENERIC, user=get_generic_question_template_answer)" + (" + A0 compact-code suffix" if args.a0 else ""),
    }
    (rdir / "config.json").write_text(json.dumps(config, indent=2))
    say(f"start {json.dumps({k: config[k] for k in ('engine','part','n_problems','max_old_tokens','code_version')})}; already done: {len(done)}")

    out = (rdir / "outputs.jsonl").open("a")
    t_start = time.perf_counter()
    for i, q in enumerate(problems):
        qid = q["question_id"]
        if qid in done:
            continue
        messages = lcb_messages(q, a0=args.a0)
        prompt = engine.prompt_ids(messages)
        g = engine.generate(prompt, max_old_tokens=args.max_old_tokens)
        code = extract_code_openai_chat(g["text"])
        try:
            ast.parse(code)
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        rec = {
            "question_id": qid, "platform": q["platform"], "difficulty": q["difficulty"],
            "prompt_tokens": g["prompt_tokens"], "in_tokens": g["prompt_tokens"],
            "out_tokens": g["steps"], "out_tokens_T0": g["n_old_reenc"], "out_old_expanded": g["n_old"],
            "finish": g["finish"], "truncated": g["finish"] == "length",
            "t_prefill_s": round(g["t_prefill_s"], 4), "t_decode_s": round(g["t_decode_s"], 4),
            "tok_per_s_decode": (g["steps"] - 1) / g["t_decode_s"] if g["t_decode_s"] > 0 and g["steps"] > 1 else None,
            "wall_s": round(g["t_prefill_s"] + g["t_decode_s"], 3),
            "text": g["text"], "code": code, "syntax_ok": syntax_ok,
            "gen_ids": g["gen_ids"],  # exact generated token IDs (emission positions for attribution; P19/A23)
            "n_padding_ids_emitted": sum(1 for t in g["gen_ids"] if USED_IDS <= t < USED_IDS + 250),
            "n_gen_ids_ge_used": sum(1 for t in g["gen_ids"] if t >= USED_IDS),
        }
        if hasattr(engine, "new_ids"):
            rec["n_new_ids_emitted"] = sum(1 for t in g["gen_ids"] if t in getattr(engine, "new_ids"))
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        done[qid] = rec
        if (i + 1) % 10 == 0 or i == len(problems) - 1:
            (rdir / "progress.json").write_text(json.dumps({"done": len(done), "total": len(problems), "elapsed_s": round(time.perf_counter() - t_start, 1)}))
            say(f"{len(done)}/{len(problems)} done; last: out={rec['out_tokens']} tok, {rec['tok_per_s_decode'] or 0:.1f} tok/s, finish={rec['finish']}, syntax_ok={syntax_ok}")

    recs = [done[q["question_id"]] for q in problems]
    # SPEC-format outputs + stock evaluator input (on a subset the remaining problems of the part get empty code so
    # that the stock evaluator's length assertion holds; metrics are computed on the generated subset only)
    (rdir / "outputs.json").write_text(json.dumps([{"question_id": r["question_id"], "output_list": [r["text"]], "code_list": [r["code"]]} for r in recs], indent=1, ensure_ascii=False))
    by_id = {r["question_id"]: r for r in recs}
    (rdir / "custom_outputs.json").write_text(json.dumps([{"question_id": q["question_id"], "code_list": [by_id[q["question_id"]]["code"] if q["question_id"] in by_id else ""]} for q in problems_all], indent=1, ensure_ascii=False))
    steps = [r["out_tokens"] for r in recs]
    tps = [r["tok_per_s_decode"] for r in recs if r["tok_per_s_decode"]]
    metrics = {
        "n": len(recs), "label": config.get("label"),
        "out_tokens_mean": statistics.mean(steps), "out_tokens_median": statistics.median(steps), "out_tokens_max": max(steps),
        "out_tokens_total": sum(steps),
        "out_tokens_T0_total": sum(r["out_tokens_T0"] for r in recs),
        "in_tokens_total": sum(r["in_tokens"] for r in recs),
        "truncated_share": sum(r["truncated"] for r in recs) / len(recs),
        "finish_eos_share": sum(r["finish"] == "eos" for r in recs) / len(recs),
        "syntax_ok_share": sum(r["syntax_ok"] for r in recs) / len(recs),
        "empty_code_share": sum(1 for r in recs if not r["code"]) / len(recs),
        "tok_per_s_decode_mean": statistics.mean(tps) if tps else None, "tok_per_s_decode_median": statistics.median(tps) if tps else None,
        "prefill_s_mean": statistics.mean(r["t_prefill_s"] for r in recs), "prefill_s_first": recs[0]["t_prefill_s"],
        "wall_s_total": round(sum(r["wall_s"] for r in recs), 1), "wall_s_mean": statistics.mean(r["wall_s"] for r in recs),
        "n_padding_ids_emitted_total": sum(r["n_padding_ids_emitted"] for r in recs),
        "n_gen_ids_ge_used_total": sum(r["n_gen_ids_ge_used"] for r in recs),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    if all("n_new_ids_emitted" in r for r in recs) and recs:
        metrics["n_new_ids_emitted_total"] = sum(r["n_new_ids_emitted"] for r in recs)
    # free-running false-emission metric (user request 2026-11-29): from gen_ids against M0's text at the same prefix
    try:
        from src.eval.emissions import spans_from_gen_ids, first_divergence, classify, summarize
        from src.tok.patch import TokenPatch
        if args.engine.startswith("patch:") and all(isinstance(r.get("gen_ids"), list) for r in recs) and recs:
            patch = TokenPatch.load(Path(args.engine.split(":", 1)[1]) / "tokens.json")
            hf = engine.hf
            m0_texts = {}
            mp = ROOT / "runs" / f"m0_{args.part}" / "outputs.jsonl"
            if mp.exists():
                for l in mp.read_text().splitlines():
                    if l.strip():
                        rr = json.loads(l); m0_texts[rr["question_id"]] = rr["text"]
            per_answer = []
            for q, r in zip(problems, recs):
                qid = q["question_id"]
                if qid not in m0_texts:
                    continue
                spans, em = spans_from_gen_ids(r["gen_ids"], patch, hf)
                d = first_divergence(r["text"], m0_texts[qid])
                em = classify(em, m0_texts[qid], d)
                per_answer.append({"broken": False, "passes": False, "emissions": em})
                r["n_spurious_emissions"] = sum(1 for e in em if e["cls"] == "spurious")
                r["n_correct_emissions"] = sum(1 for e in em if e["cls"] == "correct")
            if per_answer:
                toktext = {nid: hf.decode(patch.expand([nid]), skip_special_tokens=False) for nid in patch.seq_of}
                per, tot = summarize(per_answer, patch, toktext)
                tot["answers_with_spurious"] = sum(1 for r in recs if r.get("n_spurious_emissions"))
                metrics["free_running_false_emission"] = {"overall": tot, "per_token": {str(k): v for k, v in per.items()}, "positions": "exact (gen_ids)"}
                (rdir / "outputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
    except Exception as e:  # never lose a run because of the metric
        metrics["free_running_false_emission"] = {"error": f"{type(e).__name__}: {e}"}
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    say(f"done: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items()})}")


if __name__ == "__main__":
    main()
