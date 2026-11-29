"""P0 vertical slice on the active backend (default torch on Linux, mlx on macOS):

  python src/model/p0_slice.py --run-id p0_slice [--n-prompts 20] [--n-answers 20] [--no-control] [--no-speed]

1. facts       : checkpoint revision, torch/transformers/fla versions, dtype, parameter count, kernels, load time, VRAM
2. token ids   : tokenizer-level reproduction on SELECT — every stored M0 answer re-encodes to exactly out_tokens_T0
                 old tokens and every SELECT prompt to exactly prompt_tokens (runs/m0_select/outputs.jsonl, v1 MLX run)
3. greedy      : greedy continuation of N SELECT prompts vs the stored M0 text (first divergence; MLX vs CUDA is not
                 expected to be bit-exact, SPEC §12) — SELECT only, nothing tuned
4. CONTROL NLL : gate 2 — mean per-token NLL over data/control.jsonl vs runs/control_nll_base.json (MLX, 2.18676)
5. speed       : gate 6 (HF path) — prefill ms and decode tok/s on SELECT prompts
Writes runs/<run-id>/slice.json. No gradients, no DEV-VAL, no TEST.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.backend import current_backend  # noqa: E402
from src.backend.serialize import to_numpy  # noqa: E402
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems  # noqa: E402
from src.model.base import BaseEngine  # noqa: E402


def first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def control_nll(engine, texts: list[str], chunk: int = 64) -> tuple[float, int]:
    """Mean per-token NLL of `texts` under `engine` (full logits; rows i predicts token i+1; fp32 logsumexp in chunks).
    Same arithmetic as src/guard/kernel.py::_control_nll (v1, MLX)."""
    tot, n = 0.0, 0
    for t in texts:
        ids = engine.old_encode(t)
        if len(ids) < 2:
            continue
        z = engine.logits(ids)
        tgt = np.asarray(ids[1:])
        for a in range(0, len(ids) - 1, chunk):
            zc = to_numpy(z[0, a : min(a + chunk, len(ids) - 1)])  # (rows, V) fp32
            zc = zc - zc.max(axis=1, keepdims=True)
            lp = zc - np.log(np.exp(zc).sum(axis=1, keepdims=True))
            tot -= float(lp[np.arange(lp.shape[0]), tgt[a : a + lp.shape[0]]].sum())
            n += lp.shape[0]
        del z
    return tot / max(n, 1), n


def ver(mod: str) -> str | None:
    try:
        return importlib.import_module(mod).__version__
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p0_slice")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--n-answers", type=int, default=20)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--model", default="qwen35", choices=["qwen35", "lfm2"], help="v1 reference (default) or the T3 testbed (SPEC §8 amendment: round trip on SELECT, CONTROL NLL reference, speed)")
    args = ap.parse_args()
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    backend = current_backend()
    from src.model.base import t3_model_dir

    model_dir = None if args.model == "qwen35" else t3_model_dir()
    out: dict = {"backend": backend, "model": args.model, "platform": platform.platform(), "python": platform.python_version()}
    # 1) facts
    t0 = time.perf_counter()
    base = BaseEngine(model_dir)
    out["load_s"] = round(time.perf_counter() - t0, 2)
    out["model_dir"] = str(base.model_dir)
    out["revision"] = getattr(base, "revision", None)
    out["load_info"] = getattr(base, "load_info", {})
    out["versions"] = {"torch": ver("torch"), "transformers": ver("transformers"), "flash_linear_attention": ver("fla"), "causal_conv1d": ver("causal_conv1d"), "triton": ver("triton")}
    if backend == "torch":
        import torch

        out["gpu"] = torch.cuda.get_device_name(0)
        out["torch_cuda"] = torch.version.cuda
        out["grad_enabled_any_param"] = bool(any(p.requires_grad for p in base.model.parameters()))
    print(json.dumps({k: out[k] for k in ("backend", "load_s", "revision", "versions")}), flush=True)
    # 2) token ids
    problems = load_problems("select")
    if args.model == "lfm2":
        # T3: no stored LFM outputs exist -> token-id ROUND TRIP on SELECT texts and a CODE-AUX sample (encode -> decode == text)
        texts = [q["question_content"] + "\n" + (q.get("starter_code") or "") for q in problems[: args.n_prompts]]
        aux = [json.loads(l)["text"] for l in (ROOT / "data" / "code_aux.jsonl").read_text().splitlines()[:20] if l.strip()]
        rt = {"n_texts": len(texts) + len(aux), "round_trip_ok": 0, "prompt_tokens_select_median": None, "failures": []}
        for t in texts + aux:
            ids = base.old_encode(t)
            if base.old_decode(ids) == t:
                rt["round_trip_ok"] += 1
            else:
                rt["failures"].append(t[:60])
        pl = [len(base.prompt_ids(lcb_messages(q))) for q in problems]
        rt["prompt_tokens_select_median"] = float(np.median(pl)); rt["prompt_tokens_select_max"] = max(pl)
        rt["prompt_tail_decoded"] = base.old_decode(base.prompt_ids(lcb_messages(problems[0]))[-6:])
        out["token_ids_select"] = rt
        div = []
        for q in problems[: args.n_answers]:  # speed sample only (no stored LFM text to compare with)
            ids = base.prompt_ids(lcb_messages(q))
            g = base.generate(ids, args.gen_tokens)
            div.append({"question_id": q["question_id"], "steps": g["steps"], "t_decode_ms_per_step": round(1000 * g["t_decode_s"] / max(g["steps"] - 1, 1), 2), "t_prefill_ms": round(1000 * g["t_prefill_s"], 1), "prompt_tokens": len(ids)})
        out["greedy_speed_sample"] = {"n": len(div), "per_problem": div}
    else:
        recs = [json.loads(l) for l in (ROOT / "runs" / "m0_select" / "outputs.jsonl").read_text().splitlines() if l.strip()]
        by_qid = {r["question_id"]: r for r in recs}
        tok = {"n_answers": 0, "answers_exact": 0, "n_prompts": 0, "prompts_exact": 0, "mismatches": []}
        for q in problems[: args.n_prompts]:
            r = by_qid.get(q["question_id"])
            if r is None:
                continue
            n_prompt = len(base.prompt_ids(lcb_messages(q)))
            n_ans = len(base.old_encode(r["text"]))
            tok["n_prompts"] += 1
            tok["n_answers"] += 1
            tok["prompts_exact"] += n_prompt == r["prompt_tokens"]
            tok["answers_exact"] += n_ans == r["out_tokens_T0"]
            if n_prompt != r["prompt_tokens"] or n_ans != r["out_tokens_T0"]:
                tok["mismatches"].append({"question_id": q["question_id"], "prompt_tokens": [n_prompt, r["prompt_tokens"]], "answer_tokens": [n_ans, r["out_tokens_T0"]]})
        out["token_ids_select"] = tok
        print(json.dumps({"token_ids_select": tok}), flush=True)
        # 3) greedy continuation vs stored M0 text (first divergence)
        div = []
        for q in problems[: args.n_answers]:
            r = by_qid.get(q["question_id"])
            if r is None:
                continue
            ids = base.prompt_ids(lcb_messages(q))
            g = base.generate(ids, args.gen_tokens)
            stored = r["text"]
            d = first_divergence(g["text"], stored)
            div.append({"question_id": q["question_id"], "div_char": d, "gen_chars": len(g["text"]), "stored_prefix_identical": stored[: len(g["text"])] == g["text"], "steps": g["steps"], "t_decode_ms_per_step": round(1000 * g["t_decode_s"] / max(g["steps"] - 1, 1), 2), "t_prefill_ms": round(1000 * g["t_prefill_s"], 1), "prompt_tokens": len(ids)})
        out["greedy_vs_stored_select"] = {"n": len(div), "identical_prefix_answers": sum(1 for x in div if x["stored_prefix_identical"]), "median_div_char": float(np.median([x["div_char"] for x in div])) if div else None, "per_problem": div}
        print(json.dumps({k: v for k, v in out["greedy_vs_stored_select"].items() if k != "per_problem"}), flush=True)
    if args.model == "lfm2":
        print(json.dumps({"token_ids_select": {k: v for k, v in out["token_ids_select"].items() if k != "failures"}}), flush=True)
    # 4) CONTROL NLL (gate 2)
    if not args.no_control:
        t1 = time.perf_counter()
        texts = [json.loads(l)["text"] for l in (ROOT / "data" / "control.jsonl").read_text().splitlines() if l.strip()]
        nll, n_tok = control_nll(base, texts)
        if args.model == "lfm2":  # T3: new reference value (the v1 MLX reference is Qwen3.5-4B's)
            ref_path = ROOT / "runs" / "p0_t3" / "control_nll_lfm2.json"
            ref = json.loads(ref_path.read_text())["control_nll_base"] if ref_path.exists() else None
            if ref is None:
                ref_path.parent.mkdir(parents=True, exist_ok=True)
                ref_path.write_text(json.dumps({"control_nll_base": nll, "model": "lfm2", "revision": getattr(base, "revision", None) or "local", "n_texts": len(texts), "n_tokens": n_tok, "dtype": "bf16", "backend": backend, "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
            out["control_nll"] = {"n_texts": len(texts), "n_tokens": n_tok, "nll": nll, "reference": ref, "delta_vs_reference": (nll - ref) if ref is not None else None, "reference_file": str(ref_path.relative_to(ROOT)), "note": "first measurement = new reference for LFM2.5-2.6B (torch bf16)", "elapsed_s": round(time.perf_counter() - t1, 1)}
        else:
            ref = json.loads((ROOT / "runs" / "control_nll_base.json").read_text())["control_nll_base"]
            out["control_nll"] = {"n_texts": len(texts), "n_tokens": n_tok, "nll": nll, "v1_mlx": ref, "delta": nll - ref, "within_0.01": abs(nll - ref) <= 0.01, "elapsed_s": round(time.perf_counter() - t1, 1)}
        print(json.dumps(out["control_nll"]), flush=True)
    # 5) speed (HF path)
    if not args.no_speed:
        out["speed_hf_path"] = {"decode_ms_per_step_median": float(np.median([x["t_decode_ms_per_step"] for x in div])) if div else None, "prefill_ms_median": float(np.median([x["t_prefill_ms"] for x in div])) if div else None, "prompt_tokens_median": float(np.median([x["prompt_tokens"] for x in div])) if div else None}
        print(json.dumps(out["speed_hf_path"]), flush=True)
    out["peak_vram_gb"] = getattr(base, "vram_peak_gb", lambda: None)()
    (rdir / "slice.json").write_text(json.dumps(out, indent=2, default=str))
    print("written", rdir / "slice.json")


if __name__ == "__main__":
    main()
