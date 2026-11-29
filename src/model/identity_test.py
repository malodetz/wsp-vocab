"""SPEC §6.1 identity test: PatchedEngine with an empty patch vs the original model (P0 gate 1).

  python src/model/identity_test.py [--n-logits 50] [--prefix-tokens 128] [--n-texts 50] [--max-old-tokens 128] [--run-id e2_identity]

Backend-agnostic (WSP_BACKEND, default torch on Linux / mlx on macOS). The patched engine shares the base weights
(one copy in memory, as the kernel and the checks do). Gate: on N SELECT prompts the logits of the first
`--prefix-tokens` positions are compared at EVERY position (v1 compared the last position only): max |Δlogit| == 0
in the model dtype, plus identical greedy token sequences for `--n-texts` prompts x `--max-old-tokens`.
Writes runs/<run-id>/metrics.json (read by ext/wsp-editor/preflight.sh).
"""
from __future__ import annotations

import argparse
import json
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
from src.model.build_patch import write_patch  # noqa: E402
from src.model.patched import PatchedEngine  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def vram_peak_gb(engine) -> float | None:
    try:
        return round(engine.vram_peak_gb(), 3)
    except AttributeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-logits", type=int, default=50, help="prompts whose prefix logits are compared at every position")
    ap.add_argument("--prefix-tokens", type=int, default=128)
    ap.add_argument("--n-texts", type=int, default=50)
    ap.add_argument("--max-old-tokens", type=int, default=128)
    ap.add_argument("--run-id", default="e2_identity")
    ap.add_argument("--model", default="qwen35", choices=["qwen35", "lfm2"], help="v1 reference (default) or the T3 testbed")
    args = ap.parse_args()
    backend = current_backend()
    from src.model.base import HF_REPO, t3_model_dir

    model_dir = None if args.model == "qwen35" else t3_model_dir()
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    empty = ROOT / "patches" / "empty"
    if not (empty / "manifest.json").exists():
        write_patch(empty, TokenPatch(), np.zeros((0, 2560), dtype=np.float32), None, None, "S1", author="orchestrator:empty")
    t0 = time.perf_counter()
    base = BaseEngine(model_dir)
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    pe = PatchedEngine(empty, share=base)
    assert pe.m == 0
    t_patched = time.perf_counter() - t1
    problems = load_problems("select")
    # 1) logits at every position of the prefix
    max_diff, max_abs_logit, n_pos = 0.0, 0.0, 0
    per_prompt = []
    for q in problems[: args.n_logits]:
        ids = base.prompt_ids(lcb_messages(q))[: args.prefix_tokens]
        a = to_numpy(base.logits(ids))[0]          # (T, V) fp32 from bf16
        b = to_numpy(pe.logits(ids))[0]
        d = float(np.abs(a - b).max())
        max_diff = max(max_diff, d)
        max_abs_logit = max(max_abs_logit, float(np.abs(a).max()))
        n_pos += a.shape[0]
        per_prompt.append(d)
        del a, b
    # 2) greedy texts
    same, total_tok, n = 0, 0, 0
    for q in problems[: args.n_texts]:
        ids = base.prompt_ids(lcb_messages(q))
        g0 = base.generate(ids, args.max_old_tokens)
        g1 = pe.generate(ids, args.max_old_tokens)
        same += g0["gen_ids"] == g1["gen_ids"]
        total_tok += g0["steps"]
        n += 1
    info = {"backend": backend, "model": args.model, "base_load_s": round(t_load, 2), "patched_construct_s": round(t_patched, 2)}
    info.update({k: v for k, v in getattr(base, "load_info", {}).items() if isinstance(v, (str, int, float, bool))})
    metrics = {
        "backend": backend, "model": args.model, "model_dir": str(base.model_dir), "revision": getattr(base, "revision", None), "shared_weights": True,
        "n_prompts_logits": args.n_logits, "prefix_tokens": args.prefix_tokens, "positions_compared": n_pos,
        "max_abs_logit_diff_bf16": max_diff, "max_abs_logit": max_abs_logit, "max_abs_logit_diff_per_prompt": per_prompt,
        "n_texts": n, "identical_token_sequences": same, "tokens_compared": total_tok, "max_old_tokens": args.max_old_tokens,
        "passed": max_diff == 0.0 and same == n, "elapsed_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": vram_peak_gb(base), "info": info,
    }
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "max_abs_logit_diff_per_prompt"}))


if __name__ == "__main__":
    main()
