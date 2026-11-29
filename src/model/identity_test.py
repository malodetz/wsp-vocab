"""SPEC §6.1 identity test: PatchedEngine with an empty patch vs the original model.

  python src/model/identity_test.py [--n-logits 20] [--n-texts 50] [--max-old-tokens 128] [--run-id e2_identity]

Writes runs/<run-id>/metrics.json. Gate: max |Δlogits| == 0 (bf16) and identical texts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems  # noqa: E402
from src.model.base import BaseEngine  # noqa: E402
from src.model.build_patch import write_patch  # noqa: E402
from src.model.patched import PatchedEngine  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-logits", type=int, default=20)
    ap.add_argument("--n-texts", type=int, default=50)
    ap.add_argument("--max-old-tokens", type=int, default=128)
    ap.add_argument("--run-id", default="e2_identity")
    args = ap.parse_args()
    rdir = ROOT / "runs" / args.run_id
    rdir.mkdir(parents=True, exist_ok=True)
    empty = ROOT / "patches" / "empty"
    if not (empty / "manifest.json").exists():
        write_patch(empty, TokenPatch(), np.zeros((0, 2560), dtype=np.float32), None, None, "S1", author="orchestrator:empty")
    base = BaseEngine()
    pe = PatchedEngine(empty)
    assert pe.m == 0
    problems = load_problems("select")
    t0 = time.perf_counter()
    # 1) logits on prompts
    max_diff, max_abs_logit = 0.0, 0.0
    for q in problems[: args.n_logits]:
        ids = base.prompt_ids(lcb_messages(q))
        a = base.model(mx.array([ids]))[:, -1, :].astype(mx.float32)
        b = pe.logits(mx.array([ids]))[:, -1, :].astype(mx.float32)
        mx.eval(a, b)
        max_diff = max(max_diff, float(mx.abs(a - b).max()))
        max_abs_logit = max(max_abs_logit, float(mx.abs(a).max()))
    argmax_mismatch = 0
    # 2) greedy texts
    same, total_tok, n = 0, 0, 0
    for q in problems[: args.n_texts]:
        ids = base.prompt_ids(lcb_messages(q))
        g0 = base.generate(ids, args.max_old_tokens)
        g1 = pe.generate(ids, args.max_old_tokens)
        same += g0["gen_ids"] == g1["gen_ids"]
        total_tok += g0["steps"]
        n += 1
    metrics = {
        "n_prompts_logits": args.n_logits, "max_abs_logit_diff_bf16": max_diff, "max_abs_logit": max_abs_logit,
        "n_texts": n, "identical_token_sequences": same, "tokens_compared": total_tok, "max_old_tokens": args.max_old_tokens,
        "passed": max_diff == 0.0 and same == n, "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
