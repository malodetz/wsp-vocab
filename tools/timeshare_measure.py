"""Time-sharing cost measurement for editor sessions on the 12 GB card (v2 P1′ item 4, design note only — no sessions).

  bash runs/jobwrap.sh .venv/bin/python tools/timeshare_measure.py --model lfm2

The kernel holds one copy of the target (torch engine); the mini-check needs an SGLang server (target + drafter +
KV cache ≈ 11 GB) — both do not fit. Options measured here: (a) move the kernel model to CPU RAM before a mini-check and
back after (parameters only; 5.6 GB over PCIe/WDDM); (b) keep the model on GPU and drop the SGLang memory fraction
(not feasible: 1.22 GB free at 0.80 already); (c) run mini-checks with the torch engine (no second copy; no DSpark
NFE in the mini). Reports VRAM (torch counters), swap times, and the forward-speed right after the swap-back.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def vram() -> dict:
    import torch

    return {"allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 2), "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lfm2")
    ap.add_argument("--out", default="runs/p1/timeshare_measure.json")
    args = ap.parse_args()
    from src.model.base import BaseEngine, t3_model_dir

    t = time.perf_counter()
    base = BaseEngine(None if args.model == "qwen35" else t3_model_dir())
    out = {"model": args.model, "load_s": round(time.perf_counter() - t, 2), "after_load": vram()}
    ids = base.old_encode("def f(n):\n    return n * 2\n")
    g = base.generate(ids, 32)
    out["decode_ms_per_step_before"] = round(1000 * g["t_decode_s"] / max(g["steps"] - 1, 1), 2)
    # (a) swap to CPU and back, parameters only (buffers stay tiny)
    t = time.perf_counter()
    base.model.to("cpu")
    import torch

    torch.cuda.synchronize()
    out["to_cpu_s"] = round(time.perf_counter() - t, 2)
    torch.cuda.empty_cache()
    out["after_to_cpu"] = vram()
    t = time.perf_counter()
    base.model.to("cuda")
    torch.cuda.synchronize()
    out["to_cuda_s"] = round(time.perf_counter() - t, 2)
    out["after_to_cuda"] = vram()
    g = base.generate(ids, 32)
    out["decode_ms_per_step_after"] = round(1000 * g["t_decode_s"] / max(g["steps"] - 1, 1), 2)
    out["round_trip_s"] = round(out["to_cpu_s"] + out["to_cuda_s"], 2)
    out["note"] = "parameters only (5.6 GB) over the WDDM/WSL path; the SGLang server for a mini-check needs ~11 GB (5.60 + 0.65 weights + KV + graphs, 1.22 GB free at 0.80), so the kernel model must leave the GPU entirely during a mini-check"
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
