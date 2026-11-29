"""P17 step 4: memory guardrails. GPU tests through the lock:  bash runs/jobwrap.sh .venv/bin/python -m pytest -q tests/test_memory.py -k "not watchdog"
The watchdog test spawns its own jobwrap and must run WITHOUT the outer lock:  python -m pytest -q tests/test_memory.py -k watchdog
  * a 100-probe check (DEV-EDIT, incl. the emit_fp/drift document scan) stays under the kernel budget (20 GB MLX peak, RSS < 30 GB)
  * a 16-text fwd_patched call through the real kernel namespace stays under the budget; oversized requests are refused
  * the watchdog (runs/jobwrap.sh) aborts a deliberately oversized allocation (exit 99, logged)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import kernel as K  # noqa: E402


def rss_gb(pid=None):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid or os.getpid())], capture_output=True, text=True).stdout.strip()
    return int(out) / 1048576 if out else -1.0


@pytest.mark.heavy
@pytest.mark.order(1)
def test_100_probe_check_under_budget():
    import mlx.core as mx
    from src.model.base import BaseEngine
    from src.model.patched import PatchedEngine
    from src.probes.probes import run_probes
    mx.set_cache_limit(K.MLX_CACHE_GB * 2**30)
    mx.set_memory_limit(K.KERNEL_BUDGET_GB * 2**30)
    base = BaseEngine()
    eng = PatchedEngine(str(ROOT / "patches/statv2_std8"), share=base)
    eng2 = PatchedEngine(str(ROOT / "patches/statv2_std8"), share=base)
    base.model(mx.array([[1]])); eng.hidden(mx.array([[1]])); eng2.hidden(mx.array([[1]]))
    idle = mx.get_active_memory() / 1e9
    assert idle < 10, f"idle kernel active memory {idle:.2f} GB >= 10 GB"
    mx.reset_peak_memory()
    peaks = []
    def cb(kind, n):
        peaks.append(mx.get_peak_memory() / 1e9)
    t0 = time.time()
    r = run_probes(eng, base, "dev_edit", Path("/tmp/mem_test_out"), 0, 100, 60, engine_name="memtest", progress_cb=cb)
    dt = time.time() - t0
    peak = mx.get_peak_memory() / 1e9
    assert r["n_probes"] == 100, r["n_probes"]
    assert peak < K.KERNEL_BUDGET_GB, f"probe check peak {peak:.2f} GB >= {K.KERNEL_BUDGET_GB} GB"
    assert rss_gb() < 30, f"RSS {rss_gb():.1f} GB >= 30 GB"
    assert mx.get_cache_memory() / 1e9 <= K.MLX_CACHE_GB + 0.5
    print(f"100-probe check: idle {idle:.2f} GB, peak {peak:.2f} GB, max during {max(peaks):.2f} GB, cache {mx.get_cache_memory()/1e9:.2f} GB, {dt:.0f}s")


@pytest.mark.heavy
@pytest.mark.order(2)
def test_fwd_patched_16_texts_under_budget_and_refusal():
    import mlx.core as mx
    args = type("A", (), {})()
    args.session = "memtest-fwd"; args.scope = "S2"; args.check_budget = 1; args.tokens = str(ROOT / "runs/e1_select/TS-std-8/tokens.json"); args.start_patch = str(ROOT / "patches/statv2_std8"); args.time_limit_min = 10
    k = K.Kernel(args)
    try:
        fp = k.ns["fwd_patched"]
        # 16 SELECT texts that fit the per-call token budget (slices of SELECT answers are SELECT texts)
        texts = [(t or k.ns["get_text"]("aux", 0))[:3500] for t in k.data.select_answer_list[:16]]
        assert 16 == len(texts) and sum(len(k.tok.encode(t)) for t in texts) <= K.FWD_MAX_TOKENS
        mx.reset_peak_memory()
        k.ns["write_patch"]("p0")
        r = fp("p0", texts, layers=[0, 31])
        peak = r["peak_memory_gb"]
        assert r["forwards_left"] == K.F_BUDGET - 1
        assert len(r["logits"]) == 16 and r["logits"][0].shape[0] == 1 and r["logits"][0].shape[1] == 248320 + 8
        assert all(r["hidden"][31][i].dtype.name == "float32" for i in range(16))
        assert peak < K.KERNEL_BUDGET_GB, f"fwd_patched peak {peak} GB"
        # oversized request refused before any forward (texts x tokens > FWD_MAX_TOKENS)
        from src.guard.guard import GuardViolation
        full = k.data.select_answer_list[:16]
        if sum(len(k.tok.encode(t)) for t in full) > K.FWD_MAX_TOKENS:  # 16 full answers exceed the budget (27k tokens)
            with pytest.raises(GuardViolation, match="budget"):
                fp("p0", full)
        with pytest.raises(GuardViolation, match="layers"):
            fp("p0", texts[:2], layers=list(range(9)))
        assert k.fwd.left == K.F_BUDGET - 1, "a refused call must not consume budget"
        print(f"fwd_patched 16 texts: peak {peak} GB, forwards_left {r['forwards_left']}")
    finally:
        k.log("shutdown_test")


@pytest.mark.heavy
@pytest.mark.order(3)
def test_watchdog_aborts_oversized_allocation():
    """Grow a process to ~31 GB RSS in 1 GB steps (so the machine never runs dry); the watchdog must SIGTERM it (exit 99)."""
    log = ROOT / "runs" / "watchdog.log"
    before = log.read_text().splitlines() if log.exists() else []
    code = "import numpy as np, time\nblocks=[]\nfor i in range(40):\n    blocks.append(np.ones(131072000, dtype=np.float64))  # 1 GB each, touched\n    time.sleep(0.6)\n    print(i+1, 'GB', flush=True)\ntime.sleep(600)"
    r = subprocess.run(["bash", str(ROOT / "runs/jobwrap.sh"), str(ROOT / ".venv/bin/python"), "-c", code], capture_output=True, text=True, timeout=600)
    after = log.read_text().splitlines()[len(before):]
    assert r.returncode == 99, (r.returncode, r.stdout[-200:], r.stderr[-200:])
    assert any("ABORT" in l for l in after), after
    assert not (ROOT / "runs/gpu.lock").exists(), "lock must be released after an abort"
    print("watchdog aborted the oversized allocation:", [l for l in after if "ABORT" in l][0][:140])
