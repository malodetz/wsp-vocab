"""P17 diagnosis: run a probe check on N probes in a FRESH process, logging RSS and MLX active/peak/cache after every
probe and every document of the fp/drift scan.   python tests/mem_diag.py --n-probes 20 [--docs K]"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def rss_gb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.strip()
    return int(out) / 1048576 if out else -1

def mem(tag):
    import mlx.core as mx
    print(f"[MEM] {tag:38s} rss={rss_gb():5.1f}GB active={mx.get_active_memory()/1e9:5.1f} peak={mx.get_peak_memory()/1e9:5.1f} cache={mx.get_cache_memory()/1e9:5.1f}", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-probes", type=int, default=20); ap.add_argument("--docs", type=int, default=0)
    ap.add_argument("--legacy-copies", action="store_true", help="P17 'before' mode: load separate copies, no cache/memory limits")
    a = ap.parse_args()
    import mlx.core as mx
    from src.model.base import BaseEngine
    from src.model.patched import PatchedEngine
    from src.probes.probes import run_probes
    mem("start")
    from src.guard import kernel as K
    if not a.legacy_copies:
        mx.set_cache_limit(K.MLX_CACHE_GB * 2**30); mx.set_memory_limit(K.KERNEL_BUDGET_GB * 2**30); print("limits: cache", K.MLX_CACHE_GB, "GB, memory", K.KERNEL_BUDGET_GB, "GB")
    base = BaseEngine(); base.model(mx.array([[1]])); mx.eval(base.model.language_model.model.embed_tokens.weight); mem("base loaded+evaluated (idle kernel)")
    t0 = time.time()
    if a.legacy_copies:
        eng = PatchedEngine("patches/statv2_std8"); eng2 = PatchedEngine("patches/statv2_std8")
    else:
        eng = PatchedEngine("patches/statv2_std8", share=base); eng2 = PatchedEngine("patches/statv2_std8", share=base)
    eng.hidden(mx.array([[1]])); mem("check engine + persistent fwd engine")
    eng2.hidden(mx.array([[1]])); mem("after both engines")
    print("load times", round(time.time()-t0,1))
    mx.reset_peak_memory()
    t0 = time.time()
    peaks = {"probe": 0.0, "doc": 0.0}
    def cb(kind, n):
        peaks[kind] = max(peaks[kind], mx.get_peak_memory() / 1e9)
        if kind == "doc" and n in (1, 2, 50, 100, 200, 300) or kind == "probe" and n in (1, 20): mem(f"{kind} {n}")
    import builtins
    r = run_probes(eng, base, "dev_edit", Path("/tmp/mem_diag_out"), 0, a.n_probes, a.docs or 1, engine_name="diag", progress_cb=cb)
    mem(f"after run_probes n={r['n_probes']} ({time.time()-t0:.0f}s)")
    mx.clear_cache(); mem("after clear_cache")
    print("RESULT", json.dumps({"n_probes": r["n_probes"], "elapsed_s": round(time.time()-t0, 1), "probe_peak_gb": round(peaks["probe"], 2), "scan_peak_gb": round(peaks["doc"], 2), "peak_gb": round(mx.get_peak_memory()/1e9, 2)}))

if __name__ == "__main__":
    main()
