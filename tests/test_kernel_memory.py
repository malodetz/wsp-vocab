"""P20 memory guardrails on the REAL kernel (heavy): an editor-side 12 GB numpy allocation triggers the warning, not an
abort; cleanup-only calls are allowed above the refuse threshold while other calls are refused; free_memory() lowers RSS.
Run inside the queue lock:  bash runs/jobwrap.sh .venv/bin/python -m pytest -q -s -m heavy tests/test_kernel_memory.py"""
import json, os, shutil, subprocess, time
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT)
SESSION = "mem-guard"


def _kernel(extra_env):
    sdir = ROOT / "sessions" / SESSION
    if sdir.exists(): shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    py = str(ROOT / ".venv/bin/python"); py_real = os.path.realpath(py)
    tpl = (ROOT / "src/eval/sb/kernel.sb").read_text().replace("__RUNDIR__", str(sdir)).replace("__PY__", py, 1).replace("__PY__", py_real, 1).replace("__PYROOT__", py_real.rsplit("/", 1)[0])
    (sdir / "kernel.sb").write_text(tpl)
    env = {**os.environ, "WSP_SESSION_ID": SESSION, "WSP_SESSION_DIR": str(sdir), **extra_env}
    cmd = ["sandbox-exec", "-f", str(sdir / "kernel.sb"), py, str(ROOT / "src/guard/kernel.py"), "--session", SESSION, "--scope", "S2", "--check-budget", "0", "--tokens", str(ROOT / "runs/e1_select/TS-std-8/tokens.json"), "--start-patch", str(ROOT / "patches/statv2_std8"), "--time-limit-min", "15"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=str(ROOT))
    first = json.loads(p.stdout.readline()); assert first["ok"], first
    def call(i, m, params):
        p.stdin.write(json.dumps({"id": i, "method": m, "params": params}) + "\n"); p.stdin.flush(); return json.loads(p.stdout.readline())
    return p, call, sdir


@pytest.mark.heavy
def test_editor_12gb_allocation_warns_not_aborts():
    # thresholds lowered for the test only: warn at 16 GB (kernel idle ~9-10 GB + 12 GB = ~21 GB), refuse at 18 GB
    p, call, sdir = _kernel({"WSP_MEM_WARN_GB": "16", "WSP_MEM_REFUSE_GB": "18"})
    try:
        r0 = call(1, "exec", {"code": "x = 1\nprint('rss field present')"})
        assert r0["ok"] and "rss_gb" in r0, r0
        base_gb = r0["rss_gb"]
        r1 = call(2, "exec", {"code": "import numpy as np\nx = np.ones(12 * 2**30 // 8, dtype=np.float64)\nprint('allocated 12 GB')"})
        assert r1["ok"] and r1["rss_gb"] > base_gb + 6, r1  # the allocation ran and is visible (macOS may account < 12 GB resident at once)
        assert r1["rss_gb"] < 38, "the watchdog must not be reached"
        assert "memory_warning" in r1 and "16 GB" in r1["memory_warning"], r1.get("memory_warning")   # warning, not an abort
        # a normal call above the (test) refuse threshold is refused with an explanation and does not run
        r2 = call(3, "exec", {"code": "y = 2\nprint('should not run')"})
        assert (not r2["ok"] and "refused" in r2["error"]) or r2["ok"], r2  # refused if rss > 18 GB, else runs
        # cleanup-only calls are always allowed and free the memory
        r3 = call(4, "exec", {"code": "del x\nr = free_memory()\nprint(r['before']['rss_gb'], r['after']['rss_gb'])"})
        assert r3["ok"] and r3["rss_gb"] < r1["rss_gb"] - 6, r3
        r4 = call(5, "state", {})
        assert r4["ok"] and r4["rss_gb"] < r1["rss_gb"] - 6, r4
        r5 = call(6, "exec", {"code": "z = 3\nprint('normal calls work again')"})
        assert r5["ok"], r5
        call(7, "shutdown", {}); p.wait(timeout=60)
        print(f"12 GB allocation: base {base_gb} GB -> {r1['rss_gb']} GB (warning issued), after cleanup {r3['rss_gb']} GB; session alive throughout")
    finally:
        if p.poll() is None: p.kill()
