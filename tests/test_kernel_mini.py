"""P19: real-kernel mini check end to end (2 problems) through the SANDBOXED kernel, with the stock evaluator run from
OUTSIDE the kernel exactly as ext/wsp-editor/editor.ts does; and the sandbox denying process creation to the kernel tree.
Run through the lock:  bash runs/jobwrap.sh .venv/bin/python -m pytest -q -s tests/test_kernel_mini.py"""
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SESSION = "mini-e2e"


def _profile(sdir: Path) -> Path:
    """The kernel profile exactly as editor.ts renders it."""
    py = str(ROOT / ".venv/bin/python")
    py_real = os.path.realpath(py)
    tpl = (ROOT / "src/eval/sb/kernel.sb").read_text().replace("__RUNDIR__", str(sdir))
    tpl = tpl.replace("__PY__", py, 1).replace("__PY__", py_real, 1).replace("__PYROOT__", py_real.rsplit("/", 1)[0])
    p = sdir / "kernel.sb"
    p.write_text(tpl)
    return p


@pytest.mark.heavy
def test_mini_check_end_to_end_under_sandbox():
    sdir = ROOT / "sessions" / SESSION
    if sdir.exists():
        import shutil
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    prof = _profile(sdir)
    env = {**os.environ, "WSP_SESSION_ID": SESSION, "WSP_SESSION_DIR": str(sdir), "WSP_MINI_LIMIT": "2", "WSP_CHECK_DURATIONS": (ROOT / "runs/check_durations.json").read_text()}
    cmd = ["sandbox-exec", "-f", str(prof), str(ROOT / ".venv/bin/python"), str(ROOT / "src/guard/kernel.py"), "--session", SESSION, "--scope", "S2", "--check-budget", "2", "--tokens", str(ROOT / "runs/e1_select/TS-std-8/tokens.json"), "--start-patch", str(ROOT / "patches/statv2_std8"), "--time-limit-min", "20"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(sdir / "kernel_stderr.log", "w"), text=True, env=env, cwd=str(ROOT))
    try:
        first = json.loads(p.stdout.readline())
        assert first["ok"], first

        def call(i, m, params):
            p.stdin.write(json.dumps({"id": i, "method": m, "params": params}) + "\n"); p.stdin.flush(); return json.loads(p.stdout.readline())

        r = call(1, "exec", {"code": "p0 = write_patch('p0')\nprint(p0['scope'])"})
        assert r["ok"], r
        # the sandbox must deny process creation from inside the kernel tree (editor escapes included)
        r = call(2, "exec", {"code": "import subprocess"})
        assert not r["ok"] and "guard" in r["error"], r  # static guard first
        t0 = time.time()
        r = call(3, "check", {"patch_path": "p0", "kind": "mini"})
        assert r.get("pending_eval") and r.get("n_generated") == 2, r
        assert r["checks_left"] == 2, "mini must not be charged before the evaluator ran"
        ev = subprocess.run(["bash", str(ROOT / "src/eval/evaluate.sh"), r["pending_eval"], "12", "6"], capture_output=True, text=True, cwd=str(ROOT))
        assert (Path(r["pending_eval"]) / "custom_outputs_codegeneration_output_eval_all.json").exists(), ev.stdout[-300:] + ev.stderr[-300:]
        r2 = call(4, "eval_mini", {"run_dir": r["pending_eval"]})
        m = r2.get("metrics") or {}
        assert r2["ok"] and r2["checks_left"] == 1 and m.get("n") == 2 and "pass@1" in m and "m0_pass@1_mini" in m, r2
        print(f"mini e2e: {time.time()-t0:.0f}s, metrics {dict((k, m.get(k)) for k in ('n','pass@1','m0_pass@1_mini','use_rate','saving_vs_M0'))}, peak {r2.get('peak_memory_gb')}")
        call(5, "shutdown", {})
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()


@pytest.mark.heavy
def test_kernel_sandbox_denies_fork_exec():
    """A python process under the kernel profile cannot fork or exec anything but itself."""
    sdir = ROOT / "sessions" / "sb-fork-test"
    sdir.mkdir(parents=True, exist_ok=True)
    prof = _profile(sdir)
    code = "import subprocess, os, sys\ntry:\n    r = subprocess.run(['/bin/echo', 'x'], capture_output=True, text=True); print('EXEC OK (bad):', r.returncode)\nexcept Exception as e:\n    print('exec denied (good):', type(e).__name__)\ntry:\n    pid = os.fork(); print('FORK OK (bad)', pid); os._exit(0) if pid == 0 else None\nexcept Exception as e:\n    print('fork denied (good):', type(e).__name__)\n"
    r = subprocess.run(["sandbox-exec", "-f", str(prof), str(ROOT / ".venv/bin/python"), "-c", code], capture_output=True, text=True)
    assert "exec denied (good)" in r.stdout and "FORK OK" not in r.stdout and "EXEC OK" not in r.stdout, (r.stdout, r.stderr)
