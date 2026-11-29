"""v2 P0: memory guardrails ported from macOS to Linux — thresholds derive from MemTotal in one module
(src/guard/meminfo.py) that both src/guard/kernel.py and runs/jobwrap.sh read. Model-free, stdlib-only."""
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import meminfo as M  # noqa: E402

JOBWRAP = ROOT / "runs" / "jobwrap.sh"


def test_defaults_derive_from_mem_total():
    t = M.thresholds(24.0, environ={})
    assert t["warn_gb"] == pytest.approx(0.70 * 24.0)
    assert t["refuse_gb"] == pytest.approx(0.80 * 24.0)
    assert t["abort_gb"] == pytest.approx(0.90 * 24.0)
    assert t["floor_gb"] == pytest.approx(0.10 * 24.0)
    assert t["source"] == {} and t["mem_total_gb"] == 24.0


def test_env_overrides_each_threshold():
    env = {"WSP_MEM_WARN_GB": "5", "WSP_MEM_REFUSE_GB": "6.5", "WSP_WATCHDOG_ABORT_GB": "7", "WSP_MEM_FREE_FLOOR_GB": "1"}
    t = M.thresholds(24.0, environ=env)
    assert (t["warn_gb"], t["refuse_gb"], t["abort_gb"], t["floor_gb"]) == (5.0, 6.5, 7.0, 1.0)
    assert t["source"] == {"warn_gb": "WSP_MEM_WARN_GB", "refuse_gb": "WSP_MEM_REFUSE_GB", "abort_gb": "WSP_WATCHDOG_ABORT_GB", "floor_gb": "WSP_MEM_FREE_FLOOR_GB"}
    # an empty override means "not set"
    assert M.thresholds(24.0, environ={"WSP_MEM_WARN_GB": ""})["source"] == {}


@pytest.mark.parametrize("mem_total", [8, 15.5, 23.5, 24, 32, 48, 64])
def test_thresholds_are_ordered_and_below_total(mem_total):
    t = M.thresholds(mem_total, environ={})
    assert 0 < t["floor_gb"] < t["warn_gb"] < t["refuse_gb"] < t["abort_gb"] <= mem_total


def test_inconsistent_or_invalid_values_are_rejected():
    with pytest.raises(ValueError, match="not a number"):
        M.thresholds(24.0, environ={"WSP_MEM_WARN_GB": "twenty"})
    with pytest.raises(ValueError, match="positive finite"):
        M.thresholds(24.0, environ={"WSP_WATCHDOG_ABORT_GB": "-1"})
    with pytest.raises(ValueError, match="inconsistent"):
        M.thresholds(24.0, environ={"WSP_MEM_WARN_GB": "30"})  # warn above the default abort (21.6)


def test_host_facts_are_measured_not_assumed():
    total, avail, rss = M.mem_total_gb(), M.mem_available_gb(), M.rss_gb()
    assert total > 0 and 0 < rss < total
    assert 0 < avail <= total * 1.01
    # the kernel module reads the same numbers and exposes the same thresholds
    import importlib

    K = importlib.import_module("src.guard.kernel")
    assert K.MEM_TOTAL_GB == pytest.approx(total)
    assert K.MEM_WARN_GB == pytest.approx(M.thresholds()["warn_gb"])
    assert K.WATCHDOG_ABORT_GB == pytest.approx(M.thresholds()["abort_gb"])


def test_cli_sh_output_is_sourceable_by_bash():
    out = subprocess.check_output([sys.executable, "-m", "src.guard.meminfo", "--sh"], cwd=ROOT, text=True)
    vals = {}
    for line in out.strip().splitlines():
        k, v = line.split("=", 1)
        vals[k] = float(v)
    assert set(vals) == {"WSP_MEM_TOTAL_GB", "WSP_MEM_WARN_GB", "WSP_MEM_REFUSE_GB", "WSP_WATCHDOG_ABORT_GB", "WSP_MEM_FREE_FLOOR_GB"}
    t = M.thresholds()
    assert vals["WSP_WATCHDOG_ABORT_GB"] == pytest.approx(t["abort_gb"], abs=0.01)
    assert vals["WSP_MEM_FREE_FLOOR_GB"] == pytest.approx(t["floor_gb"], abs=0.01)
    assert " " not in out.strip()  # safe inside eval "$( ... )"
    js = subprocess.check_output([sys.executable, "-m", "src.guard.meminfo"], cwd=ROOT, text=True)
    assert '"platform"' in js and '"abort_gb"' in js


def test_kernel_brief_is_backend_aware_and_has_no_hardcoded_numbers():
    import importlib

    K = importlib.import_module("src.guard.kernel")
    doc = K.ENVIRONMENT_DOC["objects"]["free_memory()"]
    assert "MLX" in doc and "torch.cuda.empty_cache()" in doc and "VRAM" in doc
    assert "28 GB" not in doc and "38 GB" not in doc and f"{K.MEM_WARN_GB:.1f} GB" in doc
    assert "0.70/0.80/0.90" in doc


def test_shell_wrappers_share_the_source_of_truth():
    for sh in (JOBWRAP, ROOT / "runs" / "rss_sampler.sh"):
        text = sh.read_text()
        assert "/proc/meminfo" in text and "MemAvailable" in text, sh
        assert "vm_stat" in text and "hw.pagesize" in text, sh  # the Darwin fallback is kept
    jw = JOBWRAP.read_text()
    assert "src.guard.meminfo --sh" in jw
    assert "r>38" not in jw and "f<6" not in jw and "38GB" not in jw  # the v1 literals are gone
    assert "WSP_WATCHDOG_ABORT_GB" in jw and "WSP_MEM_FREE_FLOOR_GB" in jw
    assert "WSP_JOBWRAP_LOG" in jw  # tests must not write the tracked runs/watchdog.log
    subprocess.run(["bash", "-n", str(JOBWRAP)], check=True)


def test_jobwrap_runs_a_trivial_job_on_this_host(tmp_path):
    """End to end on Linux: lock, threshold derivation, MemAvailable polling, exit code and log line. Skipped while a
    real GPU job holds the lock."""
    if (ROOT / "runs" / "gpu.lock").exists():
        pytest.skip("runs/gpu.lock is held by a running job")
    log = tmp_path / "watchdog.log"
    env = {**os.environ, "WSP_JOBWRAP_LOG": str(log)}
    r = subprocess.run(["bash", str(JOBWRAP), "true"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert not (ROOT / "runs" / "gpu.lock").exists()
    lines = log.read_text().splitlines()
    start = next(l for l in lines if "job start" in l)
    assert "thresholds(mem_total=" in start and "rss_abort=" in start and "free_floor=" in start
    assert "free=" in start
    end = next(l for l in lines if "job end" in l and "rc=0" in l)
    assert "free=" in end
