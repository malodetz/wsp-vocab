"""A18/A20 kernel rules without loading the model: forward budget (A20), per-call wall limit with state kept (A18b),
auto-submit (A18d). Run: pytest -q tests/test_kernel_rules.py"""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import kernel as K  # noqa: E402


def bare_kernel(tmp_path, time_limit=1e9):
    k = K.Kernel.__new__(K.Kernel)
    from src.guard import guard
    k.guard = guard
    k.sdir = tmp_path
    k.sandbox = tmp_path / "sandbox"
    k.sandbox.mkdir(exist_ok=True)
    k.t_start = time.time()
    k.time_limit = time_limit
    k.exec_count = 0
    k.checks_left = 3
    k.check_budget = 10
    k.fwd = K.ForwardBudget()
    k._fwd_in_exec = 0
    k.submitted = None
    k.last_probe_ok_patch = None
    k.last_probe_flagged_patch = None
    k.pending_mini_run = None
    k.scope = "S1"
    k.session_id = "t"
    import pytest

    mx = pytest.importorskip("mlx.core", reason="this rule test drives the MLX proxy path; runs on the macOS/MLX host")
    k.mx = mx
    from src.tok.patch import TokenPatch
    k.patch = TokenPatch({248320: [1, 2]})
    # a minimal namespace with a safe __import__ (allow-list from the guard)
    allowed = set(guard.DENYLIST["import_allowlist"]["modules"])
    def safe_import(name, *a, **kw):
        import importlib
        if name.split(".")[0] not in allowed:
            raise guard.GuardViolation(f"import of '{name}' is not allowed")
        return importlib.import_module(name)
    k.ns = {"__import__": safe_import}
    k.log = lambda *a, **b: None
    return k


def test_forward_budget():
    b = K.ForwardBudget(total=5, max_texts=4)
    assert b.left == 5
    assert b.take(1) == 4 and b.take(4) == 3
    with pytest.raises(RuntimeError, match="at most 4 texts"):
        b.take(5)
    with pytest.raises(RuntimeError, match="at least one"):
        b.take(0)
    for _ in range(3):
        b.take(1)
    assert b.left == 0
    with pytest.raises(RuntimeError, match="budget exhausted"):
        b.take(1)


def test_exec_wall_limit_keeps_state_and_returns_stdout(tmp_path):
    k = bare_kernel(tmp_path)
    old = K.EXEC_WALL_LIMIT
    K.EXEC_WALL_LIMIT = 3
    try:
        r0 = k.do_exec("x = 5\nprint('set', x)")
        assert r0["ok"] and "elapsed_s" in r0 and "minutes_left" in r0 and "checks_left" in r0 and "forwards_left" in r0
        t = time.time()
        r = k.do_exec("print('before')\nfor i in range(10**9):\n    pass\nprint('after')")
        dt = time.time() - t
        assert r["timed_out"] is True and r["ok"] is False and dt < 60
        assert r["stdout"].strip() == "set 5" or "before" in r["stdout"]  # stdout so far is returned
        assert "notice" in r and r["elapsed_s"] >= 3
        r2 = k.do_exec("print('state kept', x)")
        assert r2["ok"] and "state kept 5" in r2["stdout"]
    finally:
        K.EXEC_WALL_LIMIT = old


def test_exec_result_fields_and_sweep_flag(tmp_path):
    k = bare_kernel(tmp_path)
    r = k.do_exec("y = 1")
    assert {"minutes_left", "checks_left", "forwards_left", "elapsed_s", "timed_out", "forwards_in_call", "automated_sweep"} <= set(r)
    # simulate 21 patched forwards INSIDE one call (the counter is reset at the start of every call)
    def fake_fwd():
        k._fwd_in_exec += 1
    k.ns["fake_fwd"] = fake_fwd
    r = k.do_exec("for _ in range(21):\n    fake_fwd()\ny = 2")
    assert r["automated_sweep"] is True and r["forwards_in_call"] == 21
    r = k.do_exec("for _ in range(20):\n    fake_fwd()")
    assert r["automated_sweep"] is False and r["forwards_in_call"] == 20


def test_auto_submit_on_time_limit(tmp_path):
    k = bare_kernel(tmp_path, time_limit=0.0)  # deadline already passed
    p = k.sandbox / "p1"
    k.last_probe_ok_patch = (p, (b"fingerprint",))
    calls = []
    k.do_submit = lambda path, **kw: (calls.append((path, kw)), {"ok": True, "patch_dir": str(tmp_path / "patch")})[1]
    (tmp_path / "last_message.md").write_text("final notes")
    import threading
    th = threading.Thread(target=k._auto_submit_watch, daemon=True)
    th.start()
    for _ in range(30):
        if (tmp_path / "AUTO_SUBMIT.json").exists():
            break
        time.sleep(0.5)
    info = json.loads((tmp_path / "AUTO_SUBMIT.json").read_text())
    assert calls == [(str(p), {"expected_fingerprint": (b"fingerprint",)})]
    assert info["auto_submitted"] is True and info["reason"] == "time_limit"
    time.sleep(0.5)
    assert (tmp_path / "NOTES.md").exists() and "final notes" in (tmp_path / "NOTES.md").read_text()


def test_auto_submit_without_candidate(tmp_path):
    k = bare_kernel(tmp_path, time_limit=0.0)
    k.last_probe_ok_patch = None
    import threading
    threading.Thread(target=k._auto_submit_watch, daemon=True).start()
    for _ in range(30):
        if (tmp_path / "AUTO_SUBMIT.json").exists():
            break
        time.sleep(0.5)
    info = json.loads((tmp_path / "AUTO_SUBMIT.json").read_text())
    assert info["auto_submitted"] is False and info["candidate"] is None


def test_solvers_still_blocked_dynamically_in_kernel_namespace():
    # the dynamic stubs raise on the forbidden solvers even if the static check were bypassed
    import numpy as np
    from src.guard import guard
    guard.install_dynamic_stubs(np=np)
    for name in ("lstsq", "pinv", "solve", "inv"):
        with pytest.raises(guard.GuardViolation):
            getattr(np.linalg, name)(np.ones((2, 2)), np.ones(2))
    assert callable(np.linalg.svd) and callable(np.linalg.norm)


def test_auto_submit_skips_side_effect_patch(tmp_path):
    """v2: a probe-checked patch with the CONTROL side-effect flag is never auto-submitted (v1 open issue, ed-fable-2)."""
    k = bare_kernel(tmp_path, time_limit=0.0)
    k.last_probe_ok_patch = None
    k.last_probe_flagged_patch = "bad"
    calls = []
    k.do_submit = lambda p, **kw: (calls.append(p), {"ok": True})[1]
    import threading
    threading.Thread(target=k._auto_submit_watch, daemon=True).start()
    for _ in range(30):
        if (tmp_path / "AUTO_SUBMIT.json").exists():
            break
        time.sleep(0.5)
    info = json.loads((tmp_path / "AUTO_SUBMIT.json").read_text())
    assert calls == [] and info["auto_submitted"] is False and info["skipped_side_effect_candidate"] == "bad"


def test_submit_refuses_patch_rewritten_after_probe(tmp_path):
    k = bare_kernel(tmp_path)
    k._check_E_intact = lambda: True
    p = k.sandbox / "draft"
    p.mkdir()
    k.patch.save(p / "tokens.json")
    (p / "manifest.json").write_text("{}")
    rows = p / "delta.safetensors"
    rows.write_bytes(b"checked")
    checked = K.patch_fingerprint(p)
    rows.write_bytes(b"revised")
    r = k.do_submit(str(p), expected_fingerprint=checked)
    assert not r["ok"] and "changed since" in r["error"]
    assert not (k.sdir / "patch").exists()
    rows.write_bytes(b"checked")
    assert k.do_submit(str(p), expected_fingerprint=checked)["ok"]
    assert (k.sdir / "patch" / rows.name).read_bytes() == b"checked"


def test_mini_retries_do_not_reuse_artifacts_or_charge_stale_result(tmp_path):
    k = bare_kernel(tmp_path)
    first = k._new_check_dir("mini") / "run"
    second = k._new_check_dir("mini") / "run"
    assert first != second
    for run in (first, second):
        run.mkdir()
        (run / "custom_outputs.json").write_text("[]")
    k.pending_mini_run = second
    assert "not the pending" in k.do_eval_mini(str(first))["error"]
    assert "produced no output" in k.do_eval_mini(str(second))["error"]
    assert "not the pending" in k.do_eval_mini(str(second))["error"]
    assert k.checks_left == 3
