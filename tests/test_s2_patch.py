"""P24: the S2 path the editors use, on the real kernel: write_patch with body deltas (short tensor path accepted) ->
fwd_patched with that patch -> PatchedEngine(patch, share=base) construction as do_check does -> one forward;
the shared base tensor must stay unchanged. Heavy (GPU)."""
import json, os, subprocess, time
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT)
SESSION = "s2-patch-test"


@pytest.mark.heavy
def test_s2_body_delta_path_end_to_end():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.guard import kernel as K
    args = type("A", (), {})()
    args.session = SESSION; args.scope = "S2"; args.check_budget = 0; args.tokens = str(ROOT / "runs/e1_select/TS-std-8/tokens.json"); args.start_patch = str(ROOT / "patches/statv2_std8"); args.time_limit_min = 10
    k = K.Kernel(args)
    try:
        import mlx.core as mx
        base_w = k.base.model.language_model.model.layers[0].input_layernorm.weight
        ref = mx.array(base_w.astype(mx.float32)); mx.eval(ref)
        # 1) write_patch with body deltas using the SHORT path form (the editor's 'layers.0...' and the form that gave KeyError: 'model.layers...')
        r = k.do_exec("bd = [{'tensor': 'model.layers.0.input_layernorm.weight', 'indices': [0, 1, 2], 'values': [1.0, 1.0, 1.0]}]\np = write_patch('p2', body_deltas=bd)\nprint(p['scope'], p['body_values_changed'])")
        assert r["ok"] and "S2 3" in r["stdout"], r
        # 2) fwd_patched with the patch directory (kernel _load_candidate path)
        r = k.do_exec("r = fwd_patched('p2', [get_text('prompt', 0)[:600]], layers=[0])\nprint(r['hidden'][0][0].shape, r['peak_memory_gb'])")
        assert r["ok"], r
        # 3) construction exactly as do_check does (PatchedEngine(p, share=base)) + one forward
        from src.model.patched import PatchedEngine
        pdir = Path(k.sandbox / "p2")
        eng = PatchedEngine(pdir, share=k.base)
        enc = k.base.old_encode("x = 1")
        h = eng.hidden(mx.array([enc]))
        mx.eval(h)
        assert eng.n_body_changed == 3 and tuple(h.shape) == (1, len(enc), 2560), (eng.n_body_changed, h.shape)
        # 4) the shared base tensor is unchanged (copy-on-write)
        now = mx.array(k.base.model.language_model.model.layers[0].input_layernorm.weight.astype(mx.float32)); mx.eval(now)
        assert bool(mx.array_equal(ref, now)), "base weight was mutated by a body-delta patch"
        # 5) a wrong path yields a helpful error, not a KeyError
        r = k.do_exec("try:\n    write_patch('p3', body_deltas=[{'tensor': 'nope.weight', 'indices': [0], 'values': [1.0]}])\n    print('NO ERROR')\nexcept Exception as e:\n    print('good:', str(e)[:70])")
        assert r["ok"] and "good:" in r["stdout"] and "valid forms" in r["stdout"], r
        print("S2 path e2e OK")
    finally:
        k.log("shutdown_test")


@pytest.mark.heavy
def test_s2_patch_via_json_rpc_under_sandbox():
    """Same through the sandboxed JSON-RPC kernel with a probe check on the S2 patch (do_check construction path)."""
    import shutil
    sdir = ROOT / "sessions" / SESSION
    if sdir.exists(): shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    py = str(ROOT / ".venv/bin/python"); py_real = os.path.realpath(py)
    tpl = (ROOT / "src/eval/sb/kernel.sb").read_text().replace("__RUNDIR__", str(sdir)).replace("__PY__", py, 1).replace("__PY__", py_real, 1).replace("__PYROOT__", py_real.rsplit("/", 1)[0])
    (sdir / "kernel.sb").write_text(tpl)
    env = {**os.environ, "WSP_SESSION_ID": SESSION, "WSP_SESSION_DIR": str(sdir)}
    cmd = ["sandbox-exec", "-f", str(sdir / "kernel.sb"), py, str(ROOT / "src/guard/kernel.py"), "--session", SESSION, "--scope", "S2", "--check-budget", "1", "--tokens", str(ROOT / "runs/e1_select/TS-std-8/tokens.json"), "--start-patch", str(ROOT / "patches/statv2_std8"), "--time-limit-min", "20"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=str(ROOT))
    try:
        first = json.loads(p.stdout.readline()); assert first["ok"]
        def call(i, m, params):
            p.stdin.write(json.dumps({"id": i, "method": m, "params": params}) + "\n"); p.stdin.flush(); return json.loads(p.stdout.readline())
        r = call(1, "exec", {"code": "p = write_patch('p2', body_deltas=[{'tensor': 'layers.0.input_layernorm.weight', 'indices': [0, 1, 2], 'values': [1.0, 1.0, 1.0]}])\nprint(p['scope'])"}); assert r["ok"], r
        t0 = time.time(); r = call(2, "check", {"patch_path": "p2", "kind": "probe"})
        assert r["ok"] and r.get("body_values_changed") == 3 and r.get("scope") == "S2", (r.get("error") or "")[:300]
        print(f"probe check on an S2 patch OK ({time.time()-t0:.0f}s), body_values_changed={r['body_values_changed']}, peak {r.get('peak_memory_gb')}")
        call(3, "shutdown", {}); p.wait(timeout=60)
    finally:
        if p.poll() is None: p.kill()
