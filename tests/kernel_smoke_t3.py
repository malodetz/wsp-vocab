"""T3 variant of tests/kernel_smoke.py (v2 P1': LFM2.5-2.6B on the torch backend, drafter view, same checks).
Original: real-kernel smoke test (A18-A24) with the model loaded: start the kernel as the editor extension does, then exercise
state / describe_namespace / baseline_probe / seq_positions / fwd_patched (allowed + refused) / write_patch(disabled) /
a charged probe check (drift, CONTROL NLL, side-effect flag) / budget fields. Run (GPU, no SGLang server up): python tests/kernel_smoke_t3.py"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "smoke-t3-v2"
TS = str(ROOT / "runs/p1/ts_t3_std8/tokens.json")
START = str(ROOT / "patches/smoke_t3_s1")


def main() -> int:
    sdir = ROOT / "sessions" / SESSION
    if sdir.exists():
        import shutil
        shutil.rmtree(sdir)
    env = {**os.environ, "WSP_SESSION_ID": SESSION, "WSP_SESSION_DIR": str(sdir), "WSP_CHECK_DURATIONS": (ROOT / "runs/check_durations.json").read_text() if (ROOT / "runs/check_durations.json").exists() else ""}
    p = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "src/guard/kernel.py"), "--session", SESSION, "--scope", "S2", "--check-budget", "2", "--model", "lfm2", "--tokens", TS, "--start-patch", START, "--time-limit-min", "30"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
    first = json.loads(p.stdout.readline())
    assert first["ok"] and first["result"]["ready"], first
    print("ready:", {k: first["result"][k] for k in ("checks_left", "forwards_left", "minutes_left", "scope")}, "| durations:", first["result"]["durations"], "| baseline tokens:", len(first["result"]["namespace"].get("examples", {})))
    fails = []

    def call(i, method, params):
        t = time.time()
        p.stdin.write(json.dumps({"id": i, "method": method, "params": params}) + "\n")
        p.stdin.flush()
        out = json.loads(p.stdout.readline())
        out["_dt"] = round(time.time() - t, 1)
        return out

    def expect(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    r = call(1, "state", {})
    expect({"minutes_left", "checks_left", "forwards_left"} <= set(r), f"state fields {r}")
    r = call(2, "exec", {"code": "print(describe_namespace()['examples']['patched_forward'])\nprint(start_rows['init'], start_rows['E_in_new'].shape, start_rows['E_in_new'].dtype)\nprint(len(baseline_probe['tokens']), (baseline_probe.get('overall') or {}).get('emit_recall', baseline_probe.get('note')))\nprint(check_durations)"})
    expect(r["ok"] and "fwd_patched('p1'" in r["stdout"] and "(8, 2048) float32" in r["stdout"], f"describe_namespace/start_rows/baseline_probe [{r['_dt']}s] {r.get('error') or r['stdout'][:160]!r}")
    r = call(3, "exec", {"code": "P = seq_positions(); e = P[sorted(P)[0]][0]; t = get_text(e[0], e[1]); print(e[0], e[1], repr(t[e[2]:e[3]]), repr(tok.decode([sorted(P)[0]])))"})
    expect(r["ok"] and any(k in r["stdout"] for k in ("answer", "aux", "prompt")), f"seq_positions/get_text round trip {r.get('error') or r['stdout'][:120]!r}")
    r = call(4, "exec", {"code": "import numpy as np\np0 = write_patch('p0')\nr = fwd_patched('p0', data.select_answer_list[:2], layers=[0, 29])\nprint(p0)\nprint({k: [x.shape for x in v] for k, v in r['hidden'].items()}, r['logits'][0].shape, r['logits'][0].dtype, r['hidden'][29][0].dtype)\nprint('forwards_left', 299)"})
    expect(r["ok"] and "(128008,)" in r["stdout"].replace(",", "") or r["ok"] and "128008" in r["stdout"], f"fwd_patched on SELECT texts [{r['_dt']}s] {r.get('error') or r['stdout'][:200]!r}")
    expect(r.get("forwards_left") == 299, f"forward budget decremented: forwards_left={r.get('forwards_left')}")
    r = call(5, "exec", {"code": "try:\n    fwd_patched('p0', ['def solve():\\n    n = int(input())\\n    print(n)'])\n    print('NOT REFUSED')\nexcept Exception as e:\n    print('refused:', type(e).__name__)"})
    expect(r["ok"] and "refused:" in r["stdout"], f"non-SELECT text refused by fwd_patched: {r['stdout'][:120]!r}")
    r = call(6, "exec", {"code": "p1 = write_patch('p1', b=start_rows['b'] - 0.5, disabled=[128003])\nprint(p1['scope'], p1['disabled_ids'], p1['n_changed'])"})
    expect(r["ok"] and "S1 [128003]" in r["stdout"], f"write_patch with disabled token {r.get('error') or r['stdout'][:160]!r}")
    r = call(7, "exec", {"code": "try:\n    write_patch('p2', body_deltas=[{'tensor': 'language_model.model.layers.0.operator_norm.weight', 'indices': list(range(2_000_000)), 'values': [0.0] * 2_000_000}])\n    print('NOT REFUSED')\nexcept Exception as e:\n    print('refused:', str(e)[:80])"})
    expect(r["ok"] and "refused:" in r["stdout"], f"body edit above 0.02% refused: {r['stdout'][:140]!r}")
    r = call(8, "exec", {"code": "p2 = write_patch('p2', body_deltas=[{'tensor': 'language_model.model.layers.0.operator_norm.weight', 'indices': [0, 1, 2], 'values': [1.0, 1.0, 1.0]}])\nprint(p2['scope'], p2['body_values_changed'])\nr = fwd_patched('p2', [get_text('prompt', 0)[:800]], layers=[0])\nprint(r['hidden'][0][0].shape)"})
    expect(r["ok"] and "S2 3" in r["stdout"], f"S2 body edit within limit + patched forward [{r['_dt']}s] {r.get('error') or r['stdout'][:160]!r}")
    r = call(9, "check", {"patch_path": "p1", "kind": "probe"})
    m = r.get("metrics") or {}
    expect(r["ok"] and r.get("checks_left") == 1 and "drift_old_KL_mean" in m and "control_nll_delta" in m and "side_effects" in m and "tokens_disabled" in r, f"probe check charged with drift/control-NLL/side-effect fields [{r['_dt']}s] {r.get('error') or {k: m.get(k) for k in ('n_probes', 'emit_recall', 'KL_in_first_mean', 'drift_old_KL_mean', 'control_nll_delta', 'side_effects')}}")
    expect(r.get("tokens_disabled") == 1, "disabled token reported in the check result")
    # the 300-s wall limit itself is unit-tested with a 3-s limit (tests/test_kernel_rules.py); here only the field
    expect("elapsed_s" in r, "check result carries elapsed_s (exec results too, see above)")
    r = call(11, "submit", {"patch_path": "p1"})
    expect(r["ok"] and r.get("disabled_ids") == [128003], f"submit with disabled ids {r}")
    call(12, "shutdown", {})
    p.wait(timeout=120)
    print("kernel exit", p.returncode)
    print("SMOKE", "PASSED" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
