"""P5' kernel smoke on a REPLACE-mode token set (reservoir ids inside V) with the gate tools (GPU; needs runs/p5/output_gate/store.json
and runs/p5_select_greedy/outputs.jsonl; no SGLang server up):
  python tests/kernel_smoke_t3_replace.py
Checks: ready (V=128000, D=2048, n_layers=30, head_bias False); describe_namespace lists check_output_precision / check_input_agreement
and no Qwen/mlx text; fwd_patched gives (T x 128000) logits whose reservoir columns carry the candidate rows (differ from the base
logits there, equal elsewhere); check_output_precision returns per-token precision/recall without charging forwards;
check_input_agreement charges tokens and returns agreement/KL; a non-zero b is accepted by write_patch (kernel-side S1 API) but
flagged by tools/export_t3.validate_rows (asserted here on the written patch)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SESSION = "smoke-t3-replace"
TS = str(ROOT / "runs/p3/TS3-64/tokens.json")
START = ROOT / "patches/smoke_t3_replace_s1"


def build_start_patch() -> Path:
    from src.model.build_patch import write_patch
    from src.tok.patch import TokenPatch

    rows = dict(np.load(ROOT / "runs/p4/rows_TS3-64/rows_E0.npz"))
    patch = TokenPatch.load(TS)
    ids = [int(a) for a in rows["ids"]]
    assert ids == sorted(patch.seq_of), (ids[:3], sorted(patch.seq_of)[:3])
    return write_patch(START, patch, rows["E_in"], rows["U_out"], np.zeros(len(ids)), "S1", author="orchestrator:smoke-replace")


def main() -> int:
    sdir = ROOT / "sessions" / SESSION
    if sdir.exists():
        shutil.rmtree(sdir)
    if not START.exists():
        build_start_patch()
    env = {**os.environ, "WSP_SESSION_ID": SESSION, "WSP_SESSION_DIR": str(sdir), "WSP_SELECT_ANSWERS": str(ROOT / "runs/p5_select_greedy/outputs.jsonl")}
    p = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "src/guard/kernel.py"), "--session", SESSION, "--scope", "S2", "--check-budget", "1", "--model", "lfm2", "--tokens", TS, "--start-patch", str(START), "--time-limit-min", "30"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
    first = json.loads(p.stdout.readline())
    assert first["ok"] and first["result"]["ready"], first
    r0 = first["result"]
    print("ready:", {k: r0[k] for k in ("V", "D", "n_layers", "head_bias", "model", "backend")}, "| objects:", [o for o in r0["namespace"]["objects"] if o.startswith("check_")])
    fails = []

    def call(i, method, params):
        t = time.time()
        p.stdin.write(json.dumps({"id": i, "method": method, "params": params}) + "\n"); p.stdin.flush()
        out = json.loads(p.stdout.readline()); out["_dt"] = round(time.time() - t, 1)
        return out

    def expect(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    expect(r0["V"] == 128000 and r0["D"] == 2048 and r0["n_layers"] == 30 and r0["head_bias"] is False, f"T3 facts in the ready message {r0['V'], r0['D'], r0['n_layers'], r0['head_bias']}")
    expect(any(o.startswith("check_output_precision(") for o in r0["namespace"]["objects"]) and any(o.startswith("check_input_agreement(") for o in r0["namespace"]["objects"]), "gate tools listed in the namespace")
    r = call(1, "exec", {"code": "import json\nns = describe_namespace()\nprint(ns['model'], ns['V'], ns['D'])\nprint(json.dumps(ns['examples']['patched_forward']))\nprint(json.dumps(ns['examples']['gates']))\nprint([k for k in ns['objects'] if 'mlx' in k.lower() or 'mx' in k])"})
    expect(r["ok"] and "LFM2.5-2.6B" in r["stdout"] and "layers=[0, 29]" in r["stdout"] and "[]" in r["stdout"] and "128000 2048" in r["stdout"], f"brief is T3-aware, no mlx objects [{r['_dt']}s] {r.get('error') or r['stdout'][:300]!r}")
    # fwd_patched on a SELECT text: replace-mode logits (T x V) with the reservoir columns taken over by the candidate rows
    # a SELECT text slice WITHOUT any occurrence of the session's sequences: the hidden states equal the original encoding's, so the
    # patched logits must equal the base logits everywhere except the reservoir columns (replace mode: shape stays V)
    r = call(2, "exec", {"code": "import numpy as np\np0 = write_patch('p0')\nt = None\nfor i in range(len(data.code_aux)):\n    s = data.code_aux[i][:700]\n    if len(tok.encode(s)) == len(tok.hf.encode(s).ids):\n        t = s; break\nr = fwd_patched('p0', [t], layers=[29])\nz = r['logits'][0][-1]\nzz = logits([t], positions=[-1])[0][-1]\nnids = sorted(tok.patch.seq_of)\nprint(z.shape, zz.shape, r['hidden'][29][0].shape, t is not None)\nprint('reservoir cols differ:', bool(np.abs(z[nids] - zz[nids]).max() > 1e-3), '| other cols equal:', bool(np.abs(np.delete(z, nids) - np.delete(zz, nids)).max() < 0.1))  # bf16 GEMV-vs-GEMM noise <= 0.03\nprint('forwards_left', r['forwards_left'])"})
    expect(r["ok"] and "(128000,) (128000,)" in r["stdout"] and "reservoir cols differ: True | other cols equal: True" in r["stdout"], f"fwd_patched in replace mode [{r['_dt']}s] ok={r.get('ok')} {r.get('error') or r['stdout'][:300]!r}")
    expect(r.get("forwards_left") == 299, f"forward budget decremented by fwd_patched: {r.get('forwards_left')}")
    r = call(3, "exec", {"code": "r = check_output_precision('p0')\nprint(json.dumps(r['overall']))\nprint(len(r['per_token']), r['forwards_left'])\nprint(sorted(r['per_token'].items())[0])"})
    expect(r["ok"] and r["forwards_left"] == 299 and "'precision'" in r["stdout"].replace('"', "'") and "false_emission_rate" in r["stdout"], f"check_output_precision without forward charge [{r['_dt']}s] {r.get('error') or r['stdout'][:300]!r}")
    r = call(4, "exec", {"code": "q = check_input_agreement('p0', max_docs=2)\nprint(json.dumps(q['overall']))\nprint(q['forwards_left'])"})
    expect(r["ok"] and "agree0" in r["stdout"] and "tokens_charged" in r["stdout"] and r["forwards_left"] <= 299 and '"tokens_charged": ' in r["stdout"] and int(r["stdout"].split('"tokens_charged": ')[1].split("}")[0]) > 0, f"check_input_agreement charges tokens (fractional units) [{r['_dt']}s] {r.get('error') or r['stdout'][:300]!r}")
    r = call(5, "exec", {"code": "p1 = write_patch('p1', b=start_rows['b'] - 0.5)\nprint(p1['n_changed'])"})
    expect(r["ok"], f"write_patch with a bias (kernel API unchanged): {r.get('error') or r['stdout'][:120]!r}")
    sys.path.insert(0, str(ROOT / "tools"))
    import export_t3 as X

    from safetensors import safe_open

    with safe_open(str(sdir / "sandbox/p1/delta.safetensors"), framework="pt", device="cpu") as f:
        d = {k: f.get_tensor(k) for k in f.keys()}
    tp = json.loads((sdir / "sandbox/p1/tokens.json").read_text())
    try:
        X.validate_rows({"ids": np.array([int(k) for k in tp["tokens"]]), "E_in": d["E_in_new"].float().numpy(), "markov_w1": np.zeros((len(tp["tokens"]), 256)), "markov_w2": np.zeros((len(tp["tokens"]), 256)), "b": d["b"].float().numpy()}, untie=True)
        expect(False, "export must refuse the non-zero b of p1")
    except AssertionError as e:
        expect("non-zero b" in str(e), f"tools/export_t3 refuses the non-zero b of p1: {e}")
    call(9, "shutdown", {})
    p.wait(timeout=120)
    print("kernel exit", p.returncode)
    print("SMOKE", "PASSED" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
