"""P8' Step 4 (D57): end-to-end smoke of the loop-edit harness WITHOUT a language model — drives the real kernel under the
same bubblewrap sandbox the editor uses, exactly as ext/wsp-editor/editor.ts does, through the JSON-RPC protocol.

  .venv/bin/python tools/loop_e2e.py --session e2e_<id> [--screen]        (--screen: also run tools/loop_screen.sh = GPU, ~15 min)

Steps: ready -> exec (print(describe_namespace()); write a small patch: 2 columns of layers.18.conv.out_proj set to 0)
-> check(kind='screen') -> [tools/loop_screen.sh] -> eval_screen -> submit -> shutdown. Prints one JSON line per step.
The session directory is sessions/<id> (no LEDGER entry: no model was called). Exits 0 iff every step succeeded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wrap(session_dir: Path) -> dict:
    out = subprocess.run(["node", str(ROOT / "tools/loop_wrap.mjs"), str(session_dir), session_dir.name], capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    sdir = ROOT / "sessions" / a.session
    if sdir.exists():
        sys.exit(f"session dir exists: {sdir}")
    (sdir / "sandbox").mkdir(parents=True)
    w = wrap(sdir)
    p = subprocess.Popen([w["cmd"], *w["args"]], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(sdir / "kernel_stderr.log").open("w"), text=True)
    n = [0]

    def rpc(method, **params):
        n[0] += 1
        p.stdin.write(json.dumps({"id": n[0], "method": method, "params": params}) + "\n"); p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("kernel closed")
            msg = json.loads(line)
            if msg.get("id") == n[0]:
                print(json.dumps({"step": method, **{k: v for k, v in msg.items() if k not in ("result",)}} if method != "exec" else {"step": method, "ok": msg.get("ok"), "stdout": str(msg.get("stdout"))[-600:], "error": msg.get("error")}, default=str)[:1500], flush=True)
                return msg

    ready = p.stdout.readline()
    r = json.loads(ready)
    assert r.get("ok") and r["result"].get("ready"), ready
    print(json.dumps({"step": "ready", "sandbox": w["kind"], "n_tensors": r["result"]["n_tensors"], "stubbed": r["result"]["stubbed"], "checks_left": r["result"]["checks_left"]}))
    code = ("import numpy as np\n"
            "print(describe_namespace()[:200])\n"
            "W = weights('model.layers.18.conv.out_proj.weight')\n"
            "n_in = W.shape[1]\n"
            "idx = [c + r * n_in for c in (0, 1) for r in range(W.shape[0])]\n"
            "vals = np.zeros(len(idx), dtype=np.float32)\n"  # zero two columns: visible after the bf16 cast (0.999 x is not)
            "p = write_patch('p1', edits=[{'tensor': 'model.layers.18.conv.out_proj.weight', 'indices': idx, 'values': vals.tolist()}])\n"
            "print(p)\n")
    m = rpc("exec", code=code)
    assert m["ok"], m
    m = rpc("exec", code="import numpy as np\nnp.linalg.solve(np.ones((2, 2)), np.ones(2))")
    assert not m["ok"] and "guard" in m["error"], m  # the static no-train guard blocks solvers before anything runs
    m = rpc("check", patch_path="p1", kind="screen")
    assert m["ok"] and m.get("pending_eval"), m
    if a.screen:
        t0 = time.time()
        sv = subprocess.run(["bash", str(ROOT / "tools/loop_screen.sh"), a.session, m["pending_eval"]], cwd=ROOT, capture_output=True, text=True)
        print(json.dumps({"step": "loop_screen.sh", "exit": sv.returncode, "elapsed_s": round(time.time() - t0, 1), "stderr_tail": sv.stderr[-300:]}))
    else:  # the orchestrator side's score file is simulated (no GPU)
        (Path(m["pending_eval"]) / "screen_score.json").write_text(json.dumps({"ok": True, "n": 48, "pass": 27, "forwards_per_solve": 4400.0, "loop_share_loopers": 0.28, "tau_pooled": 4.9, "truncated": 12, "reference": {"pass": 27}}))
    m = rpc("eval_screen", check_dir=m["pending_eval"])
    assert m["ok"] and m["checks_left"] == 1, m
    m = rpc("submit", patch_path="p1")
    assert m["ok"], m
    m = rpc("shutdown")
    p.wait(timeout=60)
    man = json.loads((sdir / "patch/manifest.json").read_text())
    print(json.dumps({"step": "done", "exit": 0, "patch": str(sdir / "patch"), "n_changed": man["n_changed"], "kernel_log": str(sdir / "kernel_log.jsonl")}))


if __name__ == "__main__":
    main()
