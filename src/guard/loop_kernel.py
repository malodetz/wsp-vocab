"""Editor kernel for S2 LOOP-edit sessions (P8' Step 4, D57 of REPORT §19): the persistent CPU-only Python process behind
wsp_python / wsp_check / wsp_submit when the session task is "loop".

  python src/guard/loop_kernel.py --session <id> --check-budget B --time-limit-min M

Same protocol and the same no-train guard as src/guard/kernel.py (JSON-RPC over stdin/stdout; exec is guard-checked code in a
restricted namespace, 300 s wall limit per call; DEV-VAL and TEST are not present in any form). Differences:
  * no model copy on the GPU and no token patch: the editor reads weight matrices with weights(name) (fp32 copies from the
    checkpoint), the P7' Step 1 / Step 2 artefacts with loop_info, the SELECT answers with select_answer(qid);
  * write_patch(out_dir, edits) writes pointwise body edits only: edits = [{"tensor": "model.layers.17.feed_forward.w2.weight",
    "indices": flat int indices into the tensor, "values": fp32}] — transformer-block weights only (no embedding / head /
    drafter), at most VALUE_LIMIT values in total (D57: covers the reference geometry 2 layers x 2 writers x 64 columns x
    2,048 rows = 524,288 values); format = the body_deltas format of src/guard/kernel.py;
  * check kind "screen": the candidate is copied into <session>/checks/screen_XX_* and returned as pending_eval; the
    orchestrator side (ext/wsp-editor/editor.ts) runs tools/loop_screen.sh there (export -> SGLang server -> the fixed
    SELECT-FIT screen subset -> stock evaluator -> src/eval/editor_screen_score.py) and calls eval_screen, which charges
    the check. The screen is the only GPU job of a loop session.
Auto-submit (A18d): at the time limit or on an ABORT file the last patch whose screen check was not destructive is submitted.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.backend.serialize import load_arrays, save_arrays  # noqa: E402
from src.guard import guard  # noqa: E402
from src.guard.kernel import EXEC_WALL_LIMIT, patch_fingerprint, run_with_timeout  # noqa: E402

VALUE_LIMIT = 600_000  # D57 (P8' Step 4): the reference edit of P7' is 4 x 131,072 = 524,288 values; the vocabulary kernel's 0.02 % limit (≈ 520k) did not cover it
TENSOR_RULE = re.compile(r"^model\.layers\.\d+\.[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*\.weight$")  # transformer-block weights only
TASK = "loop"


class LoopKernel:
    def __init__(self, args):
        self.session_id = args.session
        self.sdir = (ROOT / "sessions" / self.session_id).resolve()
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.sandbox = self.sdir / "sandbox"
        self.sandbox.mkdir(parents=True, exist_ok=True)
        os.chdir(self.sandbox)
        self.scope = "S2"
        self.check_budget = args.check_budget
        self.checks_left = args.check_budget
        self.t_start = time.time()
        self.time_limit = args.time_limit_min * 60
        self.exec_count = 0
        self.submitted = None
        self.auto_submitted = None
        self.pending = None  # {"check_dir": Path, "fingerprint": (...)}
        self.last_screen_ok_patch = None  # (sandbox path, fingerprint)
        self.last_screen_bad_patch = None
        self.stubbed = guard.install_dynamic_stubs(np=np)
        self.log("start", {"task": TASK, "scope": self.scope, "check_budget": self.check_budget, "time_limit_min": args.time_limit_min, "value_limit": VALUE_LIMIT, "stubbed": len(self.stubbed)})
        self.catalogue = self._catalogue()
        self.loop_info = self._loop_info()
        self.screen_info = self._screen_info()
        self._select = None
        self.ns = self._make_namespace()
        threading.Thread(target=self._auto_submit_watch, daemon=True).start()
        self.log("ready", {"n_tensors": len(self.catalogue), "checks_left": self.checks_left})

    # ------------------------------------------------------------------ artefacts (read-only, orchestrator-supplied)
    def _catalogue(self) -> dict:
        from safetensors import safe_open

        from src.model.base import t3_model_dir

        src = Path(t3_model_dir())
        index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
        cat: dict[str, list[int]] = {}
        for shard in sorted(set(index.values())):
            with safe_open(str(src / shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if TENSOR_RULE.match(k):
                        cat[k] = list(f.get_slice(k).get_shape())
        return cat

    def _loop_info(self) -> dict:
        s1 = json.loads((ROOT / "runs/p7/step1_loops.json").read_text())
        dirs = json.loads((ROOT / "runs/p7/dirs/directions.json").read_text())
        meta = json.loads((ROOT / "runs/p7/dirs/collect.json").read_text())
        per = {name: {p["question_id"]: {k: p.get(k) for k in ("label", "onset", "loop_share", "n_gen", "truncated", "period")} for p in s1[name]["per_answer"]} for name in ("SELECT-FIT", "SELECT-HOLD") if name in s1 and "per_answer" in s1[name]}
        summ = {name: s1[name]["summary"] for name in s1 if name.startswith("SELECT") and isinstance(s1[name], dict) and "summary" in s1[name]}  # SELECT only: DEV splits are never exposed
        return {
            "step1": {"summary": summ, "detector": s1.get("detector") or s1.get("rule"), "select_answers": per,
                      "note": "label: loop (loop share >= 0.25) / borderline / clean; onset = generated-token index of the first looping window; SELECT has no pass labels"},
            "step2": {"layer_names": dirs["meta"] and meta["layer_names"], "n_FIT": dirs["n_FIT"], "meta": dirs["meta"],
                      "layers": dirs["layers"],  # per residual position 'embed', 'layer.0'..'layer.29', 'final': auc_L_H (HOLD), d_L_H, mean projections, cos(u_L, u_P)
                      "writers": dirs["writers"],  # per writer matrix: layer, kind, n_chan, top64_L (columns by the loop score |u^T W[:,c]| RMS_L(x_c)), near-constant channels
                      "u_L": {name: np.asarray(v, dtype=np.float32) for name, v in zip(meta["layer_names"], dirs["u_L"])},  # unit loop directions (normalise(mean_L - mean_H)) per residual position
                      "u_P": {name: np.asarray(v, dtype=np.float32) for name, v in zip(meta["layer_names"], dirs["u_P"])}},
            "drafter": {"algorithm": "DSpark block drafter (block 9), unchanged by any edit", "target_layer_ids": [2, 9, 17, 21, 27],
                        "reads": "the target residual after layers 1, 8, 16, 20, 26 (SGLang captures the INPUT of layer L = residual after layer L-1)"},
        }

    def _screen_info(self) -> dict:
        ss = json.loads((ROOT / "runs/p8/editor_screen.json").read_text())
        ref = json.loads((ROOT / "runs/p8/editor_screen_ref.json").read_text())
        ref = {k: v for k, v in ref.items() if k not in ("per_problem",)}  # compact: the per-problem rows of the reference would flood the editor's 8,000-char stdout window
        return {"file": "runs/p8/editor_screen.json", "qids": {"loopers": ss["loopers"], "clean": ss["nonloopers"]}, "n_loopers": len(ss["loopers"]), "n_clean": len(ss["nonloopers"]), "cap": ss.get("cap"), "reference_A0": ref}

    def _select_answers(self) -> dict:
        if self._select is None:
            p = ROOT / "runs/p5_select_greedy/outputs.jsonl"
            self._select = {}
            if p.exists():
                for l in p.read_text().splitlines():
                    if l.strip():
                        r = json.loads(l); self._select[r["question_id"]] = r["text"]
        return self._select

    # ------------------------------------------------------------------ logging / state
    def log(self, event: str, *dicts, **kw) -> None:
        for d in dicts:
            kw.update(d)
        rec = {"t": time.time(), "event": event, **kw}
        with (self.sdir / "kernel_log.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def rss_gb(self) -> float:
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
        except Exception:  # noqa: BLE001
            return 0.0

    def _deadline_passed(self) -> bool:
        return (time.time() - self.t_start) > self.time_limit

    def state(self) -> dict:
        return {"minutes_left": round(max(0.0, (self.time_limit - (time.time() - self.t_start)) / 60), 1), "checks_left": self.checks_left, "n_exec": self.exec_count, "rss_gb": round(self.rss_gb(), 2)}

    # ------------------------------------------------------------------ namespace
    def _weights(self, name: str) -> np.ndarray:
        from safetensors import safe_open

        from src.model.base import t3_model_dir

        name = str(name)
        if name not in self.catalogue:
            raise guard.GuardViolation(f"unknown or out-of-scope tensor '{name}' (print(describe_namespace()) for the catalogue rule)")
        src = Path(t3_model_dir())
        index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(src / index[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name).float().numpy().copy()

    def _write_patch(self, out_dir: str, edits: list[dict]) -> dict:
        out = (self.sandbox / out_dir).resolve()
        if out == self.sandbox or not out.is_relative_to(self.sandbox):
            raise guard.GuardViolation("patches must be written inside the sandbox")
        if not isinstance(edits, list) or not edits:
            raise guard.GuardViolation("write_patch(out_dir, edits=[...]) needs a non-empty list of edits")
        arrays, metas, dtypes, total = {}, [], {}, 0
        for i, d in enumerate(edits):
            name = str(d.get("tensor", ""))
            if name not in self.catalogue:
                raise guard.GuardViolation(f"edit {i}: tensor '{name}' is not in the catalogue (rule {TENSOR_RULE.pattern}; no embedding / head / drafter)")
            idx = np.asarray(d.get("indices"), dtype=np.int64).reshape(-1); vals = np.asarray(d.get("values"), dtype=np.float32).reshape(-1)
            n = int(np.prod(self.catalogue[name]))
            if len(idx) != len(vals) or len(idx) == 0:
                raise guard.GuardViolation(f"edit {i}: indices and values must have the same non-zero length (got {len(idx)} and {len(vals)})")
            if idx.min() < 0 or idx.max() >= n:
                raise guard.GuardViolation(f"edit {i}: flat index out of range for {name} (numel {n})")
            if len(np.unique(idx)) != len(idx):
                raise guard.GuardViolation(f"edit {i}: duplicate indices (write each value once; the last write would win)")
            if not np.isfinite(vals).all():
                raise guard.GuardViolation(f"edit {i}: non-finite values")
            total += len(idx)
            metas.append({"tensor": name, "n": int(len(idx)), "shape": self.catalogue[name]})
            arrays[f"indices_{i}"] = idx.astype(np.int32); arrays[f"values_{i}"] = vals; dtypes[f"indices_{i}"] = "i32"
        if total > VALUE_LIMIT:
            raise guard.GuardViolation(f"S2 loop edits change {total} values > the limit of {VALUE_LIMIT} (D57)")
        out.mkdir(parents=True, exist_ok=True)
        save_arrays(out / "body_deltas.safetensors", arrays, dtypes)
        man = {"task": TASK, "scope": "S2-loop", "author": f"editor:{self.session_id}", "session_id": self.session_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "n_changed": total, "value_limit": VALUE_LIMIT, "body_deltas": metas}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        return {"patch_dir": str(out), "n_edits": len(metas), "values_changed": total, "limit": VALUE_LIMIT}

    def _make_namespace(self) -> dict:
        k = self
        import importlib

        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            allowed_mods = set(guard.DENYLIST["import_allowlist"]["modules"])
            allowed_from = set(guard.DENYLIST["import_allowlist"]["from_modules"])
            root = name.split(".")[0]
            if name not in allowed_mods and name not in allowed_from and root not in allowed_mods:
                guard.GUARD_TRIGGERS.append({"t": time.time(), "what": f"import {name}"})
                raise guard.GuardViolation(f"import of '{name}' is not allowed")
            return importlib.import_module(name)

        import math

        def describe_namespace() -> str:
            return json.dumps({
                "task": "S2 loop edit of the T3 target (LFM2.5-2.6B, 30 layers, D=2048, tied embeddings, bf16 weights served with the DSpark drafter)",
                "objects": {
                    "weights(name)": "fp32 numpy copy (CPU) of a transformer-block weight; names and shapes in tensor_catalogue (out x in); writers of the residual: layers.<l>.conv.out_proj.weight or layers.<l>.self_attn.out_proj.weight (D x D) and layers.<l>.feed_forward.w2.weight (D x 10752); W[:, c] is what channel c writes into the residual after layer l",
                    "tensor_catalogue": f"{len(k.catalogue)} tensors name -> shape; rule {TENSOR_RULE.pattern}",
                    "write_patch(out_dir, edits)": "edits = [{'tensor': name, 'indices': flat int indices into the tensor (row-major), 'values': fp32}] -> body_deltas.safetensors + manifest.json; at most VALUE_LIMIT values in total; a column c of W (out x in) is flat indices c, c+n_in, c+2*n_in, ...",
                    "loop_info": "P7' artefacts: step1 (loop statistics of the greedy SELECT answers; labels per answer), step2 (loop directions u_L / u_P per residual position, HOLD separability per layer, writer column scores), drafter tap layers",
                    "select_answer(qid)": "the original model's greedy answer text of a SELECT problem (prompts: data via loop_info['step1']['select_answers'] keys); SELECT has no pass labels",
                    "screen_info": "the fixed screen subset of wsp_check (SELECT-FIT loopers + clean answers) and the original model's reference numbers on it",
                    "np": "numpy (solvers, lstsq / solve / pinv / inv blocked; gradients do not exist here)", "math": "math", "json": "json",
                },
                "VALUE_LIMIT": VALUE_LIMIT, "checks": "wsp_check(patch_path, kind='screen') = export -> SGLang + DSpark -> screen subset -> pass / forwards per solve / loop share / tau", "rules": "no training, no gradients, no solver-based fitting (static and dynamic guard); no file reads/writes except write_patch inside the sandbox; no network"},
                indent=1)

        return {"np": np, "math": math, "json": json, "weights": k._weights, "tensor_catalogue": {n: list(s) for n, s in k.catalogue.items()}, "write_patch": k._write_patch,
                "loop_info": k.loop_info, "screen_info": k.screen_info, "select_answer": (lambda qid: k._select_answers().get(str(qid))), "describe_namespace": describe_namespace,
                "VALUE_LIMIT": VALUE_LIMIT, "__import__": safe_import, "__name__": "wsp_kernel"}

    # ------------------------------------------------------------------ exec
    def do_exec(self, code: str) -> dict:
        st = self.state()
        if self._deadline_passed():
            return {"ok": False, "error": "session time limit reached", **st}
        self.guard_triggers = guard.GUARD_TRIGGERS
        guard.GUARD_TRIGGERS.clear()
        violations = guard.static_check(code)
        if violations:
            self.log("exec_rejected", violations=violations, code=code)
            return {"ok": False, "error": "no-train guard (static): " + "; ".join(violations[:8]), "violations": violations, "elapsed_s": 0.0, **st}
        import contextlib
        import io

        buf = io.StringIO()
        t0 = time.time()
        self.exec_count += 1

        def run():
            builtins_ = guard.make_builtins(print_fn=buf.write)
            builtins_["__import__"] = self.ns["__import__"]
            compiled = compile(code, "<wsp_python>", "exec")
            exec(compiled, {"__builtins__": builtins_, **self.ns}, self.ns)

        with contextlib.redirect_stdout(buf):
            _, err, timed_out = run_with_timeout(run, EXEC_WALL_LIMIT)
        trig = list(guard.GUARD_TRIGGERS)
        elapsed = round(time.time() - t0, 2)
        rec = {"ok": err is None, "stdout": buf.getvalue()[-8000:], "elapsed_s": elapsed, "timed_out": timed_out, "guard_triggers": trig, "n_exec": self.exec_count, **self.state()}
        if err is not None and not timed_out:
            rec["error"] = f"no-train guard (dynamic): {err}" if isinstance(err, guard.GuardViolation) else f"{type(err).__name__}: {err}"
        if timed_out:
            rec["notice"] = f"wall limit {EXEC_WALL_LIMIT} s reached; execution was interrupted, kernel state kept, stdout so far returned"
        self.log("exec", code=code, ok=rec["ok"], error=rec.get("error"), guard_triggers=trig, elapsed_s=elapsed, timed_out=timed_out)
        return rec

    # ------------------------------------------------------------------ checks
    def _validate_patch(self, patch_path: str) -> Path:
        p = (self.sandbox / patch_path).resolve()
        trusted = p.is_relative_to(self.sandbox) or p.is_relative_to(self.sdir / "checks")  # checks/ holds the kernel's own copies
        if p == self.sandbox or not trusted or not (p / "manifest.json").is_file() or not (p / "body_deltas.safetensors").is_file():
            raise guard.GuardViolation(f"patch not found inside sandbox (write it with write_patch first): {patch_path}")
        man = json.loads((p / "manifest.json").read_text())
        arrays = load_arrays(p / "body_deltas.safetensors")
        total = 0
        for i, m in enumerate(man.get("body_deltas", [])):
            if m["tensor"] not in self.catalogue or not TENSOR_RULE.match(m["tensor"]):
                raise guard.GuardViolation(f"patch touches an out-of-scope tensor: {m['tensor']}")
            idx = np.asarray(arrays[f"indices_{i}"]).reshape(-1)
            if len(idx) != int(m["n"]) or (len(idx) and (idx.min() < 0 or idx.max() >= int(np.prod(self.catalogue[m["tensor"]])))):
                raise guard.GuardViolation(f"patch entry {i} is inconsistent with its manifest")
            total += len(idx)
        if total > VALUE_LIMIT:
            raise guard.GuardViolation(f"patch changes {total} values > limit {VALUE_LIMIT}")
        return p

    def do_check(self, patch_path: str, kind: str) -> dict:
        st = self.state()
        if self._deadline_passed():
            return {"ok": False, "error": "session time limit reached", **st}
        if kind != "screen":
            return {"ok": False, "error": "kind must be 'screen' (the loop task has one check: the SELECT-FIT screen subset on SGLang + DSpark)", **st}
        if self.checks_left <= 0:
            return {"ok": False, "error": f"check budget exhausted ({0} of {self.check_budget} left)", **st}
        if self.pending is not None:
            return {"ok": False, "error": "a screen check is already pending", **st}
        try:
            p = self._validate_patch(patch_path)
        except guard.GuardViolation as e:
            return {"ok": False, "error": str(e), **st}
        checks = self.sdir / "checks"; checks.mkdir(exist_ok=True)
        cdir = Path(tempfile.mkdtemp(prefix=f"screen_{self.check_budget - self.checks_left + 1:02d}_", dir=checks))
        shutil.copytree(p, cdir / "patch")
        fp = patch_fingerprint(cdir / "patch")
        man = json.loads((cdir / "patch/manifest.json").read_text())
        self.pending = {"check_dir": cdir, "fingerprint": fp}
        self.log("check", kind="screen", ok=True, pending=str(cdir), n_changed=man.get("n_changed"))
        return {"ok": True, "kind": "screen", "pending_eval": str(cdir), "check_dir": str(cdir), "n_changed": man.get("n_changed"), "n_edits": len(man.get("body_deltas", [])), **st}

    def do_eval_screen(self, check_dir: str) -> dict:
        st = self.state()
        cd = (self.sdir / check_dir).resolve() if not Path(check_dir).is_absolute() else Path(check_dir).resolve()
        if self.pending is None or cd != self.pending["check_dir"] or not cd.is_relative_to(self.sdir / "checks"):
            return {"ok": False, "error": f"not the pending screen check: {check_dir}", **st}
        sf = cd / "screen_score.json"
        if not sf.exists():
            return {"ok": False, "error": "the orchestrator side produced no screen score (infrastructure); the check was NOT charged", **st}
        sc = json.loads(sf.read_text())
        if not sc.get("ok"):
            self.pending = None
            return {"ok": False, "error": f"screen check failed ({sc.get('error')}); the check was NOT charged", **st}
        if self.checks_left <= 0:
            return {"ok": False, "error": "check budget exhausted", **st}
        fp_pending = self.pending["fingerprint"]
        self.pending = None
        self.checks_left -= 1
        ref = sc.get("reference", {})
        destructive = (sc.get("pass") is not None and ref.get("pass") is not None and sc["pass"] < ref["pass"] - 2)
        cand = (str(cd / "patch"), fp_pending)
        if destructive:
            self.last_screen_bad_patch = cand
        else:
            self.last_screen_ok_patch = cand
        self.log("check", kind="screen", scored=True, ok=True, check_dir=str(cd), metrics={k: sc.get(k) for k in ("n", "pass", "forwards_per_solve", "loop_share_loopers", "tau_pooled", "truncated")}, destructive=destructive)
        return {"ok": True, "kind": "screen", **self.state(), "check_dir": str(cd), "destructive": destructive,
                "metrics": {k: v for k, v in sc.items() if k not in ("per_problem",)}}

    # ------------------------------------------------------------------ submit
    def do_submit(self, patch_path: str, notes_path: str | None = None, *, expected_fingerprint=None) -> dict:
        st = self.state()
        p = Path(patch_path) if Path(patch_path).is_absolute() else (self.sandbox / patch_path).resolve()
        try:
            p = self._validate_patch(str(p))
        except guard.GuardViolation as e:
            return {"ok": False, "error": str(e), **st}
        dst = self.sdir / "patch"
        with tempfile.TemporaryDirectory(prefix="submit-", dir=self.sdir) as staging:
            staged = Path(staging) / "patch"
            shutil.copytree(p, staged)
            if expected_fingerprint is not None and patch_fingerprint(staged) != expected_fingerprint:
                return {"ok": False, "error": "patch files changed since the successful screen check", **st}
            if dst.exists():
                shutil.rmtree(dst)
            staged.replace(dst)
        notes = None
        if notes_path:
            n = (self.sandbox / notes_path).resolve()
            if n.is_file() and n.is_relative_to(self.sandbox):
                shutil.copy(n, self.sdir / "NOTES.md"); notes = str(self.sdir / "NOTES.md")
        self.submitted = str(dst)
        man = json.loads((dst / "manifest.json").read_text())
        self.log("submit", patch=str(dst), notes=notes, n_changed=man.get("n_changed"), body_deltas=man.get("body_deltas", []))
        return {"ok": True, "patch_dir": str(dst), "notes": notes, "checks_used": self.check_budget - self.checks_left, "body_values_changed": man.get("n_changed", 0), **st}

    def _auto_submit_watch(self):
        """A18d: on time-out or ABORT (money) submit the last patch whose screen check was not destructive; last message -> NOTES."""
        while True:
            time.sleep(5)
            reason = None
            if (self.sdir / "ABORT").exists():
                reason = "budget_abort"
            elif self._deadline_passed():
                reason = "time_limit"
            if reason is None:
                continue
            candidate = self.last_screen_ok_patch
            info = {"auto_submitted": False, "reason": reason, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "candidate": candidate[0] if candidate else None, "skipped_destructive_candidate": self.last_screen_bad_patch}
            try:
                if candidate and not self.submitted:
                    path, fingerprint = candidate
                    r = self.do_submit(path, expected_fingerprint=fingerprint)
                    info["auto_submitted"] = bool(r.get("ok")); info["submit_result"] = r
                    if info["auto_submitted"]:
                        self.auto_submitted = True
                lm = self.sdir / "last_message.md"
                if lm.exists() and not (self.sdir / "NOTES.md").exists():
                    shutil.copy(lm, self.sdir / "NOTES.md"); info["notes_from"] = "last_message.md"
            except Exception as e:  # noqa: BLE001
                info["error"] = f"{type(e).__name__}: {e}"
            (self.sdir / "AUTO_SUBMIT.json").write_text(json.dumps(info, indent=1, default=str))
            self.log("auto_submit", **info)
            return


def main() -> None:
    rpc_out = sys.stdout  # P17 protocol hygiene: stdout carries JSON-RPC only; every print goes to stderr
    sys.stdout = sys.stderr
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--check-budget", type=int, default=3)
    ap.add_argument("--time-limit-min", type=float, default=120)
    args = ap.parse_args()
    k = LoopKernel(args)
    rpc_out.write(json.dumps({"id": 0, "ok": True, "result": {"ready": True, "task": TASK, "session": k.session_id, "scope": k.scope, "checks_left": k.checks_left, "minutes_left": k.state()["minutes_left"],
                                                                 "stubbed": len(k.stubbed), "n_tensors": len(k.catalogue), "value_limit": VALUE_LIMIT, "screen": k.screen_info, "namespace": k.ns["describe_namespace"]()}}, default=str) + "\n")
    rpc_out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:  # noqa: BLE001
            rpc_out.write(json.dumps({"id": None, "ok": False, "error": f"bad request: {e}"}) + "\n"); rpc_out.flush(); continue
        rid, method, params = req.get("id"), req.get("method"), req.get("params", {})
        try:
            if method == "exec":
                res = k.do_exec(params["code"])
            elif method == "check":
                res = k.do_check(params["patch_path"], params["kind"])
            elif method == "eval_screen":
                res = k.do_eval_screen(params["check_dir"])
            elif method == "submit":
                res = k.do_submit(params["patch_path"], params.get("notes_path"))
            elif method == "state":
                res = {"ok": True, "n_exec": k.exec_count, "submitted": k.submitted, "auto_submitted": k.auto_submitted, "pending": (str(k.pending["check_dir"]) if k.pending else None), **k.state()}
            elif method == "shutdown":
                k.log("shutdown")
                rpc_out.write(json.dumps({"id": rid, "ok": True, "result": {"bye": True}}) + "\n"); rpc_out.flush(); break
            else:
                res = {"ok": False, "error": f"unknown method {method}"}
        except Exception as e:  # noqa: BLE001
            res = {"ok": False, "error": f"kernel error: {type(e).__name__}: {e}"}
            k.log("error", method=method, error=res["error"], trace=traceback.format_exc()[-1200:])
        rpc_out.write(json.dumps({"id": rid, **res}, default=str) + "\n")
        rpc_out.flush()


if __name__ == "__main__":
    main()
