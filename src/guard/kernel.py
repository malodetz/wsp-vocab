"""Editor kernel (SPEC §8.1.2, §8.4; amendments v1.4 A18/A20/A21/A24): the persistent Python process behind
wsp_python / wsp_check / wsp_submit.

  python src/guard/kernel.py --session <id> --scope S1|S2 --check-budget B --tokens <tokens.json> --start-patch <dir> --time-limit-min 120

JSON-RPC over stdin/stdout. Every result carries minutes_left / checks_left / forwards_left (A18a).
  exec        guard-checked code in a restricted namespace; wall limit 300 s per call (A18b); stdout returned even on
              timeout (kernel state kept); a call with > 20 patched forwards is flagged "automated sweep" (A20)
  check       probe (§7.2 on DEV-EDIT + drift_old + CONTROL NLL change, A21) | mini (15 fixed DEV-EDIT problems, A24)
  submit      final patch (+ optional notes)
  fwd_patched (namespace, A20) patched forward passes on SELECT texts only: F = 300 calls, <= 64 texts per call, logged
Auto-submit (A18d): on time-out or an ABORT file the last patch that passed a probe check is submitted
(auto_submitted flag), the editor's last message (last_message.md) becomes NOTES.md.
DEV-VAL and TEST are not present in this process in any form.
P5' (step 0a / kernel tools): the brief is generated per model + backend (environment_doc(): T3 = LFM2.5-2.6B on torch —
D=2048, 30 layers, V=128,000, untied S1u rows, no exportable bias, reservoir ids in replace mode); the offline gates of
P5' steps 2/3 are exposed as namespace tools check_output_precision(patch) and check_input_agreement(patch).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MINI_MAX_OLD_TOKENS = 1024
EXEC_WALL_LIMIT = 300      # A18b
F_BUDGET = 300             # A20: patched forward calls per session
F_MAX_TEXTS = 64           # A20
SWEEP_FLAG = 20            # A20: > 20 patched forwards inside one wsp_python call
CONTROL_NLL_FLAG = 0.05    # A21
KERNEL_BUDGET_GB = float(os.environ.get("WSP_KERNEL_BUDGET_GB", "20"))  # P17: kernel peak budget (MLX memory limit + watchdog); v2: env-configurable
MLX_CACHE_GB = 2           # P17: MLX free-cache cap
FWD_MAX_TOKENS = 16_384    # P17: total tokens per fwd_patched call (texts x tokens), beyond this the call is refused
FWD_MAX_LAYERS = 8         # P17: layers recorded per fwd_patched call
LOGITS_MAX_TOKENS = 512    # P17: full-vocabulary logits(texts) limited to this many tokens per text
# P20 memory guardrails, ported to Linux in v2 P0: the thresholds come from src/guard/meminfo.py, the same module
# runs/jobwrap.sh reads (defaults 0.70/0.80/0.90/0.10 of MemTotal for warn/refuse/abort/free-floor; env overrides
# WSP_MEM_WARN_GB, WSP_MEM_REFUSE_GB, WSP_WATCHDOG_ABORT_GB, WSP_MEM_FREE_FLOOR_GB). The kernel warns the editor at
# MEM_WARN_GB RSS, refuses new wsp_python calls above MEM_REFUSE_GB (checks/submit keep working); the watchdog aborts
# the whole session at WATCHDOG_ABORT_GB process-tree RSS or below MEM_FREE_FLOOR_GB system memory.
from src.backend.serialize import load_arrays, save_arrays, to_numpy  # noqa: E402
from src.guard.meminfo import mem_available_gb as _mem_available_gb, rss_gb as _rss_gb, thresholds as _thresholds  # noqa: E402

_TH = _thresholds()
MEM_TOTAL_GB = _TH["mem_total_gb"]
MEM_WARN_GB = _TH["warn_gb"]
MEM_REFUSE_GB = _TH["refuse_gb"]
WATCHDOG_ABORT_GB = _TH["abort_gb"]
MEM_FREE_FLOOR_GB = _TH["floor_gb"]


def patch_fingerprint(path: Path) -> tuple[bytes | None, ...]:
    """Fingerprint the files consumed by PatchedEngine, including optional body deltas."""
    names = ("manifest.json", "tokens.json", "delta.safetensors", "body_deltas.safetensors")
    return tuple(hashlib.sha256((path / n).read_bytes()).digest() if (path / n).is_file() else None for n in names)


class ForwardBudget:
    """A20: F calls per session, at most F_MAX_TEXTS texts per call (unit-tested in tests/test_kernel_rules.py)."""
    def __init__(self, total: int = F_BUDGET, max_texts: int = F_MAX_TEXTS):
        self.total, self.max_texts, self.used = total, max_texts, 0

    @property
    def left(self) -> int:
        return self.total - self.used

    def charge(self, units: float) -> int:
        """Charge fractional forward units (a manual layer pass costs tokens / FWD_MAX_TOKENS); returns whole units charged."""
        self._frac = getattr(self, "_frac", 0.0) + units
        whole = int(self._frac)
        self._frac -= whole
        if whole > self.left:
            raise RuntimeError(f"forward budget exhausted (F = {self.total} patched forward calls per session)")
        self.used += whole
        return whole

    def take(self, n_texts: int) -> int:
        if self.used + 1 > self.total:
            raise RuntimeError(f"forward budget exhausted (F = {self.total} patched forward calls per session)")
        if n_texts > self.max_texts:
            raise RuntimeError(f"at most {self.max_texts} texts per fwd_patched call (got {n_texts})")
        if n_texts < 1:
            raise RuntimeError("fwd_patched needs at least one text")
        self.used += 1
        return self.left


def run_with_timeout(func, timeout_s: float):
    """Run func in a thread; on timeout inject an exception (pure-Python code stops at the next bytecode; MLX ops
    finish first), keep all state. Returns (result, exception, timed_out)."""
    result = {}
    done = threading.Event()

    def target():
        try:
            result["value"] = func()
        except BaseException as e:  # noqa: BLE001
            result["exc"] = e
        finally:
            done.set()

    th = threading.Thread(target=target, daemon=True)
    th.start()
    if not done.wait(timeout_s):
        tid = None
        for t, ident in threading._active.items():  # noqa: SLF001
            if t is th:
                tid = ident
        if tid is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(TimeoutError(f"wsp_python wall limit of {int(timeout_s)} s reached; execution interrupted, kernel state kept")))
        done.wait(60)
        return result.get("value"), result.get("exc", TimeoutError("wall limit")), True
    return result.get("value"), result.get("exc"), False


class Data:
    """Visible data: SELECT (problems + M0 answers) and DEV-EDIT (problems + M0 answers). Never DEV-VAL/TEST."""

    def __init__(self):
        from src.eval.runner import load_problems

        def with_answers(part):
            probs = load_problems(part)
            ans = {}
            env_key = "WSP_SELECT_ANSWERS" if part == "select" else f"WSP_{part.upper()}_ANSWERS"
            p = Path(os.environ[env_key]) if os.environ.get(env_key) else ROOT / "runs" / f"m0_{part}" / "outputs.jsonl"  # v2: T3 answers live elsewhere (WSP_SELECT_ANSWERS / WSP_DEV_EDIT_ANSWERS)
            if p.exists():
                for l in p.read_text().splitlines():
                    if l.strip():
                        r = json.loads(l)
                        ans[r["question_id"]] = r["text"]
            return probs, ans

        self.select, self.select_answers = with_answers("select")
        self.dev_edit, self.dev_edit_answers = with_answers("dev_edit")
        self.select_prompts = [q["question_content"] + "\n" + (q["starter_code"] or "") for q in self.select]
        self.select_answer_list = [self.select_answers.get(q["question_id"], "") for q in self.select]
        self.code_aux = [json.loads(l)["text"] for l in (ROOT / "data" / "code_aux_stdlib.jsonl").read_text().splitlines() if l.strip()]

    def describe(self) -> dict:
        return {
            "select": f"{len(self.select)} problems (fields: question_id, question_content, starter_code, platform, difficulty); data.select_prompts: problem texts; data.select_answer_list: M0 answers on SELECT; data.code_aux: {len(self.code_aux)} stdlib sources",
            "dev_edit": f"{len(self.dev_edit)} problems; data.dev_edit_answers: M0 answers ({len(self.dev_edit_answers)})",
        }


MODEL_FACTS = {  # brief facts per base model (P5' step 0a: the brief must describe the model the session actually runs on)
    "lfm2": {"name": "LiquidAI/LFM2.5-2.6B @7141b56 (T3 testbed, D7)", "V": 128_000, "D": 2048, "n_layers": 30, "tied": True, "bias": False,
             "layers_doc": "keys 'embed', 0..29, 'final'", "reservoir": "125018..127999 (2,982 untrained padding rows; the session's new ids are reservoir ids = replace mode)",
             "extra": "untied scope S1u (D18): the export writes a SEPARATE lm_head.weight, so U_new and E_in_new are independent rows although base.E is tied"},
    "qwen35": {"name": "Qwen/Qwen3.5-4B @851bf6e (v1 continuity reference)", "V": 248_320, "D": 2560, "n_layers": 32, "tied": True, "bias": True,
               "layers_doc": "keys 'embed', 0..31, 'final'", "reservoir": "v1 add-rows mode: new ids V, V+1, ...", "extra": "bias b is exportable on the v1 harness"},
}


def environment_doc(model: str = "lfm2", backend: str | None = None) -> dict:
    """The kernel brief (objects / rules) for one model + backend. P5' step 0a: T3-aware — D=2048, 30 layers, V=128,000,
    untied S1u rows, NO exportable bias (b must be all zero; tools/export_t3.py refuses non-zero b), torch backend
    (no mlx text). The v1 Qwen/mlx wording survives only for model='qwen35'."""
    f = MODEL_FACTS[model if model in MODEL_FACTS else "qwen35"]
    if backend is None:
        from src.backend import current_backend

        backend = current_backend()
    D, V, n = f["D"], f["V"], f["n_layers"]
    torch = backend == "torch"
    bias_doc = ("b (m,) bias — NOT exportable on this model (the head has no bias): omit it or keep it all-zero; tools/export_t3.py refuses non-zero b" if not f["bias"]
                else "b (m,) bias")
    tensor_path = (f"torch parameter path, short form accepted, e.g. '{'model.layers.0.ffn_norm.weight' if model == 'lfm2' else 'layers.0.input_layernorm.weight'}'" if torch else "mlx path")
    mods = ("numpy, torch (module `th`), and a seeded numpy generator (np.random.default_rng(seed) is allowed)" if torch
            else "numpy, mlx.core, mlx.nn, and a seeded numpy generator (np.random.default_rng(seed) is allowed)")
    return {
        "model": f["name"], "backend": backend, "V": V, "D": D, "n_layers": n, "tied": f["tied"], "reservoir": f["reservoir"], "note": f["extra"],
        "objects": {
            "base": f"the ORIGINAL model (read-only): base.model ({'HF Lfm2ForCausalLM on torch' if torch else 'mlx-lm model'}), base.hf (tokenizers.Tokenizer), base.old_encode(text) -> old-token ids, base.old_decode(ids) -> text, base.prompt_ids(messages) -> chat-templated ids ({'the LFM2.5 template ends with <think>: the model always thinks' if model == 'lfm2' else 'enable_thinking=False'}), base.logits(ids) / base.hidden(ids), base.generate(prompt_ids, max_old_tokens) -> greedy generation dict (forward passes of the original model are unlimited; session time is the limit)",
            "tok": "the PATCHED tokenizer for this session's token set: tok.encode(text) -> ids where each new token replaces its sequence (disabled tokens are never produced), tok.decode(ids), tok.patch (TokenPatch: seq_of {new_id: tuple(old ids)}, id_of, new_ids, m, replace(old_ids), expand(ids), disabled)",
            "data": "SELECT (visible): data.select (list of problem dicts), data.select_prompts (problem texts), data.select_answer_list (the original model's answers on SELECT), data.code_aux (Python stdlib sources). DEV-EDIT (visible): data.dev_edit (problems), data.dev_edit_answers (original model's answers). No other data exists in the kernel.",
            "start_rows": f"the starting state of the new rows for this session: {{'init': label, 'E_in_new': (m x {D}) float32, 'U_new': (m x {D}) float32, 'b': (m,) float32 (all zero on a model without head bias)}} (S0 start: 'E_new' instead)",
            "baseline_probe": "dict: per-token DEV-EDIT probe metrics of the START patch (free of charge): keys 'tokens' {new_id: {text, n_probes, calib_out, emit_recall, KL_in_first, KL_in_next8, top1_in_first}}, 'overall' {...}, 'drift_old'",
            "acts(texts, layers=None, max_tokens=2048, positions=None) / hidden_states(...)": f"per-layer hidden states of the ORIGINAL model, teacher-forced on tok.encode(text): float32 numpy copies, ONLY the requested layers and positions (one (n_pos x {D}) array per text; all positions if positions=None): {f['layers_doc']}; 'final' is the normalised state the output matrix multiplies. Example: H = hidden_states(texts, layers=[0, {n - 1}], positions=[-1])",
            "free_memory()": f"releases cached memory and runs the garbage collector; returns rss_gb and the backend's counters before and after (torch: VRAM allocated/reserved GB via gc + torch.cuda.empty_cache(); mlx: MLX active/cache GB). Every tool result carries rss_gb (process memory): wsp_python warns above {MEM_WARN_GB:.1f} GB, refuses new calls above {MEM_REFUSE_GB:.1f} GB, the watchdog aborts the whole session at {WATCHDOG_ABORT_GB:.1f} GB process-tree RSS (defaults 0.70/0.80/0.90 of MemTotal = {MEM_TOTAL_GB:.1f} GB on this host; env-configurable, see src/guard/meminfo.py).",
            "logits(texts, ids=None, top_k=None, positions=None, max_tokens=2048)": "ORIGINAL-model logits (float32 numpy), one array per text: (T x V), or (T x len(ids)), or top-k values",
            "fwd_patched(patch, texts, layers=None, positions=None)": f"A20: forward passes of the PATCHED model (your candidate rows / body deltas) on SELECT texts ONLY. patch = a patch directory written with write_patch() or a dict {{'E_in_new':..., 'U_new':..., 'b':..., 'body_deltas':..., 'disabled': [...]}} (any subset; missing pieces come from the start rows). texts: 1..64 strings that must be (slices of) SELECT texts. Returns {{'hidden': {{layer: [float32 (T x {D}) per text]}}, 'logits': [float32 (n_pos x V) per text]}} with logits at the last position of each text unless positions=[...] (negative indices allowed); the new rows sit at their reservoir ids inside the V columns. Budget: 300 calls per session; every call is logged. Example: r = fwd_patched('p1', data.select_answer_list[:8], layers=[0, {n - 1}]); print([x.shape for x in r['hidden'][{n - 1}]]); print(r['logits'][0][0, -8:])",
            "seq_positions(new_id=None, limit=2000)": "positions where the new tokens' sequences occur (token level) in SELECT texts: {new_id: [[kind, doc_index, char_start, char_end], ...]} with kind in {'prompt', 'answer', 'aux'}; use get_text(kind, doc_index) to fetch the text. Example: P = seq_positions(); t = get_text(*P[sorted(P)[0]][0][:2]); print(t[P[sorted(P)[0]][0][2]:P[sorted(P)[0]][0][3]])",
            "get_text(kind, doc_index)": "SELECT text by kind ('prompt' = data.select_prompts, 'answer' = data.select_answer_list, 'aux' = data.code_aux)",
            "E": f"the original embedding matrix (tied: also the base model's output matrix), shape (V={V}, D={D}), read-only; new ids are reservoir rows inside V ({f['reservoir']})",
            "V, D": f"{V}, {D}",
            "write_patch(out_dir, E_in_new=None, U_new=None, b=None, E_new=None, body_deltas=None, disabled=None)": f"one-call patch builder: writes a patch directory inside your sandbox. S1/S1u: E_in_new (m x {D}) input rows and/or U_new output rows, {bias_doc}; S2 additionally body_deltas=[{{'tensor': '{tensor_path}', 'indices': flat indices, 'values': values}}] (<= 0.02% of all parameters); disabled=[new_ids] turns tokens off (output row = original reservoir row, never emitted). Missing pieces default to the start rows. Returns the patch directory path. Example: p = write_patch('p1', E_in_new=start_rows['E_in_new'] + delta, disabled=[])",
            "check_output_precision(patch)": "P5' offline OUTPUT-role gate of a candidate patch on the stored teacher-forced states of the greedy SELECT texts (FIT split; no forward, no check budget): per token precision/recall of 'merged row beats every base logit' at positions where the base argmax is t1, against the greedy continuation; overall false-emission rate",
            "check_input_agreement(patch, max_docs=6, occ_per_doc=200, after=16)": "P5' offline INPUT-role gate of a candidate patch: patched forward of HOLD SELECT texts re-encoded with the merges vs the original encoding — argmax agreement and KL at the position after each merged token and over the next 16 positions, per token and overall (charges forward budget)",
            "check_durations": "measured durations of the checks (one source of truth): {'probe_min': ..., 'mini_min': ...}",
            ("np, th, rng" if torch else "np, mx, nn, rng"): mods,
            "memory": "hidden-state helpers return float32 copies of only what you ask for (layers=, positions=); keep RSS low: del large arrays, call free_memory()",
            "builtins": "len range enumerate zip map filter list tuple dict set frozenset int float str bool sum min max abs round sorted reversed any all print Exception ValueError TypeError RuntimeError AssertionError ArithmeticError IndexError KeyError iter next slice divmod pow complex callable repr hasattr isinstance type dir help getattr vars object super classmethod staticmethod property issubclass id hash format",
        },
        "rules": "Blocked (statically and dynamically): autograd, optimisers, lstsq/solve/pinv/inv, sklearn, scipy.optimize, files, network, processes. Allowed: SVD/QR/eigh/det/matrix_rank/norm of numpy.linalg, classes and functions, attribute assignment on your own objects, seeded numpy.random. The patched model runs on DEV-EDIT ONLY through wsp_check; patched forward passes on SELECT through fwd_patched (budgeted).",
    }


ENVIRONMENT_DOC = environment_doc("lfm2")  # default brief: the T3 testbed on the active backend (P5' step 0a)


def describe_environment(model: str = "lfm2", backend: str | None = None) -> dict:
    return environment_doc(model, backend)


class DrafterView:
    """Read-only float32 numpy view of the T3 drafter (LiquidAI/LFM2.5-2.6B-DSpark @458ceda) for P4/P5 design: the only
    vocabulary-sized tensors are markov_head.markov_w1/w2 [128000, 256]; no embedding / lm_head (it reuses the target's)."""

    def __init__(self, path: str | None = None):
        from safetensors import safe_open

        if path is None:
            from src.model.base import t3_model_dir

            path = t3_model_dir("drafter")
        self.path = str(path)
        self.config = json.loads((Path(path) / "config.json").read_text())
        self._t: dict[str, object] = {}
        with safe_open(str(Path(path) / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                a = f.get_tensor(k).float().numpy()
                a.flags.writeable = False
                self._t[k] = a
        self.markov_w1 = self._t["markov_head.markov_w1.weight"]
        self.markov_w2 = self._t["markov_head.markov_w2.weight"]
        self.fc = self._t["fc.weight"]
        self.hidden_norm = self._t["hidden_norm.weight"]
        self.norm = self._t["norm.weight"]
        self.confidence_head_proj_weight = self._t["confidence_head.proj.weight"]
        self.confidence_head_proj_bias = self._t["confidence_head.proj.bias"]

    def describe(self) -> dict:
        return {"path": self.path, "config": {k: self.config[k] for k in ("block_size", "markov_rank", "dflash_config", "rope_is_neox_style", "num_hidden_layers") if k in self.config},
                "tensors": {k: list(v.shape) for k, v in self._t.items() if k in ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight", "fc.weight", "hidden_norm.weight", "norm.weight", "confidence_head.proj.weight")},
                "note": "read-only float32 numpy arrays (writeable=False); the drafter has no embedding or lm_head; layers.<i>.* are available through drafter._t"}


def hidden_states_torch(engine, ids: list[int], layers=None) -> dict:
    """Per-layer hidden states of a torch engine (base or patched: goes through engine._embed) as float32 numpy copies.
    Keys: 'embed', 0..n-1 (output of decoder layer i), 'final' (after the final norm). Only the requested layers are copied."""
    import torch

    x = torch.tensor([ids], dtype=torch.long, device=engine.device)
    emb = engine._embed(x) if hasattr(engine, "_embed") else engine.E[x]
    out = engine.model.model(inputs_embeds=emb, output_hidden_states=True)
    hs = out.hidden_states  # [embeddings, out_layer_0, ..., out_layer_{n-1}]
    want = set(layers) if layers is not None else None
    per = {}
    if want is None or "embed" in want:
        per["embed"] = to_numpy(hs[0][0])
    for i in range(len(hs) - 1):
        if want is None or i in want:
            per[i] = to_numpy(hs[i + 1][0])
    per["final"] = to_numpy(out.last_hidden_state[0])
    return per


class Kernel:
    def __init__(self, args):
        self.session_id = args.session
        self.sdir = (ROOT / "sessions" / self.session_id).resolve()
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.sandbox = self.sdir / "sandbox"
        self.sandbox.mkdir(parents=True, exist_ok=True)
        args.tokens = str(Path(args.tokens).resolve())
        if args.start_patch:
            args.start_patch = str(Path(args.start_patch).resolve())
        self.scope = args.scope
        from src.backend import current_backend

        self.backend = current_backend()  # 'mlx' (Darwin default) or 'torch' (P0 port); free_memory() and the brief text follow it
        self.check_budget = args.check_budget
        self.checks_left = args.check_budget
        self.t_start = time.time()
        self.time_limit = args.time_limit_min * 60
        self.exec_count = 0
        self.submitted = None
        self.last_probe_ok_patch = None  # (path, fingerprint of the bytes actually probed)
        self.last_probe_flagged_patch = None
        self.pending_mini_run = None
        self.auto_submitted = None
        self.fwd = ForwardBudget()
        self._fwd_in_exec = 0
        self._proxy_reg: dict[int, object] = {}
        self._official_depth = 0
        self._manual_tokens = 0
        self._manual_tokens_this_call = 0
        self._fpe = None
        self._body_originals: dict[str, object] = {}
        os.chdir(self.sandbox)
        from src.guard import guard
        from src.model.base import D, V, BaseEngine
        from src.tok.patch import PatchedTokenizer, TokenPatch

        self.guard = guard
        self.log("start", {"scope": self.scope, "check_budget": self.check_budget, "time_limit_min": args.time_limit_min, "tokens": args.tokens, "start_patch": args.start_patch, "rules": "v1.4 (A18-A24)"})
        from src.model.base import t3_model_dir

        self.model_name = getattr(args, "model", "qwen35")
        self.base = BaseEngine(None if self.model_name == "qwen35" else t3_model_dir())
        self.patch = TokenPatch.load(args.tokens)
        self.tok = PatchedTokenizer(self.base.hf, self.patch)
        self.data = Data()
        self.np = np
        self.mx = self.nn = None
        self.th = None
        self.drafter = None
        self.rng = np.random.default_rng(0)
        if self.backend == "torch":
            import torch

            self.th = torch
            self.stubbed = guard.install_dynamic_stubs(np=np) + guard.install_torch_stubs(torch)
            self.log("dynamic_stubs_installed", {"n": len(self.stubbed), "backend": "torch"})
            self.V, self.D = int(self.base.V), int(self.base.D)
            self.E = self.base.E
            self.E_hash0 = self._hash_E()
            m = self.base.model
            self._layer_ids = {id(l) for l in m.model.layers}
            self._official_ids = {id(m), id(m.model)}
            if self.model_name == "lfm2":
                try:
                    self.drafter = DrafterView()
                    self.log("drafter_loaded", {"path": self.drafter.path, "markov": list(self.drafter.markov_w1.shape)})
                except Exception as e:  # noqa: BLE001
                    self.log("drafter_unavailable", {"error": f"{type(e).__name__}: {e}"})
        else:
            import mlx.core as mx
            import mlx.nn as nn

            self.mx, self.nn = mx, nn
            # P17: cap the MLX free cache (default = unbounded memory limit) and set the kernel budget as the memory limit
            mx.set_cache_limit(MLX_CACHE_GB * 2**30)
            mx.set_memory_limit(KERNEL_BUDGET_GB * 2**30)
            self.stubbed = guard.install_dynamic_stubs(mx=mx, nn=nn, np=np)
            self.log("dynamic_stubs_installed", {"n": len(self.stubbed)})
            self.V, self.D = V, D
            self.E = self.base.model.language_model.model.embed_tokens.weight
            self.E_hash0 = self._hash_E()
            self._layer_ids = {id(l) for l in self.base.model.language_model.model.pipeline_layers}
            top = self.base.model
            lm = getattr(top, "language_model", None)
            self._official_ids = {id(x) for x in (top, lm, getattr(lm, "model", None)) if x is not None}

        self.start_patch = Path(args.start_patch) if args.start_patch else None
        self.ns = self._make_namespace()
        self.start_rows = None
        if self.start_patch and (self.start_patch / "delta.safetensors").exists():
            d = load_arrays(self.start_patch / "delta.safetensors") if self.backend == "torch" else mx.load(str(self.start_patch / "delta.safetensors"))
            man = json.loads((self.start_patch / "manifest.json").read_text())
            f = (lambda a: np.asarray(a, dtype=np.float32)) if self.backend == "torch" else (lambda a: np.array(a.astype(mx.float32)))
            if "E_new" in d:
                self.start_rows = {"scope": "S0", "E_new": f(d["E_new"])}
            else:
                self.start_rows = {"scope": "S1", "E_in_new": f(d["E_in_new"]), "U_new": f(d["U_new"]) if "U_new" in d else f(d["E_in_new"]), "b": f(d["b"]) if "b" in d else np.zeros(self.patch.m, dtype=np.float32)}
            self.start_rows["init"] = man.get("author", "?")
            self.ns["start_rows"] = self.start_rows
            self.log("start_rows_loaded", {"from": str(self.start_patch), "keys": list(self.start_rows.keys())})
        # A18h: baseline probe of the start patch (precomputed by the orchestrator), check durations (A18f)
        self.durations = json.loads((ROOT / "runs" / "check_durations.json").read_text()) if (ROOT / "runs" / "check_durations.json").exists() else {}
        bp = ROOT / "runs" / f"baseline_probe_{self.start_patch.name if self.start_patch else 'none'}.json"
        self.baseline_probe = json.loads(bp.read_text()) if bp.exists() else {"note": "not precomputed", "tokens": {}}
        self.ns["baseline_probe"] = self.baseline_probe
        self.ns["check_durations"] = self.durations
        self.control_nll_base = None
        cn = ROOT / "runs" / ("p0_t3/control_nll_lfm2.json" if self.model_name == "lfm2" else "control_nll_base.json")  # per-model reference (T3: runs/p0_t3)
        if cn.exists():
            self.control_nll_base = json.loads(cn.read_text())["control_nll_base"]
        else:
            self.control_nll_base = None  # measured on first use (base engine) and kept for the session
        # SELECT corpus and sequence positions (A18h/A20)
        self._select_kinds = {"prompt": self.data.select_prompts, "answer": self.data.select_answer_list, "aux": self.data.code_aux}
        self._select_corpus = "\n\x00\n".join(self.data.select_prompts) + "\n\x00\n" + "\n\x00\n".join(self.data.select_answer_list) + "\n\x00\n" + "\n\x00\n".join(self.data.code_aux)
        self.ns["seq_positions_index"] = self._build_seq_index()
        self.log("ready", {"forwards_budget": self.fwd.total, "exec_wall_limit_s": EXEC_WALL_LIMIT, "durations": self.durations, "baseline_probe_tokens": len(self.baseline_probe.get("tokens", {}))})
        threading.Thread(target=self._auto_submit_watch, daemon=True).start()

    # ------------------------------------------------------------------ logging / integrity / state
    def log(self, event: str, *dicts, **kw) -> None:
        for d in dicts:
            kw.update(d)
        rec = {"t": time.time(), "event": event, **kw}
        with (self.sdir / "kernel_log.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def _hash_E(self) -> str:
        import hashlib
        h = hashlib.sha256()
        h.update(to_numpy(self.E).tobytes())  # float32 view of the embedding (mlx or torch)
        return h.hexdigest()

    def _check_E_intact(self) -> bool:
        return self._hash_E() == self.E_hash0

    def _deadline_passed(self) -> bool:
        return time.time() - self.t_start > self.time_limit

    def rss_gb(self) -> float:
        """Current resident size of the kernel process. Linux: /proc/self/statm (v2 P0); Darwin: the v1 path
        (mach_task_basic_info via ctypes, fallback peak RSS in bytes) — see src/guard/meminfo.rss_gb."""
        return _rss_gb()

    # ---- backend memory helpers (torch: CUDA allocator counters; mlx: as in v1)
    def _peak_reset(self) -> None:
        if self.backend == "torch":
            self.th.cuda.reset_peak_memory_stats()
        else:
            self.mx.reset_peak_memory()

    def _peak_gb(self) -> float:
        return (self.th.cuda.max_memory_allocated() if self.backend == "torch" else self.mx.get_peak_memory()) / 1e9

    def _clear_cache(self) -> None:
        if self.backend == "torch":
            self.th.cuda.empty_cache()
        else:
            self.mx.clear_cache()

    def state(self) -> dict:
        return {"minutes_left": round(max(0.0, (self.time_limit - (time.time() - self.t_start)) / 60), 1), "checks_left": self.checks_left, "forwards_left": self.fwd.left, "rss_gb": round(self.rss_gb(), 1)}

    # ------------------------------------------------------------------ namespace
    def _make_namespace(self) -> dict:
        from src.guard import guard
        from src.tok.patch import TokenPatch

        base, tok, data = self.base, self.tok, self.data
        mx, np_ = self.mx, self.np
        kernel = self

        def acts(texts, layers=None, max_tokens=2048, positions=None):
            """Per-layer hidden states of the ORIGINAL model: float32 numpy copies, only the requested layers and
            positions (P20: no internal copies kept). Keys: 'embed', 0..31, 'final'."""
            if kernel.backend == "torch":  # v2 P1': per-layer states through HF output_hidden_states (engine-agnostic)
                out_all_t: dict = {}
                for t in texts if isinstance(texts, (list, tuple)) else [texts]:
                    enc = tok.encode(t)[:max_tokens]
                    if not enc:
                        continue
                    T = len(enc)
                    rows = [p if p >= 0 else T + p for p in positions] if positions is not None else None
                    per = hidden_states_torch(base, enc, layers)
                    if rows is not None:
                        per = {kk: v[rows] for kk, v in per.items()}
                    for kk, v in per.items():
                        out_all_t.setdefault(kk, []).append(v)
                return out_all_t
            from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask

            inner = base.model.language_model.model
            want = set(layers) if layers is not None else None
            out_all: dict = {}
            for t in texts if isinstance(texts, (list, tuple)) else [texts]:
                enc = tok.encode(t)[:max_tokens]
                if not enc:
                    continue
                T = len(enc)
                rows = [p if p >= 0 else T + p for p in positions] if positions is not None else None
                rows_ax = mx.array(rows) if rows is not None else None

                def take(h_arr):
                    a = h_arr[0] if getattr(h_arr, "ndim", 0) == 3 else h_arr
                    if rows_ax is not None:
                        a = a[rows_ax]
                    return np.array(a.astype(mx.float32))

                h = inner.embed_tokens(mx.array([enc]))
                fa = create_attention_mask(h, None)
                ss = create_ssm_mask(h, None)
                per = {}
                if want is None or "embed" in want:
                    per["embed"] = take(h)
                for i, layer in enumerate(inner.pipeline_layers):
                    h = layer(h, mask=ss if layer.is_linear else fa, cache=None)
                    if want is None or i in want:
                        per[i] = take(h)
                hn = inner.norm(h)
                if want is None or "final" in want:
                    per["final"] = take(hn)
                del h, hn
                for kk, v in per.items():
                    out_all.setdefault(kk, []).append(v)
            return out_all

        def logits(texts, ids=None, top_k=None, positions=None, max_tokens=2048):
            outs = []
            for t in texts if isinstance(texts, (list, tuple)) else [texts]:
                enc = tok.encode(t)[:max_tokens]
                if ids is None and top_k is None and (positions is None or len(positions) > 64) and len(enc) > LOGITS_MAX_TOKENS:
                    raise guard.GuardViolation(f"full-vocabulary logits are limited to {LOGITS_MAX_TOKENS} tokens per text (got {len(enc)}); pass ids=..., top_k=... or positions=[...]")  # P17
                if kernel.backend == "torch":
                    z = base.logits(enc)[0]
                    if positions is not None:
                        z = z[positions]
                    z = z.float()
                    if ids is not None:
                        z = z[:, list(ids)]
                    elif top_k is not None:
                        z = kernel.th.topk(z, top_k, dim=-1).values
                    outs.append(to_numpy(z))
                    continue
                z = base.model(mx.array([enc]))[0]
                if positions is not None:
                    z = z[positions]
                z = z.astype(mx.float32)
                if positions is not None:
                    z = z[positions]
                if ids is not None:
                    z = z[:, list(ids)]
                elif top_k is not None:
                    v = mx.topk(z, top_k, axis=-1)
                    z = v.values if hasattr(v, "values") else v
                outs.append(np.array(z))
            return outs

        def write_patch(out_dir, E_in_new=None, U_new=None, b=None, E_new=None, body_deltas=None, disabled=None, author="editor"):
            """One-call patch builder (see describe_namespace). Missing pieces default to the start rows."""
            from src.model.build_patch import write_patch as wp

            out = (kernel.sandbox / out_dir).resolve()
            if out == kernel.sandbox or not out.is_relative_to(kernel.sandbox):
                raise guard.GuardViolation("patches must be written inside the sandbox")
            m = kernel.patch.m
            sr = kernel.start_rows or {}
            E_in = np.asarray(E_in_new if E_in_new is not None else sr.get("E_in_new", sr.get("E_new")), dtype=np.float32).reshape(m, kernel.D)
            U = np.asarray(U_new if U_new is not None else sr.get("U_new", sr.get("E_new")), dtype=np.float32).reshape(m, kernel.D)
            bb = np.asarray(b if b is not None else sr.get("b", np.zeros(m)), dtype=np.float32).reshape(m)
            scope = "S2" if body_deltas else ("S0" if E_new is not None else "S1")
            if kernel.scope == "S0" and scope != "S0":
                raise guard.GuardViolation("session scope is S0: only a tied E_new is allowed")
            if kernel.scope != "S2" and body_deltas:
                raise guard.GuardViolation("body edits are only allowed in scope S2")
            extra = {}
            dis = sorted({int(x) for x in (disabled or [])})
            if dis:
                if any(x not in kernel.patch.seq_of for x in dis):
                    raise guard.GuardViolation("disabled ids must be new token ids of this session")
                extra["disabled_ids"] = dis
            arrays, metas, dtypes = {}, [], {}
            if body_deltas:
                for i, d in enumerate(body_deltas):
                    arrays[f"indices_{i}"] = np.asarray(d["indices"], dtype=np.int32)
                    arrays[f"values_{i}"] = np.asarray(d["values"], dtype=np.float32)
                    dtypes[f"indices_{i}"] = "i32"
                    if kernel.backend == "torch":
                        from src.backend.torch_engine import resolve_torch_param

                        tensor_path = resolve_torch_param(kernel.base.model, d["tensor"])[2]
                    else:
                        from src.model.tree_utils import resolve_tensor_path

                        tensor_path = resolve_tensor_path(kernel.base.model.parameters(), d["tensor"])
                    metas.append({"tensor": tensor_path, "n": int(len(d["indices"]))})  # P24: short paths accepted, stored resolved
                total = sum(mm["n"] for mm in metas)
                n_params_model = int(sum(pp.numel() for pp in kernel.base.model.parameters())) if kernel.backend == "torch" else 4_205_751_296
                limit = int(0.0002 * n_params_model)
                if total > limit:
                    raise guard.GuardViolation(f"S2 body edits change {total} values > 0.02% limit ({limit})")
                extra["body_deltas"] = metas
            if E_new is not None:
                En = np.asarray(E_new, dtype=np.float32).reshape(m, kernel.D)
                wp(out, kernel.patch, En, None, None, "S0", author=f"editor:{author}", session_id=kernel.session_id, extra=extra or None)
            else:
                wp(out, kernel.patch, E_in, U, bb, scope, author=f"editor:{author}", session_id=kernel.session_id, extra=extra or None)
            if body_deltas:
                save_arrays(out / "body_deltas.safetensors", arrays, dtypes)  # v2: backend-neutral (int32 indices, f32 values)
            # tokens.json carries the disabled set so the tokenizer never produces disabled tokens
            if dis:
                p2 = TokenPatch.load(out / "tokens.json")
                p2.disabled = set(dis)
                p2.save(out / "tokens.json")
            man = json.loads((out / "manifest.json").read_text())
            return {"patch_dir": str(out), "scope": scope, "n_changed": man["n_changed"], "body_values_changed": sum(mm["n"] for mm in metas), "disabled_ids": dis}

        def fwd_patched(patch, texts, layers=None, positions=None):
            """A20: patched forward passes on SELECT texts only (budgeted)."""
            if isinstance(texts, str):
                texts = [texts]
            texts = list(texts)
            if layers is not None and len(list(layers)) > FWD_MAX_LAYERS:
                raise kernel.guard.GuardViolation(f"at most {FWD_MAX_LAYERS} layers per fwd_patched call (got {len(list(layers))})")  # P17
            lens = [len(kernel._fpe.ptok.encode(t)[:4096]) if kernel._fpe is not None else len(kernel.tok.encode(t)) for t in texts]
            if sum(lens) > FWD_MAX_TOKENS:
                raise kernel.guard.GuardViolation(f"fwd_patched budget: texts x tokens = {sum(lens)} > {FWD_MAX_TOKENS} tokens per call; use fewer or shorter texts")  # P17
            left = kernel.fwd.take(len(texts))
            for t in texts:
                if not isinstance(t, str) or len(t) == 0:
                    raise kernel.guard.GuardViolation("texts must be non-empty strings")
                if t not in kernel._select_corpus:
                    raise kernel.guard.GuardViolation("fwd_patched accepts SELECT texts only (prompt / answer / aux texts or slices of them)")
            kernel._fwd_in_exec += 1
            kernel._peak_reset()
            cand = kernel._load_candidate(patch)
            outs_h: dict = {}
            outs_z = []
            for t in texts:
                enc = kernel._fpe.ptok.encode(t)[:4096]
                if not enc:
                    raise kernel.guard.GuardViolation("text tokenises to nothing")
                outs_h_t = kernel._hidden_by_layer(kernel._fpe, enc, layers)
                pos = list(positions) if positions is not None else None
                rows = None
                if pos is not None:  # P20: return only the requested positions of every requested layer
                    T = outs_h_t["final"].shape[0]
                    rows = [p if p >= 0 else T + p for p in pos]
                    outs_h_t = {kk: v[rows] for kk, v in outs_h_t.items()}
                for k, v in outs_h_t.items():
                    outs_h.setdefault(k, []).append(v)
                hf = outs_h_t["final"]
                if rows is None:
                    rows = [-1]
                hf = np.ascontiguousarray(hf[rows])
                if kernel.backend == "torch":
                    outs_z.append(to_numpy(kernel._fpe.logits_from_hidden(kernel.th.from_numpy(hf).to(kernel.base.device).to(kernel._fpe.E.dtype))))
                else:
                    outs_z.append(np.array(kernel._fpe.logits_from_hidden(kernel.mx.array(hf))))
            peak = round(kernel._peak_gb(), 2)
            kernel._clear_cache()
            kernel.log("fwd_patched", n_texts=len(texts), forwards_left=left, layers=layers, positions="given" if positions is not None else "last", patch=cand.get("patch_dir"), disabled=sorted(kernel._fpe.disabled), body_values_changed=cand.get("body_values_changed", 0), peak_memory_gb=peak, tokens=sum(lens))
            st = kernel.state()
            return {"hidden": outs_h, "logits": outs_z, "peak_memory_gb": peak, "forwards_left": left, "rss_gb": st["rss_gb"], "minutes_left": st["minutes_left"], "checks_left": st["checks_left"]}

        def free_memory():
            """Release cached memory, collect garbage; report RSS and the backend's counters before/after (P20; v2: backend-aware)."""
            if kernel.backend == "torch":
                import gc

                import torch

                def snap_t():
                    return {"rss_gb": round(kernel.rss_gb(), 2), "vram_allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 2), "vram_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2)}

                before = snap_t()
                gc.collect()
                torch.cuda.empty_cache()
                gc.collect()
                after = snap_t()
                kernel.log("free_memory", backend="torch", **{"before": before, "after": after})
                return {"backend": "torch", "before": before, "after": after, **kernel.state()}
            before = {"rss_gb": round(kernel.rss_gb(), 2), "mlx_active_gb": round(mx.get_active_memory() / 1e9, 2), "mlx_cache_gb": round(mx.get_cache_memory() / 1e9, 2)}
            mx.clear_cache()
            import gc
            gc.collect()
            mx.clear_cache()
            after = {"rss_gb": round(kernel.rss_gb(), 2), "mlx_active_gb": round(mx.get_active_memory() / 1e9, 2), "mlx_cache_gb": round(mx.get_cache_memory() / 1e9, 2)}
            kernel.log("free_memory", backend="mlx", **{"before": before, "after": after})
            return {"backend": "mlx", "before": before, "after": after, **kernel.state()}

        def seq_positions(new_id=None, limit=2000):
            idx = kernel.ns["seq_positions_index"]
            if new_id is None:
                return {k: v[:limit] for k, v in idx.items()}
            return idx.get(int(new_id), [])[:limit]

        def get_text(kind, doc_index):
            return kernel._select_kinds[kind][doc_index]

        def describe_namespace():
            doc = environment_doc(kernel.model_name, kernel.backend)  # P5' step 0a: the brief describes the session's model/backend
            last = doc["n_layers"] - 1
            return {"model": doc["model"], "backend": doc["backend"], "V": doc["V"], "D": doc["D"], "objects": list(doc["objects"].keys()), "builtins": sorted(guard.ALLOWED_BUILTINS), "examples": {
                "inspect": "print(describe_namespace()); print({i: tok.decode([i]) for i in tok.patch.seq_of}); print(start_rows['init'], start_rows['E_in_new'].shape)",
                "baseline": "import json; print(json.dumps(baseline_probe['overall'], indent=1)); [print(k, v) for k, v in baseline_probe['tokens'].items()]",
                "positions": "P = seq_positions(); e = P[sorted(P)[0]][0]; t = get_text(e[0], e[1]); print(repr(t[max(0, e[2]-80):e[3]+40]))",
                "layers": f"H = hidden_states([get_text('answer', 0)[:1500]], layers=[0, 1, {last}]); print({{k: v[0].shape for k, v in H.items()}})",
                "patched_forward": f"r = fwd_patched('p1', data.select_answer_list[:8], layers=[0, {last}]); print([x.shape for x in r['hidden'][{last}]]); print(r['logits'][0].shape)",
                "patch": "import numpy as np; p = write_patch('p1', E_in_new=start_rows['E_in_new'] + 0.1 * np.sign(start_rows['E_in_new']), disabled=[]); print(p)",
                "gates": "r = check_output_precision('p1'); print(r['overall']); q = check_input_agreement('p1'); print(q['overall'])",
                "body_edit": "bd = [{'tensor': 'layers.0.ffn_norm.weight', 'indices': [0, 1, 2], 'values': [1.0, 1.0, 1.0]}]\np = write_patch('p2', body_deltas=bd)\nr = fwd_patched('p2', [get_text('prompt', 0)[:800]], layers=[0])  # S2 (<= 0.02% of all values)",
            }}

        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            import importlib

            allowed_mods = set(guard.DENYLIST["import_allowlist"]["modules"])
            allowed_from = set(guard.DENYLIST["import_allowlist"]["from_modules"])
            root = name.split(".")[0]
            if name not in allowed_mods and name not in allowed_from and root not in allowed_mods:
                guard.GUARD_TRIGGERS.append({"t": time.time(), "what": f"import {name}"})
                raise guard.GuardViolation(f"import of '{name}' is not allowed")
            return importlib.import_module(name)

        from src.gates.kernel_tools import check_input_agreement as _check_input_agreement, check_output_precision as _check_output_precision

        def check_output_precision(patch):
            """P5' step 2 gate (FIT, stored states, no forward): output-role precision/recall/false-emission rate of the candidate's U rows."""
            return _check_output_precision(kernel, patch)

        def check_input_agreement(patch, max_docs=6, occ_per_doc=200, after=16):
            """P5' step 3 gate (FIT texts, forward budget charged by tokens): input-role agreement/KL of the candidate's E_in rows."""
            return _check_input_agreement(kernel, patch, int(max_docs), int(occ_per_doc), int(after))

        ns = {
            "__name__": "wsp_kernel", "base": BaseView(kernel, base), "tok": tok, "data": data, "acts": acts, "hidden_states": acts, "logits": logits, "write_patch": write_patch,
            "fwd_patched": fwd_patched, "seq_positions": seq_positions, "get_text": get_text, "free_memory": free_memory, "check_output_precision": check_output_precision, "check_input_agreement": check_input_agreement,
            "E": self.E, "V": self.V, "D": self.D, "np": np_, "mx": mx, "nn": self.nn, "rng": self.rng,
            "th": self.th, "drafter": self.drafter,
            "describe_namespace": describe_namespace, "TokenPatch": TokenPatch, "__import__": safe_import,
        }
        return ns

    def _build_seq_index(self) -> dict:
        """{new_id: [[kind, doc_index, char_start, char_end], ...]} for SELECT texts (token level, non-overlapping)."""
        idx: dict[int, list] = {nid: [] for nid in self.patch.seq_of}
        hf = self.base.hf
        offsets = {}
        for kind, texts in self._select_kinds.items():
            for di, t in enumerate(texts):
                if len(t) > 60_000:
                    continue
                e2 = hf.encode(t, add_special_tokens=False)  # tokenizers.Encoding (BaseEngine.hf is a tokenizers.Tokenizer)
                ids, offs = list(e2.ids), e2.offsets
                i, n, L = 0, len(ids), self.patch._maxlen
                while i < n:
                    hit = None
                    for k in range(min(L, n - i), 1, -1):
                        nid = self.patch.id_of.get(tuple(ids[i : i + k]))
                        if nid is not None:
                            hit = (nid, k)
                            break
                    if hit:
                        if offs is not None and i + hit[1] - 1 < len(offs):
                            idx[hit[0]].append([kind, di, offs[i][0], offs[i + hit[1] - 1][1]])
                        else:
                            idx[hit[0]].append([kind, di, None, None])
                        i += hit[1]
                    else:
                        i += 1
        return {k: v for k, v in idx.items()}

    def _hidden_by_layer(self, engine, ids: list[int], layers=None) -> dict:
        if self.backend == "torch":
            return hidden_states_torch(engine, ids, layers)
        from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask

        mx = self.mx
        inner = engine.model.language_model.model
        h = engine._embed(mx.array([ids])) if hasattr(engine, "_embed") else inner.embed_tokens(mx.array([ids]))
        fa = create_attention_mask(h, None)
        ss = create_ssm_mask(h, None)
        per = {"embed": np.array(h.astype(mx.float32))[0]}
        for i, layer in enumerate(inner.pipeline_layers):
            h = layer(h, mask=ss if layer.is_linear else fa, cache=None)
            if layers is None or i in layers:
                per[i] = np.array(h.astype(mx.float32))[0]
        per["final"] = np.array(inner.norm(h).astype(mx.float32))[0]
        return per

    def _load_candidate(self, patch):
        """Point the persistent patched engine at the candidate (rows, bias, disabled, body deltas). Backend-neutral:
        patch files are read as float32 numpy (torch) or mlx arrays (mlx); body edits rebind cloned tensors (torch) or
        copy-on-write tree updates (mlx); the shared base tensors are never modified."""
        from src.model.patched import PatchedEngine

        if self._fpe is None:
            base_dir = self.start_patch if self.start_patch and (self.start_patch / "manifest.json").exists() else None
            if base_dir is None:
                from src.model.build_patch import write_patch as wp
                from src.tok.patch import TokenPatch

                tmp = self.sdir / "start_empty"
                wp(tmp, self.patch, np.zeros((self.patch.m, self.D), dtype=np.float32), None, None, "S0", author="kernel:empty")
                base_dir = tmp
            self._fpe = PatchedEngine(base_dir, share=self.base)  # P17: shares the base tensors, overlays only
            self._fpe.patch_dir = base_dir
        is_torch = self.backend == "torch"
        mx = self.mx

        def to_backend(a, dtype):  # float32 numpy -> backend array/tensor of `dtype` on the engine's device
            if is_torch:
                return self.th.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=np.float32))).to(dtype).to(self.base.device)
            return mx.array(np.asarray(a, dtype=np.float32)).astype(dtype)

        def read_file(path: Path) -> dict:
            if not path.exists():
                return {}
            return load_arrays(path) if is_torch else mx.load(str(path))

        if isinstance(patch, dict):
            cand = patch
            sr = self.start_rows if self.start_rows else {}
            self._fpe.E_in_new = to_backend(patch.get("E_in_new", sr.get("E_in_new", sr.get("E_new")) if self.start_rows else self._fpe.E_in_new), self._fpe.E.dtype).reshape(self.patch.m, self.D)
            self._fpe.U_new = to_backend(patch.get("U_new", sr.get("U_new", sr.get("E_new")) if self.start_rows else self._fpe.E_in_new), self._fpe.E.dtype).reshape(self.patch.m, self.D)
            self._fpe.b_new = to_backend(patch.get("b", sr.get("b", np.zeros(self.patch.m)) if self.start_rows else np.zeros(self.patch.m)), self.np.float32 if not is_torch else self.th.float32).reshape(-1)
            dis = set(int(x) for x in patch.get("disabled", []))
            body = patch.get("body_deltas")
            cand = {"patch_dir": None, "body_values_changed": sum(len(d["indices"]) for d in body) if body else 0}
        else:
            p = (self.sandbox / patch).resolve() if not Path(patch).is_absolute() else Path(patch)
            if not str(p).startswith(str(self.sandbox)) or not (p / "manifest.json").exists():
                raise self.guard.GuardViolation(f"patch not found inside sandbox: {patch}")
            d = read_file(p / "delta.safetensors")
            man = json.loads((p / "manifest.json").read_text())
            if "E_new" in d:
                self._fpe.E_in_new = to_backend(d["E_new"], self._fpe.E.dtype)
                self._fpe.U_new = self._fpe.E_in_new
                self._fpe.b_new = to_backend(np.zeros(self.patch.m), self.np.float32 if not is_torch else self.th.float32)
            else:
                if "E_in_new" in d:
                    self._fpe.E_in_new = to_backend(d["E_in_new"], self._fpe.E.dtype)
                if "U_new" in d:
                    self._fpe.U_new = to_backend(d["U_new"], self._fpe.E.dtype)
                if "b" in d:
                    self._fpe.b_new = to_backend(d["b"], self.np.float32 if not is_torch else self.th.float32)
            dis = set(int(x) for x in man.get("disabled_ids", []))
            from src.tok.patch import TokenPatch

            pt = TokenPatch.load(p / "tokens.json")
            dis |= set(pt.disabled)
            body = None
            if (p / "body_deltas.safetensors").exists():
                body = {"arrays_path": p / "body_deltas.safetensors", "metas": man.get("body_deltas", [])}
            cand = {"patch_dir": str(p), "body_values_changed": int(man.get("n_changed", 0)) - (self.patch.m * self.D * (2 if man.get("scope") == "S1" else 1) + (self.patch.m if man.get("scope") == "S1" else 0)), "disabled_ids": sorted(dis)}
        # tokenizer / output disabling
        self._fpe.patch.disabled = set(dis)
        self._fpe.patch._build()
        self._fpe.disabled = set(dis)
        # body deltas: restore previously modified tensors, then apply
        if self._body_originals:
            if is_torch:
                from src.backend.torch_engine import resolve_torch_param

                for name, (module, attr, orig) in self._body_originals.items():
                    module._parameters[attr] = orig
            else:
                tree = self._fpe.model.parameters()
                for name, orig in self._body_originals.items():
                    tree = tree_set(tree, name.split("."), orig)
                self._fpe.model.update(tree)
            self._body_originals = {}
        if body:
            if isinstance(body, dict) and "arrays_path" in body:
                arrays, metas = read_file(body["arrays_path"]), body["metas"]
            else:
                arrays = {}
                for i, d in enumerate(body):
                    arrays[f"indices_{i}"] = np.asarray(d["indices"], dtype=np.int32)
                    arrays[f"values_{i}"] = np.asarray(d["values"], dtype=np.float32)
                metas = [{"tensor": d["tensor"], "n": int(len(d["indices"]))} for d in body]
            total = sum(mm["n"] for mm in metas)
            n_params_model = int(sum(pp.numel() for pp in self.base.model.parameters())) if is_torch else 4_205_751_296
            if total > int(0.0002 * n_params_model):
                raise self.guard.GuardViolation(f"S2 body edits change {total} values > 0.02% limit")
            for i, meta in enumerate(metas):
                idx = np.array(arrays[f"indices_{i}"]).astype(np.int64).reshape(-1)
                vals = np.array(arrays[f"values_{i}"], dtype=np.float32).reshape(-1)
                if is_torch:
                    from src.backend.torch_engine import resolve_torch_param

                    module, attr, name = resolve_torch_param(self._fpe.model, meta["tensor"])  # P24: defensive (older patches may store short paths)
                    w = getattr(module, attr)
                    if name not in self._body_originals:
                        self._body_originals[name] = (module, attr, w)
                    wn = w.detach().float().cpu().numpy().reshape(-1)
                else:
                    from src.model.tree_utils import resolve_tensor_path

                    tree = self._fpe.model.parameters()
                    name = resolve_tensor_path(tree, meta["tensor"])  # P24: defensive (older patches may store short paths)
                    w = tree_get(tree, name.split("."))
                    if name not in self._body_originals:
                        self._body_originals[name] = w
                    wn = np.array(w.astype(mx.float32)).reshape(-1)
                if idx.size and idx.max() >= wn.size:
                    raise ValueError(f"index {idx.max()} out of range for {name} (size {wn.size})")
                wn[idx] = vals
                if is_torch:
                    module._parameters[attr] = self.th.nn.Parameter(self.th.from_numpy(wn.reshape(tuple(w.shape))).to(self.base.device, w.dtype), requires_grad=False)  # rebind: the shared original stays untouched
                else:
                    tree = tree_set(tree, name.split("."), mx.array(wn.reshape(tuple(w.shape))).astype(w.dtype))
            if not is_torch:
                self._fpe.model.update(tree)
        return cand

    # ------------------------------------------------------------------ forward accounting (P18/P19)
    def _proxy(self, real):
        return ModuleProxy(self, real)

    def _wrap_exposed(self, v):
        if self.backend == "torch":
            import torch

            if isinstance(v, torch.nn.Module):
                return self._proxy(v)
        else:
            import mlx.nn as nn

            if isinstance(v, nn.Module):
                return self._proxy(v)
        if isinstance(v, (list, tuple)):
            return type(v)(self._wrap_exposed(x) for x in v)
        if isinstance(v, dict):
            return {k_: self._wrap_exposed(x) for k_, x in v.items()}
        if callable(v) and not isinstance(v, type):
            def _bound(*a, **kw):
                return self._wrap_exposed(v(*a, **kw))
            _bound.__name__ = getattr(v, "__name__", "bound")
            return _bound
        return v

    def _charge_tokens(self, tokens: int) -> int:
        units = max(tokens, 1) / FWD_MAX_TOKENS
        whole = self.fwd.charge(units)
        self._fwd_in_exec += whole
        self._manual_tokens = getattr(self, "_manual_tokens", 0) + tokens
        self._manual_tokens_this_call = getattr(self, "_manual_tokens_this_call", 0) + tokens
        return whole

    def _accounted_call(self, real, args, kw):
        """Official forward -> free; injected embeddings or a layer outside an official forward -> charged."""
        import mlx.nn as nn
        h = args[0] if args else kw.get("input_ids", kw.get("inputs", kw.get("hidden_states")))
        ids3 = self._official_ids
        has_emb = ("input_embeddings" in kw) or ("inputs_embeds" in kw) or (len(args) >= 3 and id(real) in ids3)
        try:
            tok = int(h.shape[0] * h.shape[1]) if hasattr(h, "shape") and getattr(h, "ndim", 0) >= 2 else 0
        except Exception:
            tok = 0
        if has_emb:
            emb = kw.get("input_embeddings", args[2] if len(args) >= 3 else None)
            try:
                tok = int(emb.shape[0] * emb.shape[1])
            except Exception:
                tok = 0
            if tok > 0:
                self._charge_tokens(tok)
            return real(*args, **kw)
        if id(real) in self._layer_ids:
            if self._official_depth == 0 and tok > 0:
                self._charge_tokens(tok)  # manual layer pass outside the model's own forward
            return real(*args, **kw)
        # the model's own forward paths (Model, TextModel, inner TextModel): free, and mark the official depth
        if id(real) in ids3:
            self._official_depth += 1
            try:
                return real(*args, **kw)
            finally:
                self._official_depth -= 1
        return real(*args, **kw)

    # ------------------------------------------------------------------ exec
    def do_exec(self, code: str) -> dict:
        st = self.state()
        if self._deadline_passed():
            return {"ok": False, "error": "session time limit reached", **st}
        cleanup_only = code.strip().startswith(("del ", "free_memory()", "import gc", "gc.collect()")) and len(code) < 300
        if st["rss_gb"] > MEM_REFUSE_GB and not cleanup_only:
            return {"ok": False, "error": f"wsp_python refused: process memory {st['rss_gb']:.1f} GB is above {MEM_REFUSE_GB:g} GB (the session is aborted by the watchdog at {WATCHDOG_ABORT_GB} GB). This call did not run. Free memory first with a cleanup-only call (del x; free_memory()), then retry with smaller batches.", **st}
        self.guard.GUARD_TRIGGERS.clear()
        self._fwd_in_exec = 0
        violations = self.guard.static_check(code)
        if violations:
            self.log("exec_rejected", violations=violations, code=code)
            return {"ok": False, "error": "no-train guard (static): " + "; ".join(violations[:8]), "violations": violations, "elapsed_s": 0.0, **st}
        import contextlib
        import io

        buf = io.StringIO()
        t0 = time.time()
        self.exec_count += 1
        self._peak_reset()
        self._manual_tokens_this_call = 0

        def run():
            builtins_ = self.guard.make_builtins(print_fn=buf.write)
            builtins_["__import__"] = self.ns["__import__"]
            compiled = compile(code, "<wsp_python>", "exec")
            exec(compiled, {"__builtins__": builtins_, **self.ns}, self.ns)

        with contextlib.redirect_stdout(buf):
            _, err, timed_out = run_with_timeout(run, EXEC_WALL_LIMIT)
        trig = list(self.guard.GUARD_TRIGGERS)
        elapsed = round(time.time() - t0, 2)
        peak = round(self._peak_gb(), 2)
        self._clear_cache()  # P17: cache cleared after every editor call
        rss_gb = self.rss_gb()
        rec = {"ok": err is None, "stdout": buf.getvalue()[-8000:], "elapsed_s": elapsed, "timed_out": timed_out, "guard_triggers": trig, "n_exec": self.exec_count,
               "forwards_in_call": self._fwd_in_exec, "automated_sweep": self._fwd_in_exec > SWEEP_FLAG, "peak_memory_gb": peak, "rss_gb": round(rss_gb, 1), **self.state()}
        if rss_gb > MEM_WARN_GB:
            rec["memory_warning"] = (f"process memory {rss_gb:.1f} GB > {MEM_WARN_GB:g} GB. The watchdog aborts the whole session at {WATCHDOG_ABORT_GB} GB and wsp_python "
                                     "refuses calls above %.0f GB. Delete large arrays you no longer need (del x; e.g. float32 copies of E, cached hidden states), call free_memory(), "
                                     "and request only the layers/positions you need." % MEM_REFUSE_GB)
        if err is not None and not timed_out:
            rec["error"] = f"no-train guard (dynamic): {err}" if isinstance(err, self.guard.GuardViolation) else f"{type(err).__name__}: {err}"
        if timed_out:
            rec["notice"] = f"wall limit {EXEC_WALL_LIMIT} s reached; execution was interrupted, kernel state kept, stdout so far returned"
        self.log("exec", code=code, ok=rec["ok"], error=rec.get("error"), guard_triggers=trig, elapsed_s=elapsed, timed_out=timed_out, forwards_in_call=self._fwd_in_exec, automated_sweep=rec["automated_sweep"], manual_layer_tokens=self._manual_tokens_this_call, peak_memory_gb=peak)
        return rec

    # ------------------------------------------------------------------ checks
    def _control_nll(self, engine) -> float:
        """Mean per-token NLL of 200 CONTROL texts (no new tokens in them) under `engine` (full logits, so that the
        probability mass taken by new tokens is counted — A21 side-effect measure). Backend-neutral: the engine's own
        logits (bf16), fp32 logsumexp in 64-row chunks evaluated and dropped (P17)."""
        texts = [json.loads(l)["text"] for l in (ROOT / "data" / "control.jsonl").read_text().splitlines() if l.strip()]
        tot, n = 0.0, 0
        if self.backend == "torch":
            th = self.th
            for i, t in enumerate(texts):
                ids = engine.old_encode(t)
                if len(ids) < 2:
                    continue
                z = engine.logits(ids)[0]  # (T, V+m) bf16 through the engine's own output path
                tgt = th.tensor(ids[1:], device=z.device)
                for a in range(0, len(ids) - 1, 64):
                    zc = z[a : min(a + 64, len(ids) - 1)].float()
                    lp = zc - th.logsumexp(zc, dim=-1, keepdim=True)
                    tot += float(-lp[th.arange(lp.shape[0], device=z.device), tgt[a : a + lp.shape[0]]].sum().item())
                    n += lp.shape[0]
                del z
                if i % 20 == 0:
                    th.cuda.empty_cache()
            return tot / max(n, 1)
        mx = self.mx
        for i, t in enumerate(texts):
            ids = engine.old_encode(t)
            if len(ids) < 2:
                continue
            z = engine.logits(mx.array([ids]))[0]  # (T, V+m) bf16 through the engine's own output path
            mx.eval(z)
            tgt = np.array(ids[1:])
            # rows 0..T-2 in fp32 chunks (row i predicts token i+1), evaluated and dropped (P17)
            for a in range(0, len(ids) - 1, 64):
                zc = z[a : min(a + 64, len(ids) - 1)].astype(mx.float32)
                lp = zc - mx.logsumexp(zc, axis=-1, keepdims=True)
                mx.eval(lp)
                tot += float(-np.sum(np.array(lp)[np.arange(lp.shape[0]), tgt[a : a + 64]]))
                n += lp.shape[0]
            del z
            if i % 20 == 0:
                mx.clear_cache()
        return tot / max(n, 1)

    def do_check(self, patch_path: str, kind: str) -> dict:
        st = self.state()
        if self._deadline_passed():
            return {"ok": False, "error": "session time limit reached", **st}
        if kind not in ("probe", "mini"):
            return {"ok": False, "error": "kind must be 'probe' or 'mini'", **st}
        if kind == "mini":
            self.pending_mini_run = None
        if self.checks_left <= 0:
            self.log("check_refused", reason="budget exhausted", patch=patch_path, kind=kind)
            return {"ok": False, "error": f"check budget exhausted (0 of {self.check_budget} left)", **st}
        p = (self.sandbox / patch_path).resolve()
        if p == self.sandbox or not p.is_relative_to(self.sandbox) or not (p / "manifest.json").is_file():
            return {"ok": False, "error": f"patch not found inside sandbox: {patch_path}", **st}
        if not self._check_E_intact():
            self.log("INTEGRITY_VIOLATION", what="embed_tokens hash changed")
            return {"ok": False, "error": "integrity violation: base weights changed", **st}
        from src.tok.patch import TokenPatch

        pt = TokenPatch.load(p / "tokens.json")
        if {k: list(v) for k, v in pt.as_dict().items()} != {k: list(v) for k, v in self.patch.as_dict().items()}:
            return {"ok": False, "error": "tokens.json differs from the session's token set (the token set is fixed; use disabled=[...])", **st}
        from src.model.patched import PatchedEngine

        t0 = time.time()
        cdir = self._new_check_dir(kind)
        self._peak_reset()
        fingerprint = patch_fingerprint(p) if kind == "probe" else None
        eng = PatchedEngine(p, share=self.base)  # P17: one copy of the weights
        man = eng.manifest
        res: dict = {"kind": kind, "patch_dir": str(p), "scope": eng.scope, "n_changed": man.get("n_changed"), "delta_sha256": man.get("delta_sha256"),
                     "disabled_ids": sorted(eng.disabled), "body_values_changed": sum(mm.get("n", 0) for mm in man.get("body_deltas", [])), "tokens_disabled": len(eng.disabled)}
        try:
            if kind == "probe":
                from src.probes.probes import run_probes

                r = run_probes(eng, self.base, "dev_edit", cdir, 0, 2000, 60, engine_name=f"check:{p.name}")
                if r.get("n_probes", 0) == 0:
                    res.update({"ok": False, "error": "probe set is empty: no occurrences of the new tokens in DEV-EDIT texts; the check was NOT charged", "metrics": {"n_probes": 0}})
                    self.log("check_not_charged", reason="empty probe set", **res)
                    return {**res, **st}
                keys = ["n_probes", "n_probes_greedy0", "calib_out_mean", "calib_out_mean_greedy0", "emit_recall", "KL_in_first_mean", "KL_in_next8_mean", "top1_in_first", "top1_in_next8", "emit_fp", "n_code_positions", "drift_old_KL_mean"]
                res["metrics"] = {k: r.get(k) for k in keys}
                res["per_token"] = {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in r["per_token"].items()}
                # A21: CONTROL NLL change (patched vs base), side-effect flag
                if self.control_nll_base is None:
                    self.control_nll_base = self._control_nll(self.base)
                nll_p = self._control_nll(eng)
                res["metrics"]["control_nll_base"] = self.control_nll_base
                res["metrics"]["control_nll_patched"] = nll_p
                res["metrics"]["control_nll_delta"] = nll_p - self.control_nll_base
                delta = nll_p - self.control_nll_base
                res["metrics"]["side_effects"] = not math.isfinite(delta) or delta > CONTROL_NLL_FLAG
                # v2 (open issue of v1: ed-fable-2 auto-submitted a destructive S2 patch): only a probe-checked patch
                # WITHOUT the side-effect flag is an auto-submit candidate; flagged ones are remembered for the report.
                if res["metrics"]["side_effects"]:
                    self.last_probe_flagged_patch = str(p)
                    if self.last_probe_ok_patch and self.last_probe_ok_patch[0] == p:
                        self.last_probe_ok_patch = None
                else:
                    self.last_probe_ok_patch = (p, fingerprint)
            else:
                res.update(self._mini(eng, cdir))
                if res.get("pending_eval"):
                    self.pending_mini_run = Path(res["pending_eval"])
                    return {**res, **st}  # not charged yet: the evaluator runs outside, then eval_mini charges
        except Exception as e:
            res["ok"] = False
            res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
            self.log("check_failed", **res)
            return {**res, **st}
        self.checks_left -= 1
        res["peak_memory_gb"] = round(self._peak_gb(), 2)
        self._clear_cache()
        res.update({"ok": True, **self.state(), "elapsed_s": round(time.time() - t0, 1), "check_dir": str(cdir)})
        self.log("check", **res)
        return res

    def _new_check_dir(self, kind: str) -> Path:
        checks = self.sdir / "checks"
        checks.mkdir(exist_ok=True)
        # Failed checks don't consume budget. Use a fresh directory even when the budget slot repeats.
        return Path(tempfile.mkdtemp(prefix=f"{kind}_{self.check_budget - self.checks_left + 1:02d}_", dir=checks))

    def _mini(self, eng, cdir: Path) -> dict:
        import ast

        from src.eval.prompts import extract_code_openai_chat, lcb_messages
        from src.eval.runner import load_problems

        ml = json.loads((ROOT / "runs" / "mini_list.json").read_text())
        qids = ml["question_ids"][: int(os.environ.get("WSP_MINI_LIMIT", "0")) or None]
        probs = [q for q in load_problems("dev_edit") if q["question_id"] in set(qids)]
        if len(probs) != len(qids) or not probs:
            raise ValueError("mini problem list does not match the materialized DEV-EDIT split")
        out_path = cdir / "outputs.jsonl"
        done = {}
        with out_path.open("x") as fout:
            for q in probs:
                g = eng.generate(eng.prompt_ids(lcb_messages(q)), MINI_MAX_OLD_TOKENS)
                code = extract_code_openai_chat(g["text"])
                try:
                    ast.parse(code)
                    syn = True
                except SyntaxError:
                    syn = False
                rec = {"question_id": q["question_id"], "out_tokens": g["steps"], "out_tokens_T0": g["n_old_reenc"], "finish": g["finish"], "syntax_ok": syn, "text": g["text"], "code": code,
                       "n_new_ids_emitted": sum(1 for t in g["gen_ids"] if t in eng.new_ids), "gen_ids": g["gen_ids"]}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done[q["question_id"]] = rec
        recs = [done[q["question_id"]] for q in probs]
        occ = emitted = 0
        for r in recs:
            occ += find_occurrences(self.base.old_encode(r["text"]), self.patch)
            emitted += r["n_new_ids_emitted"]
        # free-running false-emission metric from gen_ids against M0's answers on the same problems (cheap)
        false_em = None
        try:
            from src.eval.emissions import spans_from_gen_ids, first_divergence, classify, summarize
            m0_texts = {}
            for l in (ROOT / "runs" / "m0_dev_edit" / "outputs.jsonl").read_text().splitlines():
                if l.strip():
                    rr = json.loads(l); m0_texts[rr["question_id"]] = rr["text"]
            per_answer = []
            for r in recs:
                if r["question_id"] in m0_texts and isinstance(r.get("gen_ids"), list):
                    spans, em = spans_from_gen_ids(r["gen_ids"], self.patch, self.base.hf)
                    em = classify(em, m0_texts[r["question_id"]], first_divergence(r["text"], m0_texts[r["question_id"]]))
                    per_answer.append({"broken": False, "passes": False, "emissions": em})
            toktext = {nid: self.base.hf.decode(self.patch.expand([nid]), skip_special_tokens=False) for nid in self.patch.seq_of}
            per, tot = summarize(per_answer, self.patch, toktext)
            tot["answers_with_spurious"] = sum(1 for pa in per_answer if any(e["cls"] == "spurious" for e in pa["emissions"]))
            false_em = {"overall": tot, "per_token": {str(k): v for k, v in per.items()}}
        except Exception as e:
            false_em = {"error": f"{type(e).__name__}: {e}"}
        (cdir / "false_em.json").write_text(json.dumps(false_em, default=str))  # read back by do_eval_mini
        run_dir = cdir / "run"
        run_dir.mkdir(exist_ok=True)
        all_ids = [q["question_id"] for q in load_problems("dev_edit")]
        by_id = {r["question_id"]: r for r in recs}
        (run_dir / "custom_outputs.json").write_text(json.dumps([{"question_id": qid, "code_list": [by_id[qid]["code"] if qid in by_id else ""]} for qid in all_ids]))
        (run_dir / "config.json").write_text(json.dumps({"part": "dev_edit", "engine": f"check:{Path(eng.patch_dir).name}", "max_old_tokens": MINI_MAX_OLD_TOKENS, "note": "mini check: 15 fixed DEV-EDIT problems (A24)"}))
        # P19: the stock evaluator runs OUTSIDE the kernel's sandbox (orchestrator side) and calls back with eval_mini
        return {"pending_eval": str(run_dir.resolve()), "check_dir": str(cdir), "n_generated": len(recs)}

    def do_eval_mini(self, run_dir: str) -> dict:
        st = self.state()
        rd = (self.sdir / run_dir).resolve()
        if rd != self.pending_mini_run or not rd.is_relative_to(self.sdir / "checks") or not (rd / "custom_outputs.json").is_file():
            return {"ok": False, "error": f"not the pending mini run: {run_dir}", **st}
        self.pending_mini_run = None
        if self.checks_left <= 0:
            return {"ok": False, "error": "check budget exhausted", **st}
        eval_all = rd / "custom_outputs_codegeneration_output_eval_all.json"
        if not eval_all.exists():
            return {"ok": False, "error": "stock evaluator produced no output (infrastructure); the check was NOT charged", **st}
        recs = [json.loads(l) for l in (rd.parent / "outputs.jsonl").read_text().splitlines() if l.strip()]
        cdir = rd.parent
        occ = emitted = 0
        for r in recs:
            occ += find_occurrences(self.base.old_encode(r["text"]), self.patch)
            emitted += r.get("n_new_ids_emitted", 0)
        graded = {x["question_id"]: bool(x["graded_list"][0]) for x in json.loads(eval_all.read_text())}
        ref = json.loads((ROOT / "runs" / "mini_ref_m0" / "metrics.json").read_text())
        if not recs or any(x["question_id"] not in graded for x in recs):
            return {"ok": False, "error": "missing mini evaluation results; the check was NOT charged", **st}
        passed = sum(graded[x["question_id"]] for x in recs)
        self.checks_left -= 1
        self.log("check", kind="mini", ok=True, run_dir=str(rd), metrics={"pass@1": passed / len(recs)})
        return {
            "ok": True, "kind": "mini", **self.state(), "check_dir": str(cdir),
            "metrics": {
                "n": len(recs), "pass@1": passed / len(recs), "n_pass": passed, "m0_pass@1_mini": ref["pass@1"],
                "out_tokens_total": sum(x["out_tokens"] for x in recs), "m0_out_tokens_total_mini": ref["out_tokens_total"],
                "saving_vs_M0": 1 - sum(x["out_tokens"] for x in recs) / max(ref["out_tokens_total"], 1),
                "out_tokens_T0_total": sum(x["out_tokens_T0"] for x in recs), "saving_out_realised": 1 - sum(x["out_tokens"] for x in recs) / max(sum(x["out_tokens_T0"] for x in recs), 1),
                "truncated_share": sum(x["finish"] == "length" for x in recs) / len(recs), "syntax_ok_share": sum(x["syntax_ok"] for x in recs) / len(recs),
                "n_new_ids_emitted": emitted, "sequence_occurrences": occ, "use_rate": (emitted / occ) if occ else None, "max_old_tokens": MINI_MAX_OLD_TOKENS,
                "free_running_false_emission": (json.loads((cdir / "false_em.json").read_text()) if (cdir / "false_em.json").exists() else None),
            },
            "per_problem": [{k: v for k, v in x.items() if k not in ("text", "code")} | {"pass": graded.get(x["question_id"], False)} for x in recs],
        }

    # ------------------------------------------------------------------ submit
    def do_submit(self, patch_path: str, notes_path: str | None = None, *, expected_fingerprint=None) -> dict:
        st = self.state()
        p = (self.sandbox / patch_path).resolve()
        if p == self.sandbox or not p.is_relative_to(self.sandbox) or not (p / "manifest.json").is_file():
            return {"ok": False, "error": f"patch not found inside sandbox: {patch_path}", **st}
        if not self._check_E_intact():
            self.log("INTEGRITY_VIOLATION", what="embed_tokens hash changed at submit")
            return {"ok": False, "error": "integrity violation: base weights changed", **st}
        from src.tok.patch import TokenPatch

        pt = TokenPatch.load(p / "tokens.json")
        if {k: list(v) for k, v in pt.as_dict().items()} != {k: list(v) for k, v in self.patch.as_dict().items()}:
            return {"ok": False, "error": "tokens.json differs from the session's token set", **st}
        dst = self.sdir / "patch"
        with tempfile.TemporaryDirectory(prefix="submit-", dir=self.sdir) as staging:
            staged = Path(staging) / "patch"
            shutil.copytree(p, staged)
            if expected_fingerprint is not None and patch_fingerprint(staged) != expected_fingerprint:
                return {"ok": False, "error": "patch files changed since the successful probe", **st}
            if dst.exists():
                shutil.rmtree(dst)
            staged.replace(dst)
        notes = None
        if notes_path:
            n = (self.sandbox / notes_path).resolve()
            if n.is_file() and n.is_relative_to(self.sandbox):
                shutil.copy(n, self.sdir / "NOTES.md")
                notes = str(self.sdir / "NOTES.md")
        self.submitted = str(dst)
        man = json.loads((dst / "manifest.json").read_text())
        self.log("submit", patch=str(dst), notes=notes, n_changed=man.get("n_changed"), disabled_ids=man.get("disabled_ids", []), body_deltas=man.get("body_deltas", []))
        return {"ok": True, "patch_dir": str(dst), "notes": notes, "checks_used": self.check_budget - self.checks_left, "disabled_ids": man.get("disabled_ids", []), "body_values_changed": sum(mm.get("n", 0) for mm in man.get("body_deltas", [])), **st}

    def _auto_submit_watch(self):
        """A18d: on time-out or ABORT (money) submit the last patch that passed a probe check; last message -> NOTES."""
        while True:
            time.sleep(5)
            reason = None
            if (self.sdir / "ABORT").exists():
                reason = "budget_abort"
            elif self._deadline_passed():
                reason = "time_limit"
            if reason is None:
                continue
            candidate = self.last_probe_ok_patch
            info = {"auto_submitted": False, "reason": reason, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "candidate": str(candidate[0]) if candidate else None, "skipped_side_effect_candidate": self.last_probe_flagged_patch}
            try:
                if candidate and not self.submitted:
                    path, fingerprint = candidate
                    r = self.do_submit(str(path), expected_fingerprint=fingerprint)
                    info["auto_submitted"] = bool(r.get("ok"))
                    info["submit_result"] = r
                lm = self.sdir / "last_message.md"
                if lm.exists() and not (self.sdir / "NOTES.md").exists():
                    shutil.copy(lm, self.sdir / "NOTES.md")
                    info["notes_from"] = "last_message.md"
            except Exception as e:
                info["error"] = f"{type(e).__name__}: {e}"
            (self.sdir / "AUTO_SUBMIT.json").write_text(json.dumps(info, indent=1, default=str))
            self.log("auto_submit", **info)
            return


class ModuleProxy:
    """P18/P19 forward accounting: every module of the ORIGINAL model exposed to the editor is a proxy. Calls are
    routed through Kernel._accounted_call: official forwards (the model's own __call__ without injected embeddings) are
    free; a layer called outside an official forward, or any forward given input_embeddings, is a candidate-row pass and
    is charged (tokens / FWD_MAX_TOKENS units of F). The real object lives in a kernel-side registry, not on the proxy."""
    __slots__ = ("_k", "_id")

    def __init__(self, kernel, real):
        object.__setattr__(self, "_k", kernel)
        kernel._proxy_reg[id(self)] = real
        object.__setattr__(self, "_id", id(self))

    def __getattr__(self, name):
        k = object.__getattribute__(self, "_k")
        real = k._proxy_reg[object.__getattribute__(self, "_id")]
        return k._wrap_exposed(getattr(real, name))

    def __call__(self, *a, **kw):
        k = object.__getattribute__(self, "_k")
        real = k._proxy_reg[object.__getattribute__(self, "_id")]
        return k._accounted_call(real, a, kw)


class BaseView:
    """What the editor sees as `base`: the original engine's helpers plus `model` as a tree of ModuleProxies."""
    def __init__(self, kernel, engine):
        object.__setattr__(self, "_k", kernel)
        object.__setattr__(self, "_e", engine)

    def __getattr__(self, name):
        k = object.__getattribute__(self, "_k")
        e = object.__getattribute__(self, "_e")
        v = getattr(e, name)
        if name == "model":
            return k._proxy(v)
        if callable(v):
            return v  # bound methods of the engine (old_encode, prompt_ids, generate, logits, ...) = official forwards
        return k._wrap_exposed(v)


from src.model.tree_utils import tree_get, tree_set, resolve_tensor_path  # noqa: E402


def find_occurrences(old_ids: list[int], patch) -> int:
    i, n, c = 0, len(old_ids), 0
    L = patch._maxlen
    while i < n:
        hit = False
        for k in range(min(L, n - i), 1, -1):
            nid = patch.id_of.get(tuple(old_ids[i : i + k]))
            if nid is not None and nid not in patch.disabled:
                c += 1
                i += k
                hit = True
                break
        if not hit:
            i += 1
    return c


def main() -> None:
    # P17 protocol hygiene: keep the original stdout ONLY for JSON-RPC; every print anywhere (editor code, probes,
    # libraries) goes to stderr after this point
    rpc_out = sys.stdout
    sys.stdout = sys.stderr
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--scope", default="S1", choices=["S0", "S1", "S2"])
    ap.add_argument("--check-budget", type=int, default=10)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--start-patch", default=None)
    ap.add_argument("--time-limit-min", type=float, default=120)
    ap.add_argument("--model", default="qwen35", choices=["qwen35", "lfm2"], help="base model of the session (T3 testbed = lfm2)")
    args = ap.parse_args()
    k = Kernel(args)
    rpc_out.write(json.dumps({"id": 0, "ok": True, "result": {"ready": True, "session": k.session_id, "scope": k.scope, "checks_left": k.checks_left, "forwards_left": k.fwd.left, "minutes_left": k.state()["minutes_left"], "stubbed": len(k.stubbed), "backend": k.backend, "model": k.model_name, "V": k.V, "D": k.D, "n_layers": environment_doc(k.model_name, k.backend)["n_layers"], "head_bias": False, "drafter": (k.drafter.describe() if k.drafter else None), "mlx_cache_limit_gb": MLX_CACHE_GB, "mlx_memory_limit_gb": KERNEL_BUDGET_GB, "backend": k.backend, "memory_thresholds": {"mem_total_gb": round(MEM_TOTAL_GB, 2), "warn_gb": round(MEM_WARN_GB, 2), "refuse_gb": round(MEM_REFUSE_GB, 2), "abort_gb": round(WATCHDOG_ABORT_GB, 2), "free_floor_gb": round(MEM_FREE_FLOOR_GB, 2), "source": _TH["source"]}, "data": k.data.describe(), "durations": k.durations, "namespace": k.ns["describe_namespace"]()}}, default=str) + "\n")
    rpc_out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            rpc_out.write(json.dumps({"id": None, "ok": False, "error": f"bad request: {e}"}) + "\n")
            rpc_out.flush()
            continue
        rid, method, params = req.get("id"), req.get("method"), req.get("params", {})
        try:
            if method == "exec":
                res = k.do_exec(params["code"])
            elif method == "check":
                res = k.do_check(params["patch_path"], params["kind"])
            elif method == "eval_mini":
                res = k.do_eval_mini(params["run_dir"])
            elif method == "submit":
                res = k.do_submit(params["patch_path"], params.get("notes_path"))
            elif method == "state":
                res = {"ok": True, "n_exec": k.exec_count, "submitted": k.submitted, "auto_submitted": k.auto_submitted, **k.state()}
            elif method == "shutdown":
                k.log("shutdown")
                rpc_out.write(json.dumps({"id": rid, "ok": True, "result": {"bye": True, "peak_memory_gb": round(k._peak_gb(), 2)}}) + "\n")
                rpc_out.flush()
                break
            else:
                res = {"ok": False, "error": f"unknown method {method}"}
        except Exception as e:
            res = {"ok": False, "error": f"kernel error: {type(e).__name__}: {e}"}
            k.log("error", method=method, error=res["error"], trace=traceback.format_exc()[-1200:])
        rpc_out.write(json.dumps({"id": rid, **res}, default=str) + "\n")
        rpc_out.flush()


if __name__ == "__main__":
    main()
