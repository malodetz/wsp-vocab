# REPORT v2 — wsp-vocab on WSL2: PyTorch/CUDA port and NFE measurement

Project: vocabulary editing by weight-space programming, measured in target forwards (SPEC v2.0, 2026-11-29).
Executor: pi orchestrator (model `glm-5.4`, provider `zai`). v1 report frozen in `docs/v1/REPORT_v1.md`.
Tags: `[measured]` (a command produced the number; the command is given), `[inference]`, `[hypothesis]`.
Nothing is deleted from this report; corrections are appended.

---

## 1. Status

| | |
|---|---|
| **Current stage** | **P0 in progress, paused by the user after the vertical slice** (2026-11-29 ~21:30 UTC). Gates 0, 1, 2 pass on the torch backend; gate 4 is green except `src/tok/tok_tests.py` (MLX-only loader, not ported yet); gates 3 and 6 (vLLM) are **blocked: the KV cache does not fit** on the 12 GB card next to the 8.56 GiB model and Windows' ~1 GB (P30, §12.5); gate 5 (kernel namespace on torch) not started. |
| **Done** | Host re-check after B1/B2 (§12.1); setup (torch cu128, vLLM 0.34.0 + torch 2.14 cu130, LCB, self-tests); memory guardrails ported to Linux with one source of truth (§12.2, 15 tests); backend layer `src/backend/` with the v1 MLX engines moved verbatim and a PyTorch/CUDA port; vertical slice Qwen3.5-4B @851bf6e bf16 CUDA: token ids, identity (bit-exact, 6,400 positions), CONTROL NLL (§12.3–12.4). |
| **Not done** | Gate 3 (M0 DEV-VAL on vLLM) and the native-MTP NFE_tgt baseline: `src/eval/vllm_run.py` is written and its step recorder is in place, but the engine failed to initialise three times (§12.5) and the fourth attempt (eager, 0.90, 8 seqs) was interrupted by the user before any result — **unmeasured**. Gate 5 kernel port, `tok_tests.py` port, torch denylist extension: not started. |
| **Next** | Decide the vLLM memory configuration (§12.5 options), then run gate 3 + MTP on DEV-VAL through `runs/jobwrap.sh`; then gate 5. |
| **Blockers** | **B3** vLLM KV cache on 12 GB (P30). |
| **USD spent** | 0 (no editor sessions; `LEDGER.csv` unchanged). |
| **GPU jobs** | none running; lock released. |
| **Last update** | 2026-11-29 21:35 UTC |

_(Superseded status of 2026-11-29 17:15 UTC: stopped at the host check, B1 bubblewrap missing, B2 15.5 GiB RAM — both resolved by the user, see §12.1.)_

---

## 2. Main decision table

No v2 arm has been measured. Columns per SPEC §11; rows are appended as arms are frozen and measured.

| arm | vocab mode (add/replace) | scope | fitting | drafter | pass@1 [split, CI] | L_tok | τ | NFE_tgt | bytes/fwd | use_rate | spurious rate | CONTROL ΔNLL | run path |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 3. P0 host check (2026-11-29) `[measured]`

Checkout: `/home/grey/wsp-vocab` on ext4 (the WSL Linux filesystem, **not** `/mnt/c`) — no move needed. Git HEAD `419ef57`, clean tree before this run.

| Item | Value | Command |
|---|---|---|
| OS / kernel | Ubuntu 22.04.2 LTS, WSL2 kernel 5.15.167.4-microsoft-standard-WSL2, WSL 2.4.12.0 | `uname -a`, `/etc/os-release`, `wsl.exe --version` |
| GPU visible | NVIDIA GeForce RTX 4070 Ti, 12,282 MiB total, ~950 MiB used by the Windows side, ~11.0 GiB free, Windows driver 621.24 (nvidia-smi 620.73.02), CUDA UMD 13.5 | `nvidia-smi` |
| `/dev/dxg` | present (WSL GPU paravirtualisation); no `/dev/nvidia*`, which is normal under WSL2 | `ls -la /dev/dxg` |
| **torch CUDA** | **unmeasured** — no torch in any venv yet; `nvidia-smi` + `/dev/dxg` are the usual indicators but `torch.cuda.is_available()` is the gate (setup step 4 asserts it) | — |
| RAM | **MemTotal 16,267,628 kB = 15.5 GiB**, MemAvailable 14.8 GiB, swap 4 GiB | `/proc/meminfo` |
| Disk, repo FS | ext4 251 G, 192 G free *inside the VHDX* | `df -h .` |
| Disk, backing store | `C:` 488 G, **63 G free (88 % full)** — the VHDX grows into this, so 63 G is the real download budget | `df -h /mnt/c` |
| CPU | 20 logical CPUs | `nproc` |
| bubblewrap | **not installed**; apt candidate `0.6.1-1ubuntu0.1` is available from the configured repos | `apt-cache policy bubblewrap` |
| user namespaces | unprivileged user namespaces work: `unshare --user --map-root-user --net --pid --fork --mount-proc true` → OK; `user.max_user_namespaces = 63518`; no AppArmor userns restriction on 22.04 (`kernel.apparmor_restrict_unprivileged_userns` does not exist) | `unshare …`, `sysctl` |
| sudo | **not passwordless** (`sudo -n true`: "a password is required") | `sudo -n true` |
| Node / pi / uv | node v22.23.3, pi 1.7.0, uv 0.8.22, system python3 3.10.6 (venvs will use uv's 3.12) | `node --version`, `pi --version`, `uv --version` |
| venvs / models | none of `.venv`, `.venv_vllm`, `.venv_lcb`, `models/` exist (fresh clone) | `ls` |
| HF cache | 4.3 G: Qwen2.5-0.5B, open-dcoder-0.5B, LCB + SWE-bench datasets; **`Qwen/Qwen3.5-4B` not cached** | `ls ~/.cache/huggingface/hub` |
| v1 references for P0 gates | present and git-tracked: `runs/control_nll_base.json` (2.18676), `runs/e2_identity/metrics.json` (passed, max Δ 0.0, 50/50 texts, 6,325 tokens), `runs/e0_convert/base_sha256.txt` (`61d953cd…`, HF revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), `runs/m0_dev_val/{outputs.jsonl,…_eval_all.json,metrics_eval.json}` (pass@1 0.4636, n = 151), `runs/check_durations.json` | `ls`, `git ls-files runs/m0_dev_val` |

`runs/m0_test/` is git-tracked too (v1's stopped M0 TEST, 10/402); its file names were listed, **nothing in it was opened or scored**.

Result of `bash tools/wsl_setup.sh --check`: exit 1 with two FAIL lines (B1 bwrap, B2 RAM); GPU and Node checks pass. Full transcript:

```
== 0. System packages (bubblewrap = sandbox, git, build tools)
FAIL: missing: bwrap -> run: sudo apt-get update && sudo apt-get install -y bubblewrap git curl build-essential
== 1. GPU visible from WSL
NVIDIA GeForce RTX 4070 Ti, 12282 MiB, 936 MiB, 11059 MiB, 621.24
/dev/dxg present (WSL GPU paravirtualisation)
== 1b. RAM and disk
RAM visible to WSL: MemTotal 15 GiB, MemAvailable 14 GiB
FAIL: only 15 GiB RAM visible to WSL (expected >= 32). …
repo filesystem: ext4 251G 192G
backing store /mnt/c: 488G 63G free
== 2. Node and pi prerequisites
v22.23.3
Host checks FAILED: see the FAIL lines above. No packages or models installed.
```

---

## 4. Blockers and remedies

### B1 — bubblewrap missing (sandboxing; stops the setup) `[measured]`

- Failing command: `bash tools/wsl_setup.sh --check` → step 0: `missing: bwrap`.
- Why it matters: on Linux every sandboxed component runs under bwrap — the evaluator (`src/eval/evaluate.sh`), the editor kernel (`ext/wsp-editor/sandbox.mjs`), `tests/test_sandbox.sh`. P0 gates 3 (pass@1 needs the evaluator) and 4 (`tests/test_sandbox.sh`) cannot pass without it.
- Remedy (needs the user; one command): `sudo apt-get update && sudo apt-get install -y bubblewrap` (the candidate 0.6.1-1ubuntu0.1 is already in the configured repos, so `apt-get update` is optional). Then `bash tools/wsl_setup.sh --check` must print `bwrap ok (bubblewrap 0.6.1)`. `[inference]` The namespace check will pass on this host: unprivileged user namespaces already work (`unshare --user …` OK, §3) and 22.04 has no AppArmor restriction on them; only the binary is missing.
- Not done, by rule: no `WSP_ALLOW_UNSANDBOXED=1`, no `WSP_EVAL_UNSANDBOXED=1`, no alternative sandbox, no policy change.

### B2 — the WSL VM has 15.5 GiB RAM, the spec assumes 32 GB `[measured]`

- `MemTotal 16,267,628 kB`. `[inference]` Cause: WSL2 gives the VM 50 % of the host RAM by default (32 GB host → ~16 GB VM) and there is no `.wslconfig` in `/mnt/c/Users/grey/`.
- Why it matters: (a) `src/guard/kernel.py` memory guardrails `MEM_WARN_GB = 28`, `MEM_REFUSE_GB = 34`, `WATCHDOG_ABORT_GB = 38`, `KERNEL_BUDGET_GB = 20` and the v1 watchdog floor "6 GB free" can never fire before the OOM killer on this VM — they must be recalibrated on the torch backend before gate 5 (kernel smoke); (b) the HF/torch path loads the 8.4 GB bf16 weights through CPU RAM before moving them to the GPU — fits once, with no headroom for a second copy; (c) vLLM's CPU-side overhead on top of that is tight but expected to fit `[inference]`.
- Remedy (user, Windows side, optional but recommended before gate 5/6): create `%UserProfile%\.wslconfig` with
  ```
  [wsl2]
  memory=32GB
  ```
  (or e.g. `memory=26GB` to leave Windows a margin) and run `wsl --shutdown`, which also ends this session — do it together with B1, before any download starts. If the RAM stays at 15.5 GiB the port proceeds; the thresholds are then set to roughly warn 10 / refuse 12 / abort 13 GiB `[inference]`, recorded as a deviation.

### Disk note (no blocker) `[measured]`/`[inference]`

63 G free on `C:`. Planned downloads: torch cu128 + its CUDA wheels ≈ 5–6 G, `Qwen/Qwen3.5-4B` ≈ 10 G (the converted text backbone alone was 8.41 G in v1), vLLM venv ≈ 6 G (it pins its own torch), LCB venv ≈ 1 G → ≈ 22–23 G `[inference]`. Fits; recorded because `C:` is 88 % full and the ext4 "192 G free" is not the real limit.

---

## 5. P0 acceptance gates — state at this stop

| # | Gate (SPEC §8 P0) | State | Reason |
|---|---|---|---|
| — | Host check | **failed** | B1 (bwrap), B2 (RAM); §3 |
| 0 | Splits regenerated with `--materialize-frozen`; ids equal the committed `data/*/ids.txt` (352/150/151/402); `tests/test_splits.py` green | not run | needs `.venv_lcb` (setup) |
| 1 | Identity: empty patch → patched forward == base forward exactly (bf16, max abs Δlogit 0) on 50 SELECT prefixes × 128 tokens | not run | needs torch backend + model |
| 2 | CONTROL NLL of the base model within 0.01 of 2.18676 (MLX, `runs/control_nll_base.json`) | not run | same |
| 3 | Greedy M0 on DEV-VAL with vLLM: pass@1 within ±3 pp of 0.4636; median first-divergence position vs `runs/m0_dev_val/outputs.jsonl` | not run | needs vLLM, the evaluator (bwrap), DEV-VAL |
| 4 | `src/tok/tok_tests.py` + default pytest green; `tests/test_sandbox.sh`, `node ext/wsp-editor/selftest.mjs` green | not run | setup gated on the host check; `test_sandbox.sh` needs bwrap |
| 5 | Kernel smoke with the torch backend, ≤ 10 GB VRAM peak | not run | torch kernel port not started |
| 6 | Speed record: vLLM tokens/s (M0, batch) and one probe check; update `runs/check_durations.json` | not run | same |

Nothing in DEV-VAL or TEST was generated, opened for scoring, or used for tuning.

---

## 6. P0 plan once B1 (and optionally B2) are cleared — reproducible from a clean clone

```bash
cd ~/wsp-vocab && git log --oneline -3            # HEAD must contain this report
bash tools/wsl_setup.sh --check                   # must print: bwrap ok …; Host checks passed
bash tools/wsl_setup.sh                           # .venv (torch cu128), .venv_vllm (vllm>=0.17), .venv_lcb, pi, model-free self-tests
export PATH="$HOME/.local/bin:$PATH"
# gate 0 — split files (definitions are NOT regenerated)
(cd data/lcb_raw/LiveCodeBench && ../../../.venv_lcb/bin/python ../../../tools/dump_lcb_meta.py)
.venv/bin/python src/eval/make_splits.py --materialize-frozen
.venv/bin/python -m pytest -q tests/test_splits.py
```

Then, in this order, each step committed on its own (`P0: <what>`):

1. **Vertical slice** (kickoff item 2): `src/backend/` with `mlx` and `torch` implementations selected by `WSP_BACKEND` (default: `mlx` on Darwin, `torch` on Linux); `src/model/base.py` loads the unmodified text model of `Qwen/Qwen3.5-4B` **pinned to the v1 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`** in bf16 on CUDA; record: transformers/torch versions, whether the Gated-DeltaNet layers run the fast kernels (`flash-linear-attention` + `causal-conv1d`) or the slow torch fallback (SPEC §7), peak VRAM (`torch.cuda.max_memory_allocated`), load and forward time, exact commands. Token-ID reproduction on SELECT only (the stored `runs/m0_select/outputs.jsonl` has `text`, `prompt_tokens`, `out_tokens_T0` per problem, no `gen_ids`): (a) tokenizer level — HF `tokenizer.json` of the same revision re-encodes each stored SELECT answer to exactly `out_tokens_T0` old tokens and each SELECT prompt to `prompt_tokens`; (b) model level — greedy continuation of the torch model on a few SELECT prompts vs the stored SELECT `text`, reporting the first-divergence position (bit-exactness across MLX/CUDA is not expected — SPEC §12).
2. **Gate 1**: port `src/model/identity_test.py` to the backend layer; empty patch through `PatchedEngine` on torch (structural copy sharing the same tensors, as the MLX `share=` path from P17).
3. **Gate 2**: port the CONTROL NLL of `src/probes/probes.py` / `kernel._control_nll` and compare with 2.18676.
4. **Gate 4** (model-free parts): guard denylist extended to torch (`torch.autograd`, `torch.optim`, `torch.linalg.lstsq/solve/pinv/inv`) with tests; `pytest -q`; `node ext/wsp-editor/selftest.mjs`.
5. **Gate 5**: `src/guard/kernel.py` namespace on torch (`E`, `fwd`, `fwd_patched`, `write_patch`), forward accounting and guard kept; RSS via `/proc/self/statm` instead of `mach_task_basic_info`; VRAM watchdog via `nvidia-smi`; `tests/kernel_smoke.py`.
6. **Gate 3**: `src/eval/runner.py` gets a vLLM path (`prompt_token_ids`, patched checkpoint dir), M0 on DEV-VAL greedy, `src/eval/evaluate.sh` under bwrap, compare with v1.
7. **Gate 6**: speed record.

---

## 7. Port scope (inspection; `[measured]` by grep)

22 Python files reference MLX: `src/model/{base,patched,build_patch,facts,identity_test}.py`, `src/guard/{kernel,guard}.py` (12 references each), `src/probes/probes.py`, `src/baselines/{stat,ridge,collect_select}.py`, `src/tok/{select,tok_tests}.py`, `src/eval/{saving,side_effects}.py`, tests `{test_guard,test_s2_paths,test_memory,test_kernel_accounting,mem_diag,test_s2_patch,test_kernel_rules}.py`. MLX-free and portable as they are: `src/tok/patch.py`, `src/eval/{runner,prompts,metrics,make_splits,emissions,…}.py`, `src/model/tree_utils.py`, `tests/{kernel_smoke,test_tok_patch,test_splits,test_materialize_frozen,test_kernel_mini,test_kernel_memory}.py`.

macOS-only code that the torch backend must replace: `kernel.rss_gb` (`mach_task_basic_info`), `mx.set_cache_limit / set_memory_limit` (P17), the Seatbelt profiles `src/eval/sb/*.sb` (Linux uses bwrap in `evaluate.sh` and `ext/wsp-editor/sandbox.mjs`, already written). `ext/wsp-editor/*.ts|*.mjs` is backend-agnostic except the `wsp_python` tool description string in `editor.ts` ("mx/nn on the MLX backend, torch on the CUDA backend"), which already names the torch backend.

---

## 8. Hypotheses (SPEC §11)

| ID | Status |
|---|---|
| H2.1 concise prompt (A1) reduces NFE_tgt more than any vocabulary arm | untested (P1) |
| H2.2 with the drafter on, realised NFE saving of merging < ½ of its token saving | untested (P5) |
| H2.3 sampled corpora → more stable token sets, fewer spurious emissions | untested (P2/P3) |
| H2.4 fixed-V replacement in padding/placeholder rows ≈ add-rows mode | untested (P4) |
| H2.5 unadapted drafter: merged tokens reduce τ; S-D rows recover it | untested (P5) |
| H2.6 no training-free construction or editor fixes the input role well enough to beat the safe filter | untested (P4/P6) |

---

## 9. Phase log

### 2026-11-29 17:08–17:15 UTC — P0 start — goal: host check, then setup
Expected: `bash tools/wsl_setup.sh --check` passes; setup runs. Actions: read SPEC §§0–2, 5, 7–10 and the v1 status/conclusion; inspected `src/model/base.py`, `src/model/patched.py`, `src/guard/kernel.py`, `src/eval/runner.py`, `src/eval/make_splits.py`, `src/eval/evaluate.sh`, `ext/wsp-editor/` (sandbox, selftest, cli, preflight); ran the host check (failed at step 0), then measured every host fact by hand (§3). Result: **B1** bwrap missing (sudo needs a password) and **B2** 15.5 GiB RAM; GPU visible, checkout on ext4, user namespaces usable. Made `--check` report all four facts. Decision: **stop** per the kickoff rule; no setup, no downloads, no unsandboxed run; this report; commit `P0: host check — blocker bwrap missing (REPORT.md)`.

---

## 10. Problems (continue from v1's P25)

- **P26 — bubblewrap is not installed and sudo is not passwordless.** Impact: setup cannot start; gates 3 and 4 (evaluator and sandbox tests) and every editor-kernel launch are blocked. Done: reported as B1 with the one-line remedy; nothing bypassed.
- **P27 — the VM has 15.5 GiB RAM, not the 32 GB of SPEC §7.** Impact: the kernel/watchdog memory thresholds (28/34/38 GB) and the "6 GB free" floor are wrong for this host; HF weight loading and vLLM have little CPU-RAM headroom. Done: reported as B2 with the `.wslconfig` remedy; thresholds to be recalibrated on the torch backend before gate 5 (recorded as D3 once chosen).
- **P28 — `C:` (the VHDX backing store) is 88 % full with 63 G free.** Impact: ≈ 22–23 G of planned downloads fit; a second model (Qwen3-4B + DSpark, P5) would not. Done: noted; no action in P0.

---

## 11. Deviations from SPEC v2

| ID | What | Why | Impact |
|---|---|---|---|
| D1 | Setup, venvs and model download were not run; P0 stopped at the host check. | Kickoff: "if CUDA or sandboxing fails, stop with the exact failing command and a focused remedy"; "after the host check passes, run the setup". The sandbox check fails and the fix needs `sudo`. | P0 gates all "not run"; one extra round trip. |
| D2 | `tools/wsl_setup.sh --check` now reports RAM/disk and the `/mnt/c` location, and aggregates failures (exit 1 at the end) instead of stopping at the first missing binary. Install mode is unchanged (fail-fast); the sandbox logic is unchanged. | The kickoff asks to check GPU, RAM, disk and bubblewrap; the old `--check` hid the RAM discrepancy and never reached the GPU line. | None on setup semantics. |


---

## 12. P0 — continuation after B1/B2 (2026-11-29 20:15–21:35 UTC)

### 12.1 Host re-check `[measured]`

| Item | Value | Command |
|---|---|---|
| bubblewrap | `bwrap ok (bubblewrap 0.6.1)`; the namespace check passes (22.04, unprivileged userns) | `bash tools/wsl_setup.sh --check` |
| GPU | RTX 4070 Ti, 12,282 MiB total, **~1,109 MiB held by the Windows side**, 10,886 MiB free, driver 621.24 | `nvidia-smi` |
| RAM | `memory=24GB, swap=16GB` in `.wslconfig` (user): **MemTotal 24,611,176 kB = 23.5 GiB**, MemAvailable 22.7 GiB, swap 16 GiB | `/proc/meminfo` |
| Disk | ext4 251 G / 192 G free; backing store `C:` 488 G / **182 G free** (was 63) | `df` |
| Check result | exit 0 with one WARN (23.5 GiB < the 32 GB of SPEC §7 → D3) | `bash tools/wsl_setup.sh --check` |

Setup (`bash tools/wsl_setup.sh`, log `runs/p0_setup.log`): `.venv` torch **2.11.0+cu128** (CUDA available, bf16 matmul ok), transformers 5.24.1 (= v1 lock), tokenizers 0.23.3, pytest 9.2.0; `.venv_vllm` **vLLM 0.34.0**; `.venv_lcb` LCB @ 28fef95 (`lcb_runner ok`); `sandbox test OK` (bwrap profile), `SELFTEST PASSED`; "Setup done". Model: `Qwen/Qwen3.5-4B` @ `851bf6e` downloaded to the HF cache (2 shards, 5.33 + 3.99 GB, 151 s). **P31**: the setup's `--torch-backend=auto` gave vLLM a `torch 2.14.0+cu126` while its extension links `libcudart.so.13` (`ImportError` at first use); fixed by reinstalling `torch==2.14.0` (+cu130) from PyPI's default build and by removing the flag from `tools/wsl_setup.sh` (uv 0.8.22 cannot express cu13).

### 12.2 Memory guardrails ported to Linux (kickoff item 2) `[measured]`

- `src/guard/meminfo.py` (stdlib only) is the single source of truth: `mem_total_gb`, `mem_available_gb` (Linux MemAvailable; Darwin vm_stat free+inactive+speculative × `hw.pagesize`), `rss_gb` (Linux `/proc/<pid>/statm`, current; Darwin the v1 path), `thresholds()` = 0.70/0.80/0.90/0.10 × MemTotal for warn/refuse/abort/free-floor, env overrides `WSP_MEM_WARN_GB`, `WSP_MEM_REFUSE_GB`, `WSP_WATCHDOG_ABORT_GB`, `WSP_MEM_FREE_FLOOR_GB`. **This host: warn 16.43 / refuse 18.78 / abort 21.12 / floor 2.35 GB** (`python3 -m src.guard.meminfo`).
- `runs/jobwrap.sh` and `runs/rss_sampler.sh`: `free_gb()` = MemAvailable on Linux, vm_stat kept for Darwin; the v1 literals 38/6 are gone, thresholds are sourced with `eval "$(python3 -m src.guard.meminfo --sh)"`; `WSP_JOBWRAP_LOG` lets tests redirect the (tracked) `runs/watchdog.log`. The wrapper ran the real P0 jobs on Linux (identity 17:58–18:07, slice 18:07–18:09; `runs/watchdog.log` shows `thresholds(mem_total=23.47GB: rss_abort=21.12 free_floor=2.35)`).
- `src/guard/kernel.py`: `MEM_WARN_GB/MEM_REFUSE_GB/WATCHDOG_ABORT_GB` come from the module (+`MEM_FREE_FLOOR_GB`, `MEM_TOTAL_GB`); `rss_gb()` is the Linux current RSS; `free_memory()` is backend-aware (torch: `gc` + `torch.cuda.empty_cache()`, reports VRAM allocated/reserved; MLX: unchanged) and the brief text (`ENVIRONMENT_DOC["free_memory()"]`) names both backends and the host's numbers; the kernel `ready` message carries `backend` and `memory_thresholds`. `KERNEL_BUDGET_GB` is env-configurable (`WSP_KERNEL_BUDGET_GB`, default 20).
- Tests: `tests/test_mem_thresholds.py` 15 passed (derivation, overrides, ordering, invalid values, host facts, `--sh` output, wrappers share the source, brief text, a real `jobwrap.sh true` job). Default suite: **37 passed, 10 skipped** (MLX-only unit tests: dynamic stubs, module proxies, S2 paths, one kernel rule — the Linux `mlx` wheel installs but is broken here, `libmlx.so` missing), 8 deselected (heavy). `node ext/wsp-editor/selftest.mjs`: PASSED.

### 12.3 Backend layer and vertical slice (kickoff item 4) `[measured]`

- `src/backend/`: `__init__.py` (`WSP_BACKEND`, default mlx on Darwin, torch elsewhere), `mlx_engine.py` (v1 `BaseEngine`/`PatchedEngine` moved verbatim, `mlx.core` imported lazily), `torch_engine.py` (`TorchBaseEngine`, `TorchPatchedEngine`), `serialize.py` (backend-neutral safetensors). `src/model/base.py` / `patched.py` are facades dispatching on the backend (interface unchanged; `src/model/build_patch.py` and `identity_test.py` are backend-neutral). The MLX path is untested on this host (no Mac) — its code was moved, not changed.
- What the torch engine loads: only the 426 `model.language_model.*` tensors of the VLM checkpoint, remapped to `Qwen3_5ForCausalLM`, into a meta-device module with `load_state_dict(strict=True, assign=True)`; `lm_head` tied to `embed_tokens` (same Parameter); the two non-persistent RoPE buffers are rebuilt on CPU. Asserted: **4,205,751,296 params, 426 tensors (= v1 facts 3.4.1)**, bf16, sdpa, 24 Gated-DeltaNet + 8 full-attention layers, no `requires_grad`, every forward under `torch.inference_mode()`. `structural_copy` (the `share=` path) rebuilds the tree over the same tensors (verified by `data_ptr()`), +0.03 s, +0 GB.
- Kernels: `flash-linear-attention` 0.6.0 (Triton 3.6.0) provides the chunk/recurrent GDN kernels; `causal_conv1d` is **not installed** → transformers' reference torch implementation for the causal convolutions (recorded; SPEC §7). HF eager path: load 4.5 s, prefill 87 ms (558 tokens), **decode 40.7 ms/step = 24.6 tok/s**, peak VRAM 8.15–8.19 GB.
- Token ids on SELECT (`runs/p0_slice/slice.json`): 20/20 stored M0 answers re-encode to exactly `out_tokens_T0`, 20/20 prompts to exactly `prompt_tokens` (same `tokenizer.json`, sha256 `5f9e4d49…`, same chat template: im_start 248045, im_end 248046, empty think block 248068/271/248069/271).
- Greedy vs the stored MLX text (SELECT, 128 tokens): 12/20 answers identical over the whole generated span, median first divergence 407.5 characters — cross-backend numerics (SPEC §12: compare distributions, not strings).

### 12.4 P0 gates — state at 21:35 UTC (supersedes §5)

| # | Gate | State | Evidence |
|---|---|---|---|
| 0 | splits via `--materialize-frozen` | **passed** | 1055 problems dumped; 352/150/151/402 materialized; `pytest -q tests/test_splits.py` 6 passed; `git status data/` clean |
| 1 | identity (empty patch, 50 × 128) | **passed (torch)** | `runs/p0_identity/metrics.json`: 6,400 positions, **max abs Δlogit 0.0**, 50/50 identical greedy sequences (6,295 tokens), 480 s, peak VRAM 8.146 GB. Command: `bash runs/jobwrap.sh .venv/bin/python src/model/identity_test.py --run-id p0_identity` (it was run with the default `--run-id e2_identity` and the result moved; v1's MLX file is restored unchanged). |
| 2 | CONTROL NLL within 0.01 of 2.18676 | **passed (torch)** | 2.18645 over 200 texts / 11,195 tokens, Δ −0.0003, 20 s (`runs/p0_slice/slice.json`). Command: `bash runs/jobwrap.sh .venv/bin/python src/model/p0_slice.py --run-id p0_slice` |
| 3 | M0 DEV-VAL on vLLM ±3 pp | **not run — blocked (P30)** | engine init failed 3×, 4th attempt interrupted |
| 4 | tok tests + pytest + sandbox + selftest | **partial** | pytest 37/10 skipped green; `test_sandbox.sh` OK; selftest PASSED; `src/tok/tok_tests.py` not run (loads the tokenizer through `mlx_lm`, needs `tokenizer_dir()`) |
| 5 | kernel smoke, torch backend, ≤ 10 GB | not run | namespace not ported |
| 6 | speed record | **partial** | HF path measured (§12.3); vLLM tokens/s and `check_durations.json` not measured |
| — | native-MTP NFE_tgt baseline (user item 4) | **not run** | same blocker; runner written (`src/eval/vllm_run.py`: `prompt_token_ids`, recorder on `engine_core.get_output()`, per-request steps with committed tokens, τ) |

### 12.5 Memory findings during P0 (three different problems)

1. **Host RAM (B2, resolved by the user).** WSL gave the VM 15.5 GiB (50 % of 32 GB); now 23.5 GiB with 16 GiB swap. Everything downstream derives from MemTotal (§12.2); the SPEC's 32 GB budget and its 38 GB abort are no longer assumed (D3).
2. **VRAM over-reservation from my own facade bug (P29, fixed).** `BaseEngine.__new__` returned an already-initialised subclass instance, so Python ran `TorchBaseEngine.__init__` a second time: every `BaseEngine()` loaded the model **twice**, the first copy was orphaned in cached segments (`allocated 7.93 GB`, `reserved 15.86 GB` on a 12 GB card), and WDDM demoted the live weights to shared system memory. Symptom: decode 856–1,482 ms/step; the torch profiler showed 249 bf16 matrix–vector products per step at 3.7 ms each (≈12.7 GB/s, PCIe-bound) although the same op on a resident weight takes 103 µs (457 GB/s). Diagnosis: `memory_allocated` vs `memory_reserved`, a stand-alone matvec micro-benchmark, per-layer timing (32/32 layers fast right after a clean load). Fix: create the implementation instance uninitialised so `__init__` runs once (`reserved == allocated == 7.93 GB`), plus `structural_copy` rebinds the non-persistent RoPE buffers. After the fix: 38–40 ms/step. Side finding: `nvidia-smi` under WSL is **not** a reliable residency indicator (3.8 GB "used" with 7.9 GB allocated; 11.9 GB when over-reserved).
3. **vLLM does not fit at SPEC §7's settings (P30, open).** Model loading takes **8.56 GiB**; Windows holds ~1.1 GiB; at `gpu_memory_utilization=0.85` with the default `max_num_batched_tokens=8192` the KV cache gets **−0.08 GiB** ("No available memory for the cache blocks"); 0.90 with 2048 batched tokens → 0.53 GiB, fails after CUDA-graph capture and warmup; 0.95 → 1.12 GiB, still not enough after graphs and warmup. The fourth attempt (`--enforce-eager`, 0.90, `max_num_seqs 8`) was interrupted before any output. Options to try next, in order: `--enforce-eager` with `max_num_seqs 4` at 0.90–0.95; `max_model_len 4608` (prompt ≤ 600 + 4096); vLLM's extensible KV cache (`util 1.0`); if none fits, run gate 3/MTP with batch 1 and eager mode, labelled as such. The DEV-VAL M0 run needs ~316k tokens; eager batch 1 at ~25–60 tok/s is 1.5–3.5 h (estimate), acceptable but it must go through the queue.

### 12.6 Problems and deviations (continue from §10–§11)

- **P26 (bwrap)** — resolved by the user (`bubblewrap 0.6.1`), check passes. **P27 (RAM 15.5 GiB)** — resolved by the user (24 GB → 23.5 GiB); D3. **P28 (C: 88 % full)** — resolved by the user (182 G free).
- **P29 — double model load through the facade `__new__`** (§12.5-2): cost ≈ 40 min of diagnosis; fixed; lesson: a `__new__` that returns an initialised instance of a subclass makes CPython call `__init__` again — return `super().__new__(Impl)` and let `__init__` run once.
- **P30 — vLLM KV cache does not fit** (§12.5-3): open; blocks gates 3/6 and the MTP baseline.
- **P31 — vLLM 0.34.0 + `torch 2.14.0+cu126`** (`libcudart.so.13` ImportError): fixed by the PyPI default build (+cu130); setup script updated so a clean clone does not hit it.
- **P32 — MLX-only unit tests cannot run here**: the Linux `mlx` wheel installs but `import mlx.core` fails (`libmlx.so`); they are skipped explicitly (`importorskip`) and must run on the Mac.
- **D3** — RAM budget: SPEC §7 assumes 32 GB; the host has 23.5 GiB by user decision; all thresholds derive from MemTotal.
- **D4** — `pytest.ini` `testpaths = tests` (so `src/**/*_test.py` is no longer collected as tests); MLX-only tests skip instead of breaking collection.
- **D5** — `tools/wsl_setup.sh`: `--check` FAILs below 16 GiB RAM and WARNs below 32; vLLM is installed without `--torch-backend` (P31).
- **D6** — gate 1 compares all 128 positions per prompt (v1: last position only) and runs the patched engine with `share=` (the kernel's path).

### 12.7 Phase log (continuation)

- **2026-11-29 20:15–20:40 UTC — re-check, setup, model download.** Check: exit 0 (WARN RAM). Setup done (P31 found and fixed). Model at `851bf6e` cached. Guardrail port written while downloads ran (tests 15/15).
- **20:40–21:05 — torch backend.** Text-only load with key remap and strict load (two false starts on the key prefix and meta buffers), synthetic check bit-exact; then the slow-decode investigation (P29, §12.5-2) ending in the facade fix: 24.6 tok/s.
- **21:05–21:12 — gate 0 and gate 1** under `jobwrap.sh` on Linux: splits materialized; identity bit-exact on 6,400 positions (480 s).
- **21:12–21:25 — slice**: token ids 20/20 + 20/20, CONTROL NLL Δ −0.0003 (gate 2), HF speed. `vllm_run.py` written.
- **21:25–21:35 — vLLM**: P31 fix (torch cu130); KV-cache failures at 0.85 / 0.90 / 0.95 (§12.5-3); eager attempt interrupted by the user. **Decision: commit and push, stop, report the memory issues.**
