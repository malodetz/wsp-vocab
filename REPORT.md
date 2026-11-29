# REPORT v2 — wsp-vocab on WSL2: PyTorch/CUDA port and NFE measurement

Project: vocabulary editing by weight-space programming, measured in target forwards (SPEC v2.0, 2026-11-29).
Executor: pi orchestrator (model `glm-5.4`, provider `zai`). v1 report frozen in `docs/v1/REPORT_v1.md`.
Tags: `[measured]` (a command produced the number; the command is given), `[inference]`, `[hypothesis]`.
Nothing is deleted from this report; corrections are appended.

---

## 1. Status

| | |
|---|---|
| **Current stage** | **P0 (port MLX → PyTorch/CUDA), stopped at the host check** by the kickoff rule ("if CUDA or sandboxing fails, stop with the exact failing command and a focused remedy"). The sandbox check fails: bubblewrap is not installed and installing it needs `sudo`, which is not passwordless here. |
| **Done** | Host check with all four facts the kickoff asks for (GPU, RAM, disk, bubblewrap) — §3. `tools/wsl_setup.sh --check` now reports all of them and aggregates failures instead of stopping at the first missing binary (only code change of this run). This report. |
| **Not done** | Setup (`bash tools/wsl_setup.sh`), the venvs, the model download, the torch backend, P0 gates 1–6 — all **not run** (§5). The kickoff gates the setup on a passed host check. |
| **Next (user)** | Clear B1 (`sudo apt-get install -y bubblewrap`) and decide on B2 (WSL RAM 15.5 GiB vs the 32 GB the spec assumes; `.wslconfig` on the Windows side). Then re-run the kickoff; §6 is the exact P0 command sequence. |
| **Blockers** | **B1** bubblewrap missing (§4). **B2** VM sees 15.5 GiB RAM, not 32 GB (§4) — not a blocker for the setup itself, but the kernel/watchdog memory thresholds in `src/guard/kernel.py` (28/34/38 GB) are infeasible on this VM and must be recalibrated before gate 5. |
| **USD spent** | 0 (no editor sessions; `LEDGER.csv` unchanged, header only). `OPENROUTER_API_KEY` is set in the environment (never printed). |
| **GPU jobs** | none running; no lock file. |
| **Last update** | 2026-11-29 17:15 UTC |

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
