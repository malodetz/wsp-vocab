# REPORT v2 — wsp-vocab on WSL2: PyTorch/CUDA port and NFE measurement

Project: vocabulary editing by weight-space programming, measured in target forwards (SPEC v2.0, 2026-11-29).
Executor: pi orchestrator (model `glm-5.4`, provider `zai`). v1 report frozen in `docs/v1/REPORT_v1.md`.
Tags: `[measured]` (a command produced the number; the command is given), `[inference]`, `[hypothesis]`.
Nothing is deleted from this report; corrections are appended.

---

## 1. Status

| | |
|---|---|
| **Current stage** | **P8′ done — the frontier under a thinking budget, §19.** On DEV-EDIT the loop-breaking edit moves the pass@1-vs-forwards frontier (pre-registered D52 met at B = 8,192 and 12,288: E\*+12,288 = 0.687 at 2,444 forwards / solve against the original model's 0.620 at 2,710 and A1b-8192's 0.613 at 2,276; largest margin + 10 problems, 18 fixed / 8 broken, p = 0.076), **but the held-out confirmation failed its bar (D56)**: on DEV-VAL the same comparison is + 2.6 pp [− 3.3, + 8.6], 13 / 9, p = 0.52, forwards / solve − 5.9 %, and A1b-8192 remains the best DEV-VAL point (0.603 at 2,552). E\* = E1 β = 0.5 top-64 on layers 17–18 (D53; a rule-based choice inside the screen's noise floor); the τ-preserving column choice is not a forwards lever (the edit moves the drafter's inputs by ≤ 0.25 % of their natural sd — the τ loss is a composition effect). Three paid S2 loop-edit editor sessions (GPT-6.2 Astra Pro, D57): USD 10.10 + 0.46 shakedown; the best submitted edit screens at − 20 % on 48 problems but is 97 / 150 at 2,661 on DEV-EDIT at 12,288 (not accepted against E\* 103 at 2,444) and 75 / 144 at + 6.5 % on the full screen. **Decision: A1b-8192 stays the only lever confirmed on held-out data; the loop edit is a training-free pass-rate lever with a consistent sign on both splits whose held-out size is within noise at this sample size (§19.5).** The planned programme (P0′–P8′) is complete.** Previous: P7′ (§18): loop direction real and editable without training, not a forwards lever on DSpark, does not compose with A1b-8192 at 8k. P5b′ (§17): vocabulary on DSpark closed by the round oracle (D39 c). |
| **Done** | P8′ (§19): budget driver fixed and confirmed (P67), the frontier under a thinking budget measured on DEV-EDIT and DEV-VAL, three S2 loop-edit editor sessions. P7′ (§18): loop-breaking edits. P4′ (§15, two catastrophic rungs, stop rule) **and P5′**: step 0 fixes (T3-aware kernel brief, `disabled` export + bias refusal with round trip, D27 metrics, D28 patch-aware cross-check); greedy SELECT corpus (4.36 M tokens) with the pre-registered FIT/HOLD split (D29); offline OUTPUT-role gate over all 4.36 M positions (own-t₁ arms + D34 extended-negative arms, joint check); offline INPUT-role gate (E0 / L1 / mean) + the 40-problem prefix generation test (D31 pass); kernel tools `check_output_precision` / `check_input_agreement` (smoke on a replace-mode set green); SPEC §8 amendment pre-registered before any result. |
| **Blockers** | none. B3 is resolved (editor key present, harness retooled for S2 loop edits, value limit 600k ≥ the 524,288-value reference edit). Host: the WSL2 9p flush issue (P65) did not recur; `sync -f` everywhere stays. |
| **USD spent** | 10.56 (v2 ledger: shakedown 0.46 on GLM-5.4; 3 paid loop-edit sessions on `openai/gpt-6.2-astra-pro` 3.04 + 3.11 + 3.94; authorised cap 20). |
| **GPU jobs** | none running; lock released. |
| **Last update** | 2026-12-13 21:15 UTC (P8′) |

_(Superseded statuses: §12–§14.)_

---

## 2. Main decision table

No vocabulary arm of v2 reached DEV-VAL (the direction was closed offline, §16–§17). The measured v2 arms are the **loop-breaking weight edits** (no vocabulary change: `vocab mode` = none); columns as SPEC §11, `—` = not applicable / not measured. Greedy, DSpark on, DEV-EDIT 150 unless stated; forwards / solve = Σ `spec_verify_ct` / passes. Baselines on the same problems: A0 (no budget) 0.620 at 3,738; A1b-8192 (= A0 + budget 8,192) 0.613 at 2,276; A0 + 12,288: 0.620 at 2,710; DEV-VAL: A0 0.5828 at 4,679, A1b-8192 0.6026 at 2,552.

| arm | vocab mode (add/replace) | scope | fitting | drafter | pass@1 [split, CI] | L_tok (tokens / solve) | τ (pooled) | NFE_tgt (total; per solve) | bytes/fwd | use_rate | spurious rate | CONTROL ΔNLL | run path |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 β = 1 top-64 (layers 17–18), no budget | none | S2 body, 524,288 values | closed form (reference arm) | DSpark | 0.680 [DEV-EDIT, +6.0 pp (0, +12)] | 15,834 | 4.83 | 334,371; 3,278 | — | — | — | — | `runs/p7_dev_edit_E1_b1_top64` |
| E1 β = 0.5 top-64 (layers 17–18) = E\*, no budget | none | S2 body, 524,288 values | closed form (reference arm) | DSpark | screen only: 83 / 144 at 4,738 | — | 4.72 | 393,271; 4,738 | — | — | — | — | `runs/p8_screen_E1_b0p5_top64_greedy` |
| E\* + budget 8,192 | none | idem + A1b forcing | idem | DSpark | 0.647 [DEV-EDIT, +2.7 pp vs A0; vs A0+8k +3.3 (−3.3, +10.0)] | 9,445 | 4.37 | 209,644; 2,161 | — | — | — | — | `runs/p8_front_E1_b0p5_top64_b8192` |
| **E\* + budget 12,288** | none | idem | idem | DSpark | **0.687 [DEV-EDIT, +6.7 pp (0, +12.7) vs A0; +6.7 (0, +13.3) vs A0+12k]** · DEV-VAL 0.596 (+2.6 pp (−3.3, +8.6) vs A0+12k) | 10,967 | 4.49 | 251,752; **2,444** (DEV-VAL 282,300; 3,137) | — | — | — | — | `runs/p8_front_E1_b0p5_top64_b12288`, `…_dev_val` |
| E\* + budget 16,384 | none | idem | idem | DSpark | 0.680 [DEV-EDIT, +6.0 pp (0, +12) vs A0; +2.7 (−4.0, +9.3) vs A0+16k] | 12,512 | 4.56 | 279,914; 2,744 | — | — | — | — | `runs/p8_front_E1_b0p5_top64_b16384` |
| editor edit `ed-loop-2` (rank-1 removal on the writers of layers 27–29) + budget 12,288 | none | S2 body, 598,016 values | LLM editor (GPT-6.2 Astra Pro, session 2) | DSpark | 0.647 [DEV-EDIT, +2.7 pp vs A0; −6 problems vs E\*+12k] — **not accepted (D57)** | 11,753 | 4.42 | 258,110; 2,661 | — | — | — | — | `runs/p8_front_ed_ed-loop-2_b12288`, screen `runs/p8_screen_ed_ed-loop-2_greedy` |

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


---

## 13. P0′ — testbed T3: LFM2.5-2.6B + DSpark on SGLang (2026-11-29, D7)

Decision D7 (user, SPEC §7/§8 amendments dated 2026-11-29): T3 replaces Qwen3.5-4B as the NFE testbed; Qwen3.5-4B stays the v1 continuity reference (gates 1–2 passed); T2 deferred. LFM2.5-2.6B always thinks.

### 13.1 Pins and checkpoint facts `[measured]` (`runs/p0_t3_repos.json`)

| | target `LiquidAI/LFM2.5-2.6B` | drafter `LiquidAI/LFM2.5-2.6B-DSpark` |
|---|---|---|
| HF commit | `7141b56cd4650af95c7c7b86983443aed050c96a` (2026-11-03) | `458cedab07d0f7b2b05700c77e1aa463d43d6f04` (2026-08-20) |
| weights | 5.02 GB bf16, 2 shards, 266 tensors | 0.61 GB bf16, 62 tensors |
| architecture | `Lfm2ForCausalLM`: 30 layers = 22 `conv` + 8 `full_attention`, hidden 2048, 32 Q / 8 KV heads (head_dim 64), intermediate 10,752, conv_L_cache 3, rope_theta 1e7, vocab 128,000, **tied** | `Lfm2DSparkDraftModel` (config `model_type qwen3`): 5 attention layers, **block_size 9**, `markov_rank 256`, `dflash_config.mask_token_id 125017` ✓, `target_layer_ids [2, 9, 17, 21, 27]` ✓, `rope_is_neox_style false` ✓, `enable_confidence_head true`; tensors: `fc` (2048×10240 = 5 target layers), `hidden_norm`, `norm`, 5 × (q/k/v/o + q_norm/k_norm + MLP), `confidence_head.proj` (1×2304), **`markov_head.markov_w1/w2` (128000×256)**; **no embed / lm_head** ✓ |
| eos / bos / pad | 124900 / 124894 / 124893; `generation_config` eos `[124900]` | — |

### 13.2 Tokenizer and reservoir `[measured]` (`tools/t3_facts.py` → `runs/p0_t3/facts.json`)

- BPE vocab **124,893** (ids 0–124,892) + **124 added tokens** (124,893–125,016; 100 of them `<|img_row_N_col_N|>` = 124,908–125,007, `special=True`) → 125,017 tokenizer entries; model rows 125,017–127,999 (**2,983**) map to no token; **125,017 = DSpark mask token** (excluded) → **reservoir 2,982 rows (125,018–127,999) = 11.9 × Qwen3.5-4B's 250**.
- None of the no-token rows or the img ids occurs in 502 LCB prompts (SELECT + DEV-EDIT), the stored M0 answers on those parts, CODE-AUX, or the chat template (0 occurrences). The literal `<|img_row_1_col_1|>` does encode to its id (special added token), so img rows are reachable by text and are **not** a free reservoir.
- Row norms (L2, fp32): `embed_tokens` trained rows mean 0.85 (0.42–1.29); the 2,982 reservoir rows are **near-identical copies** of one vector (norm 0.4256–0.4257, pairwise distance median 0.0), as are the 100 img rows (0.4256); mask row 0.5465. Drafter `markov_w1/w2`: trained rows ≈3.8/4.1 (median 4.2/4.3); reservoir rows small distinct vectors ≈0.32/0.34 (pairwise ≈0.41); img rows ≈0.32/0.34; mask 0.30/0.36. `[inference]` the reservoir rows are padding-like on both sides; replacing them changes nothing the tokenizer can address.

### 13.3 SGLang server `[measured]` (`runs/p0_t3/sglang_attempts.json`, logs `runs/p0_t3/sglang_*.log`)

`.venv_sglang` = SGLang 0.5.23 (2026-10-30; first release with DSpark-for-LFM2 is 0.5.19), torch 2.14.1+cu130, flashinfer 0.7.2, flash-attn-4 4.0.0b41, sglang-kernel 0.4.10, transformers 5.19.0 (`requirements-sglang-lock.txt`, 207 pins; `tools/wsl_setup.sh --with-sglang`; `sglang[all]` is not installable — it needs the flash-attn-4 pre-release marker, base `sglang` is used).

**Working command (attempt 13 = the user's flags unchanged, no memory knob lowered):** `python -m sglang.launch_server --model-path <target@7141b56> --speculative-algorithm DSPARK --speculative-draft-model-path <drafter@458ceda> --speculative-draft-attention-backend flashinfer --disable-radix-cache --mem-fraction-static 0.80 --max-running-requests 8 --context-length 16384` → READY in 71 s; DSpark runner `gamma=9, verify_num_draft_tokens=10, query_token_num=9, sample_from_anchor=True, mask_token_id=125017`; weights 5.60 + 0.65 GB; KV pool 93,222 tokens (K 0.71 + V 0.71 GB; drafter 0.44 + 0.44 GB); CUDA graphs bs 1–8 (target verify 23 s, draft 14 s); **1.22 GB free** at the end. Baseline (same without `--speculative-*`): KV pool 195,229 tokens, 1.54 GB free. The server runs under `runs/jobwrap.sh` (`src/eval/sglang_server.sh start|stop`).

The 12 failed attempts were all **environment, not memory**: (1) no `nvcc` (WSL has no CUDA toolkit; fixed with `CUDA_HOME` = the venv's pip toolkit `nvidia/cu13`); (2) `ninja` not on PATH (venv bin); (3–5, 7) flashinfer JIT: vendored CCCL rejects nvcc 13.5 vs CUDA 13.0 headers, then PTX 9.5 vs ptxas 9.0 from a mixed 13.0/13.5 toolchain (fixed by `nvidia-cuda-runtime==13.5.37` so headers/compiler agree); (6) my own too-broad cleanup deleted the shared `nvidia/cu13/lib` (restored from the owning packages' RECORDs); (8) triton backends: "Lfm2ForCausalLM does not support triton attention backend"; (9–10) `fa4`: sgl-kernel JIT link failures (`-lcudart` only versioned, `-lcuda` only under `/usr/lib/wsl/lib`) → fixed with venv-local symlinks + `LIBRARY_PATH`; (11) `fa4`: "paged KV not supported on SM 8.0" (Ada); (12) `-lcuda` symlink. All fixes are inside `.venv_sglang` or `src/eval/sglang_server.sh`; no sudo, no system change (P33–P35).

### 13.4 NFE runner and acceptance sanity `[measured]` (`runs/p0_t3_sanity20_dspark`, `runs/p0_t3_sanity20_baseline`)

`src/eval/sglang_run.py`: prompts = stock LCB messages rendered by the pinned tokenizer (template ends `<|im_start|>assistant\n<think>`), sent as `input_ids`; per request `spec_verify_ct` (target verify steps = target forwards, zero-accept steps included) and `completion_tokens` from `meta_info`; τ = completion/verify; cross-check on 5 prompts: `completion_tokens` = tokens of the returned text **+ 1 EOS** when finished, and verify ≤ committed — holds. Per-request `seed` is not a field of this SGLang version (sampling is governed by the server seed).

20 code prompts, greedy, batch 1, max 2048: **with DSpark τ mean 4.82 / median 4.83 / pooled 4.47**, 245 tok/s, 54.9 target forwards/s, accept rate 0.42 — inside the vendor's range (~4.5 HumanEval), i.e. interleaved RoPE is in effect (the PR's Neox bug gives ~1.9). Baseline: τ = 1.0, 81.5 tok/s → **3.0× at batch 1**. Output: 89.4 % thinking tokens, 10.5 % code, 0 prose; 1/20 truncated at 2048.

### 13.5 DEV-VAL M0 with DSpark `[measured]` (`runs/lfm2_m0_dev_val_dspark/`)

Greedy, 151 problems, max_new_tokens 12,288 (context 16,384), server batch 8: 1,195,166 output tokens (mean 7,915, median 9,811); **44.4 % truncated** at 12,288, 43.7 % never reach `</think>` (empty code 44.4 %); token split **98.1 % think / 0.8 % prose / 1.1 % code** — v1's "75 % prose" does not transfer (the model spends its budget thinking). NFE: **target forwards per request mean 1,757 (median 2,026), total 265,353; τ mean 4.53, median 4.46, pooled 4.50**; 1,337 tok/s aggregate, 297 target forwards/s; wall 894 s. `[inference]` "high enough" for LCB thinking means ≥ 32k context (next phase); the paired baseline below uses the identical limit, so the NFE comparison is valid.

### 13.6 DEV-VAL M0 baseline and the paired comparison `[measured]` (`runs/lfm2_m0_dev_val_baseline/`, `runs/lfm2_m0_dev_val_dspark/`, `metrics_eval.json`)

| | M0 (drafter off) | M0 + DSpark |
|---|---|---|
| engine / batching | SGLang 0.5.23, flashinfer, `mem_fraction_static 0.70` (a2, D10), `max_running_requests 8`, client in chunks of 32 (D11) | same flags + `--speculative-algorithm DSPARK --speculative-draft-model-path … --speculative-draft-attention-backend flashinfer`, `mem_fraction_static 0.80`, one batch of 151 |
| decoding / limit | greedy, max_new_tokens 12,288, context 16,384 | same |
| **pass@1** (151) | **0.5033** (76) | **0.5166** (78); Δ +1.3 pp, bootstrap CI [−4.0, +6.6], McNemar p 0.80 (9 fixed / 7 broken) |
| truncated at 12,288 | 44.4 % (0 of 67 pass) | 44.4 % (0 of 67 pass); finished answers 78/84 = 0.929 |
| output tokens | 1,196,249 (mean 7,922, median 9,541) | 1,195,166 (mean 7,915, median 9,811) |
| think / prose / code | 98.1 % / 0.7 % / 1.1 % | 98.1 % / 0.8 % / 1.1 % |
| **NFE_tgt total** | **1,196,249** (one per token) | **265,353** → **4.51× fewer target forwards** |
| NFE_tgt per request | mean 7,922, median 9,541 | mean 1,757, median 2,026 |
| τ (tokens per target forward) | 1.0 | mean 4.53, median 4.46, pooled 4.50; engine accept rate 0.39 |
| wall-clock / throughput | 2,512 s, 476 tok/s aggregate | 894 s, 1,337 tok/s aggregate (batching differs — indicative, 2.81×) |
| peak VRAM (torch counters in the server log) | weights 5.60 GB, KV 1.49 + 1.49 GB, 1.54 GB free after graphs | weights 5.60 + 0.65 GB, KV 0.71 + 0.71 GB, drafter KV 0.44 + 0.44 GB, graphs 0.32 GB, **1.22 GB free** |

Both runs were evaluated with the stock LCB evaluator under bwrap (`src/eval/evaluate.sh`, now with a per-run HF cache mirror, D9). `[inference]` DSpark at temperature 0 is lossless in pass@1 terms (Δ within noise) but **not token-identical** to the baseline decode: 0/151 identical texts, median first divergence 393 chars, same length 59/151, same finish 135/151 — the verify path's batched kernels flip near-ties (P38). Consequently "identical greedy tokens" can only be required within one engine configuration (the round trip below), not between drafter on/off.

### 13.7 LFM2 torch gates and the export → SGLang round trip `[measured]`

| gate | result | evidence |
|---|---|---|
| identity, empty patch, 50 × 128 | **passed**: 6,400 positions, max abs Δlogit **0.0**, 50/50 identical greedy sequences (6,400 tokens), 268 s, peak VRAM 5.14 GB | `runs/p0_t3_identity_lfm2/metrics.json`; `bash runs/jobwrap.sh .venv/bin/python src/model/identity_test.py --model lfm2 --run-id p0_t3_identity_lfm2` |
| CONTROL NLL (new reference) | **3.3944** (200 texts, 9,872 tokens, torch bf16); not comparable to Qwen3.5's 2.1868 (other tokenizer/model) | `runs/p0_t3/control_nll_lfm2.json`, `runs/p0_t3_slice_lfm2/slice.json` |
| token-id round trip on SELECT | 40/40 (20 SELECT prompts + 20 CODE-AUX files: decode(encode(x)) == x); SELECT prompts median 543 / max 1,450 tokens; template tail `<|im_end|>\n<|im_start|>assistant\n<think>` | same |
| `src/tok/tok_tests.py` on torch | **all passed on 5 real sets** (TS-std-8, TS-gain-32, statv2_std8, statv2safe_std8, mean_std8); ported to `tokenizer_dir()` | `runs/e2_tok_tests_torch/metrics.json` |
| **export → SGLang round trip** | **passed**: `tools/export_t3.py` (empty patch → `models_v2/t3_export/empty/{target,drafter}`, 5.7 GB, 6 s; Markov rows carried through) served by the identical DSpark command (same memory footprint) → **20/20 identical texts, 20/20 identical per-request NFE**, completion tokens and finish reasons identical | `runs/p0_t3_sanity20_dspark_exported/compare_vs_p0_t3_sanity20_dspark.json` |
| kernel smoke on torch (gate 5) | **not run** — `src/guard/kernel.py`'s namespace (`acts`, `logits`, `fwd_patched`, `_hidden_by_layer`) is still MLX-only | remaining work |

Engine facts (`Lfm2ForCausalLM`, transformers 5.24.1): 266 tensors, 2,697,198,592 params, tied, bf16, sdpa, **conv layers on the reference torch path (`causal_conv1d` not installed)**; HF eager decode 22.5 ms/step (44 tok/s), prefill 49.5 ms at ~534 tokens; load 3.3 s. `src/backend/torch_engine.py` now dispatches on `model_type` (`lfm2`, `qwen3_5`), derives `V`/`D`/stop ids from the loaded model, and rebuilds non-persistent buffers generically.

### 13.8 Sampled-corpus smoke `[measured]` (`runs/p0_t3_smoke_t02_select20_dspark/`)

T = 0.2, n = 2, 20 SELECT problems, drafter on, max_new_tokens 4,096 (one batch): 40 samples, mean 3,705 tokens, τ mean 4.20 (sampling accepts less than greedy, as expected), 905 tok/s, 896 target forwards per sample, 99.1 % thinking, 77.5 % truncated at the small cap. Per-request `seed` is not available on this SGLang version (sampling governed by the server seed) — the P2 corpus needs `--random-seed` per run and must record it.

### 13.9 Step 7 (optional) — dropped `[measured]`

One Qwen3.5-4B vLLM attempt with `--enforce-eager --max-num-seqs 4 --max-model-len 4608 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.95`: "Available KV cache memory: 1.15 GiB" then "No available memory for the cache blocks … after the model, its activations, CUDA graphs and warmup". Recorded (P37), dropped as instructed; Qwen3.5-4B remains the torch-side v1 reference only.

### 13.10 P0′ gates, problems, deviations, next phase

| gate | state |
|---|---|
| 1 pins + drafter config/tensors | passed |
| 2 tokenizer/reservoir facts | passed (reservoir 2,982 rows; mask excluded; img rows reachable by text, not free) |
| 3 SGLang target + drafter, baseline | passed (13 attempts; user flags unchanged; 0.80 for DSpark, 0.70 for the baseline, D10) |
| 4 NFE runner + 20-prompt sanity | passed (τ 4.82; cross-check holds) |
| 5 LFM2 torch gates + round trip | passed except the kernel smoke (not run) |
| 6 DEV-VAL M0 ± DSpark + sampled smoke | passed (numbers above); truncation 44 % is the limiting factor |
| 7 optional vLLM | failed, dropped |

Problems (continue from P32): **P33** no CUDA toolkit in WSL → flashinfer/sgl-kernel JIT needed `CUDA_HOME` (pip toolkit), `ninja` on PATH, a uniform 13.5 toolchain (`nvidia-cuda-runtime==13.5.37`), `-lcudart`/`-lcuda` symlinks — all inside `.venv_sglang`/`sglang_server.sh`; **P34** triton backends rejected for LFM2, `fa4` has no paged KV on Ada → flashinfer is mandatory for this model; **P35** my cleanup deleted the shared `nvidia/cu13/lib` (restored from RECORDs); **P36** the first baseline was aborted by the RAM watchdog ("system free 0.6 GB") — caused by my 5.7 GB export filling the dirty page cache, not by the server (RSS 5.4 GB, 18 GB free in the sampler); the re-run used 0.70 (unnecessary in hindsight, D10) and chunked requests (D11); **P37** vLLM step 7; **P38** DSpark greedy ≠ baseline tokens (P38, §13.6); **P39** 44 % of DEV-VAL answers truncate at 12,288 tokens of thinking — "high enough" needs ≥ 32k context (next phase: `--context-length 32768`, max_new_tokens ≥ 24k, KV pool then limits concurrency to ~3 full-length sequences at 0.80).

Deviations: **D7** testbed T3 (SPEC amendments); **D8** SGLang environment fixes inside the venv (flashinfer kept as the user specified; `sglang[all]` not installable → base `sglang==0.5.23`); **D9** `evaluate.sh` mirrors the HF module/dataset caches per run (lock files) instead of exposing the real cache rw to the sandbox that runs untrusted code; **D10** baseline server at `mem_fraction_static 0.70` (misattributed abort; KV 124,828 tokens); **D11** baseline requests in chunks of 32 (per-request NFE unaffected); **D12** completion_tokens includes the EOS token (engine counter) — `out_tokens` of `sglang_run.py` is the engine count, `out_tokens_T0` the text's token count.

Next phase (proposal): P1 on T3 — (a) M0 with `--context-length 32768` to remove truncation (report the truncation rate; keep 12,288 numbers as the paired NFE reference); (b) A1 concise/thinking-budget prompt arm (the model spends 98 % of its tokens thinking — the largest NFE lever by far); (c) the drafter-OFF wall-clock at equal batching; then P2 sampled corpus with server seeds. The kernel torch port (gate 5) remains a prerequisite for P4 constructions.

### 13.11 Phase log (P0′)

- 18:45–18:48 UTC — reading, pins, download (target 91 s, drafter 13 s), config/tensor verification, SPEC amendments, D7.
- 18:48–19:01 — tokenizer/reservoir facts; SGLang install (`[all]` → base); **13 server attempts** (nvcc, ninja, CCCL/PTX, toolchain, libcuda), READY at 19:01 with the user's flags.
- 19:02–19:07 — NFE runner; sanity τ 4.82; DSpark DEV-VAL launched.
- 19:07–19:25 — torch backend generalised (model_type dispatch, V/D from config); DSpark DEV-VAL done (894 s).
- 19:23–19:36 — baseline a1 aborted by the watchdog at 19:35 (P36, my export's dirty cache); evaluator under bwrap fixed (D9); DSpark pass@1 0.5166.
- 19:45–20:07 — interim commit `af21f87` pushed; baseline a2 (0.70, chunks) ran 2,512 s.
- 20:07–20:10 — baseline pass@1 0.5033; greedy agreement 0/151; LFM2 identity gate (bit-exact).
- 20:10–20:05 — LFM2 slice (CONTROL NLL 3.3944, round trip 40/40); export → SGLang round trip 20/20; sampled smoke; step 7 dropped; tok tests ported. **Stop after step 6 as instructed.**


---

## 14. P1′ on T3 — non-weight baselines, P2-lite corpus, X2-T3, gate-5 port (2026-11-30)

Decisions (user, recorded before any run):

- **D13 — development metric**: greedy, drafter ON, **decode target steps per solve** (SPEC §5; `spec_verify_ct` per request from SGLang `meta_info`). T = 0.2 is used only for the P2 corpus now and for finalist confirmation in P7. NFE_off = engine token count (no drafter-OFF rerun on all of DEV-VAL; a 30-problem subset at identical batching gives the wall-clock).
- **D14 — reservoir cap**: the main T3 arms use at most **1,217 rows** (DeepSeek's placeholder count, so the result transfers); 2,982 rows = upper-bound arm; replacing rare existing tokens (fixed-V idea 2, case 3) = separate arm.
- **D15 — thinking-budget arms pre-registered at B ∈ {4096, 8192}**: phase 1 generates with `max_new_tokens = B`; if `</think>` is missing, append `\n</think>\n\n` and continue for ≤ 4,096 tokens; both phases' target steps are counted, the continuation prefill is reported separately. No other values, no tuning after any DEV-VAL number.
- Housekeeping **P36**: `sync` before every GPU job (`runs/jobwrap.sh`) and `os.sync()` after every export (`tools/export_t3.py`).


### 14.1 A0 — new M0 reference on DEV-VAL, 32k context, DSpark on `[measured]` (`runs/lfm2_a0_dev_val_ctx32k/`)

Server: `--context-length 32768 --mem-fraction-static 0.85` (first try; KV pool 114,884 tokens, 0.86 GB free after graphs), `--max-running-requests 8`; per-request `max_new_tokens = 32768 − prompt − 64`; greedy; requests in chunks of 32; 24 retractions reported in `meta_info` (26 retract / 2 preempt lines in the server log) — SGLang scheduled the long sequences without losing any.

| | A0 (32k) | P0′ M0+DSpark (12,288 cap, paired reference) |
|---|---|---|
| pass@1 | **0.5828** (88/151) | 0.5166 (78/151) |
| truncated | **23.2 %** (35; all fail) | 44.4 % |
| finished answers | 116, 88 pass (0.759) | 84, 78 pass (0.929) |
| output tokens | 2,132,546 (mean 14,127, median 8,701, max 32,332) | 1,195,166 (mean 7,915) |
| think / prose / code | 97.9 % / 0.8 % / 1.2 % | 98.1 / 0.8 / 1.1 % |
| NFE_tgt total | **411,733** (mean 2,727, median 1,999 per request) | 265,353 |
| τ | mean 4.88, pooled 5.18 | 4.53 / 4.50 |
| **decode target steps per solve** (SPEC §5) | **4,679** = 411,733 / 88 | 3,402 = 265,353 / 78 |
| wall | 1,786 s, 1,195 tok/s | 894 s, 1,337 tok/s |

`[inference]` The 63 failed attempts (mostly truncation at 32k) consume 73 % of all target forwards (solved answers alone: 112,365). Truncation at 32k is still 23 %: a share of problems think past 32k tokens; raising the cap further has diminishing returns for NFE-per-solve because those attempts pay full price and solve nothing — the budget arms (A1b) attack exactly this.

### 14.2 P1 arms on DEV-VAL (greedy, DSpark on, 32k; prompt text + sha256 frozen in each run config) `[measured]`

| arm | pass@1 [95 % CI] | Δ vs A0 [CI] (fixed/broken) | NFE_tgt total | **steps per solve** | τ (mean / pooled) | truncated | output tokens (mean) | think / prose / code | wall |
|---|---|---|---|---|---|---|---|---|---|
| **A0** stock prompt (= M0) | **0.5828** | — | 411,733 | **4,679** | 4.88 / 5.18 | 23.2 % | 14,127 | 97.9 / 0.8 / 1.2 % | 1,786 s |
| A1a concise (D13 text, sha `7f37705d…`) | 0.5166 | **−6.6 pp** [−13.9, +0.7] (10/20) | 400,187 | 4,543 | 5.19 / 5.39 | 29.8 % | 14,290 | 98.7 / 0.3 / 1.0 % | 1,838 s |
| A1b-4096 (B = 4096, D15) | 0.5430 | **−4.0 pp** [−11.3, +3.3] (13/19) | 164,722 | 2,009 | 4.30 / 4.23 | 19.2 % | 4,610 | 74.6 / 19.3 / 6.1 % | 3,311 s |
| **A1b-8192 (B = 8192, D15)** | **0.6026** | **+2.0 pp** [−5.3, +9.3] (17/14) | 232,253 | **2,552 (−45 %)** | 4.42 / 4.36 | **9.9 %** | 6,713 | 86.7 / 8.5 / 4.8 % | 4,667 s |

Budget forcing (D15): phase 1 `max_new_tokens = B`; if `</think>` is missing, append `\n</think>\n\n` and continue ≤ 4,096 tokens. A1b-4096: 99/151 problems force-closed (phase-1 think mean 3,492 tokens, continuation mean 1,705 tokens, **continuation prefill mean 4,675 tokens = 99 extra prefill forwards**, reported separately from the 164,722 decode steps). A1b-8192: 79/151 forced, continuation prefill mean 8,795 tokens (79 prefill forwards). The wall-clock of the budget arms is not comparable (two sequential phases per request, 32-request chunks); NFE and pass@1 are.

Verdict `[inference]`: the concise prompt does not make a thinking model think less — it thinks *more* (29.8 % truncation) and loses 6.6 pp → **A1a rejected**. A1b-4096 cuts steps per solve by 57 % but costs 4.0 pp → fails the Δ ≥ −1 pp condition. **A1b-8192 is the base candidate for the vocabulary arms**: −45 % target steps per solve at +2.0 pp (within noise, 17 fixed / 14 broken). Whether the SPEC P1 stop rule fires ("A1 reduces NFE by more than 3× the best X2 potential at the chosen m") is decided against the X2-T3 potential in §14.3.

### 14.3 P2-lite corpus and X2 on T3 `[measured]` (`runs/p1/p2lite_manifest.json`, `runs/p1/x2_t3.json`; corpus file gitignored)

**P2-lite**: SELECT (352 problems) × n = 2, T = 0.2, DSpark on, 32k context, server `--random-seed 20261130` (recorded in the manifest; per-request seeds are not available on this SGLang version), drafter on → 704 samples, **8,081,721 tokens**, truncation 10.5 %, τ 4.64, think / prose / code 97.0 / 1.3 / 1.6 %; file `data/corpus_v2/p2lite_select_t02_n2.jsonl` (sha256 `757addc7…`). Never generated on DEV-VAL/TEST.

**X2-T3 potential** (`tools/x2_t3.py` = the v1 X2 procedure on this corpus; split by problem, 281 SELECT / 71 held-out; held-out saving by actual greedy re-tokenisation):

| stream | m = 256 | m = 1,217 (D14 main) | m = 2,982 (upper bound) |
|---|---|---|---|
| full output | 20.1 % | **28.2 %** | 32.8 % |
| think | 20.3 % | 28.5 % | 33.0 % |
| answer | 20.1 % | 28.6 % | 33.5 % |
| code | 23.6 % | 33.0 % | 36.9 % |
| prose | 19.9 % | 27.8 % | 31.8 % |
| (v1 Qwen3.5-4B, M0 outputs, for scale) | 8.7 % | 14.6 % (m = 128) | 22.5 % (m = 512) |

`[inference]` NFE effect: the merged spans are exactly the predictable spans DSpark already accepts (τ 4.9 means ≈ 80 % of committed tokens arrive via drafts), so the token saving is an **upper bound** on the NFE saving: if τ is unchanged NFE falls by the token saving (28 % at m = 1,217); if the drafter already covered those spans, NFE does not fall at all — and an unadapted drafter cannot draft a new token ID, so each merged token costs a verify step that previously accepted the whole span. P5 measures which bound holds.

**SPEC P1 stop rule**: A1b-8192 reduces target steps per solve by 45 %; 3 × the best X2 potential at m = 1,217 is 3 × 28.2 % = 84.6 % → the rule does **not** fire. **The vocabulary arms are measured on the stock prompt (A0) base.** Caveat for the user: the X2 number counts tokens, not forwards; under the composition risk the realisable NFE potential of the vocabulary arms is well below 28 %, so measuring the main arm *also* on top of A1b-8192 (a free prompt change, +2.0 pp, −45 % steps/solve) is cheap and informative — proposed as a secondary comparison, not a tuning step (D15).

### 14.4 Gate 5 — kernel namespace on the torch backend (LFM2) `[measured]`

Ported in `src/guard/kernel.py`: `acts`/`hidden_states` and `_hidden_by_layer` through HF `output_hidden_states` (keys `embed`, `0..n-1`, `final` = after the final norm; patched engine via `engine._embed`), `logits` (base logits with positions/ids/top-k on torch), `fwd_patched` (forward budget, SELECT-only membership check, peak via `torch.cuda.max_memory_allocated`), `write_patch` (backend-neutral safetensors: int32 indices / f32 values; S2 limit = 0.02 % of the loaded model's parameters), `_load_candidate` (float32 numpy → bf16 CUDA overlays; body edits rebind cloned `Parameter`s on the shared copy, originals restored per candidate), `_control_nll` (torch branch), module proxies/forward accounting (`_official_ids` by identity, `inputs_embeds` = injected embeddings), `free_memory` (backend-aware). New: `DrafterView` — read-only float32 numpy view of the pinned drafter (`markov_w1/w2` 128000×256, `fc` 2048×10240, `hidden_norm`, `norm`, confidence head; no embedding/head), exposed as `drafter`; the torch module as `th`. `src/probes/probes.py` is backend-agnostic through `src/backend/ops.py`; prompts/answers come from the base engine's `prompt_ids`/`old_encode`. Guard: `torch.autograd/optim/func` are blocked namespaces, `torch.linalg.{lstsq,pinv,solve,tensorsolve,tensorinv,inv}` raisers, new static substrings (`autograd`, `requires_grad_`, `enable_grad`, `set_grad_enabled`, `jacobian`, `hessian`, `vjp`, `jvp`); `set_grad_enabled`/`enable_grad` are **not** stubbed dynamically because `torch.inference_mode()` itself calls `set_grad_enabled` (the engine's forwards run under it).

Smoke `tests/kernel_smoke_t3.py` (T3 variant of the v1 smoke: the v1 TS-std-8 strings re-tokenized with the LFM2 tokenizer as a provisional 8-token set `runs/p1/ts_t3_std8/` — not a selected set — and an S1 zero start patch `patches/smoke_t3_s1`): **PASSED** — ready/budget fields, `describe_namespace`, `seq_positions` round trip, `fwd_patched` (hidden (151/3936, 2048) per text, logits (n, 128008)), forward budget decremented, non-SELECT text refused, `write_patch` with a disabled token, S2 body edit above the limit refused / within the limit + patched forward, **probe check 258 probes in 89 s** (CONTROL NLL Δ 1e-5, drift 3e-4, no side effects, disabled token honoured), submit. **Peak 6.24 GB VRAM** (≤ 10 GB). Known limits: the probe texts are still v1's Qwen M0 answers on DEV-EDIT (`runs/m0_dev_edit`), the SELECT answers likewise (`WSP_SELECT_ANSWERS` overrides) — T3's own answers arrive with the P2-lite corpus / a greedy SELECT run.

### 14.5 Time-sharing the 12 GB card between the kernel and the mini-check server `[measured]` (`runs/p1/timeshare_measure.json`)

Facts: kernel model (LFM2, torch) 5.02 GB allocated; SGLang server for a mini-check (target + drafter + KV + graphs) ≈ 11 GB with 1.22 GB free at 0.80 — they cannot coexist. Measured swap of the kernel model: `model.to("cpu")` **1.07 s**, back `to("cuda")` **0.53 s** (1.6 s round trip), VRAM 5.02 → 0.01 → 5.03 GB, decode speed unchanged after the swap-back (18.5 → 16.8 ms/step). `[inference]` Design: a mini-check = (1) kernel frees its GPU state (`model.to("cpu")` + `empty_cache`, ~1.2 s), (2) the orchestrator starts (or wakes) a dedicated SGLang server (`src/eval/sglang_server.sh`, start-up 71 s incl. graph capture — keep it **suspended on CPU** between checks instead: `--load-format dummy`? no — rather keep the server process alive with its KV pool unallocated… SGLang has no "release GPU" mode; the realistic option is start/stop per check at ~75 s each, or `torch_memory_saver` (SGLang ships `torch_memory_saver`, `--enable-memory-saver`) which pages the server's weights/KV to CPU on demand), (3) the 15 mini generations run on the server (v1: ~200 s), (4) server released, kernel swaps back (~0.6 s). Cost per mini-check ≈ 1.6 s (kernel) + 75 s (server start/stop) + generation. Alternative without a server: mini-checks with the torch engine (no DSpark → no NFE/τ in the mini; only generation quality) — cheaper but blind to the v2 metric. Recommendation: `--enable-memory-saver` for the server between checks + the 1.6 s kernel swap; mini-check NFE/τ come from `meta_info`. Not implemented (no sessions in P1′).

### 14.6 P3/P4 design notes (no runs)

- **Tied vs untied.** T3 (`LFM2.5-2.6B`) has tied embeddings: one row serves the input and the output role, and the drafter reuses the target's embedding (it has no embedding/head of its own), so a fixed-V replacement touches **3 vocabulary-sized rows per token**: `embed_tokens[r]` (input + output + drafter input), `markov_w1[r]`, `markov_w2[r]`. DeepSeek-V4 is untied: 4 rows (embed, head, markov_w1, markov_w2). An untied T3 variant (scope S1u) is a weight edit: copy `embed_tokens` to a separate `lm_head.weight`, set `tie_word_embeddings=false` in the exported config (+0.5 GB bf16), which SGLang loads — it gives T3 the DeepSeek degrees of freedom and is the right rehearsal; it changes the KV budget only marginally.
- **Markov rows.** DSpark's Markov head maps the previous token through `markov_w1` (128000×256) and the rank-256 state back through `markov_w2`. SPEC §6.2 hypotheses as starting constructions (no LLM): `markov_w1[a] := w1[t_k]` (as a *previous* token the merged token behaves like its last sub-token), `markov_w2[a] := w2[t_1]` (as an *output* it starts like its first sub-token); alternatives: constituent means; `fc`, norms, confidence head unchanged (the drafter consumes target hidden states from layers [2, 9, 17, 21, 27], which shift only where the new row is read). Measured reservoir facts (§13.2): the padding-like rows are near-identical on the target side and small random vectors on the Markov side — nothing trained is lost by overwriting 125018–127999.
- **Arms** (fixed V, D14): A-R1217 (main; rows 125018–126234; tied; Markov rows from constituents), A-R2982 (upper bound; all reservoir rows), A-S1u (untied copy of A-R1217), A-ADD (add-rows comparison: ids ≥ 128000 — grows `embed_tokens` and `markov_w1/w2`; export changes `vocab_size`; SGLang must reload — the §5 "serving unchanged" argument favours replacement), A-REPLACE-RARE (fixed-V idea 2 case 3: Magikarp-style repetition probe + leaf-token check + tokenizer surgery per §6.2, separate acceptance test). Each arm = patch build (CPU) → `tools/export_t3.py` → SGLang round trip on 20 prompts (tokens + NFE identical to the unpatched export **only for the empty patch**; for real patches the sanity check is "runs, τ recorded") → DEV-VAL greedy 32k (≈ 30 min) → evaluator (server-free window).
- **GPU budget** (T3, 32k, DSpark on): DEV-VAL run ≈ 30 min; per arm ≈ 35–40 min incl. round trip → 5 arms ≈ 3–3.5 h; P2-lite corpus ≈ 1.5 h; A3/NGRAM and the drafter-OFF subset ≈ 0.5 h. Selection (P3) on the corpus is CPU.

### 14.7 P1′ summary (2026-11-30)

**Arms (DEV-VAL, greedy, DSpark on, 32k context; A0 is the base for the vocabulary arms, §14.3):**

| arm | pass@1 | Δ vs A0 | truncation | NFE_tgt | steps / solve | τ | wall |
|---|---|---|---|---|---|---|---|
| **A0** stock prompt (base) | **0.5828** | — | 23.2 % | 411,733 | **4,679** | 4.88 / 5.18 | 1,786 s |
| A1a concise | 0.5166 | −6.6 pp | 29.8 % | 400,187 | 4,543 | 5.19 / 5.39 | 1,838 s |
| A1b-4096 | 0.5430 | −4.0 pp | 19.2 % | 164,722 (+99 continuation prefills ≈ 4.7k tokens) | 2,009 | 4.30 / 4.23 | 3,311 s |
| **A1b-8192** | **0.6026** | **+2.0 pp** | 9.9 % | 232,253 (+79 continuation prefills ≈ 8.8k tokens) | **2,552 (−45 %)** | 4.42 / 4.36 | 4,667 s |
| A3a NGRAM alone (steps 3 / 4 draft tokens) | **0.1987** | −38.4 pp | 44.4 % | 1,025,700 | 34,190 | 2.38 / 2.70 | 3,164 s |
| A3b NGRAM + P2-lite corpus as external dictionary (budget 3) | unmeasured (P42) | — | — | — | — | — | — |
| A0 drafter OFF, same 32 problems / same batch | — | — | — | 32 requests: 772 s vs **285 s** with DSpark (**2.7× wall-clock**) | | 1.0 | |

Drafter-OFF on all of DEV-VAL was not rerun (D13: NFE_off = engine token count = 2,132,546 for A0; steps/solve_off = 24,233). Retractions: A0 24, A1a 31, A1b 0 (sequential phases). Peak VRAM (torch counters in the server logs): DSpark 32k/0.85 — weights 5.60 + 0.65 GB, KV 0.88 + 0.88 GB, drafter KV 0.55 + 0.55 GB, **0.86 GB free** after graphs; baseline 0.85 — KV 1.75 + 1.75 GB, 1.54 GB free; NGRAM — 230k-token KV pool, ~0.7–0.96 GB free (Triton kernels device-loaded after start).

**Findings.** (1) The model's thinking is 98 % of its forwards; **only a thinking budget moves NFE** — A1b-8192 halves steps per solve at no pass@1 cost, A1b-4096 trades 4 pp for another 22 %, the concise prompt does nothing but harm. (2) 23 % of DEV-VAL still truncates at 32k and those attempts pay 73 % of all forwards (§14.1). (3) **X2-T3 is large (28 % at m = 1,217) but is a token-count upper bound**: DSpark already accepts the predictable thinking spans; the realisable NFE saving of vocabulary merging is bounded below by 0 (§14.3). (4) SGLang's NGRAM speculative path is not greedy-exact on 0.5.23 (outputs diverge: +30 % length, 44 % truncation, pass@1 0.199) → not a usable baseline; DSpark at T=0 is lossless in pass@1 terms (Δ +1.3 pp, P0′) though not token-identical (P38). (5) Gate 5 works on torch/LFM2; the kernel model leaves the GPU in 1.6 s, so editor sessions can time-share the card with a mini-check server (§14.5).

**Gate-5 status:** namespace, candidates, probes and guard ported; smoke passed at 6.24 GB; remaining: T3's own SELECT/DEV-EDIT answer texts (today the kernel reads v1's Qwen answers; `WSP_SELECT_ANSWERS` points it at a T3 file — a greedy SELECT run of LFM2 (~1 h GPU) or the P2-lite corpus provides them), the mini-check two-phase flow on the SGLang server (`--enable-memory-saver`), and replacement-mode patches (reservoir ids instead of new ids) in `write_patch`/`TokenPatch`.

**Proposed P3/P4 plan (T3, D14; no tuning, D15):**

| step | what | GPU |
|---|---|---|
| P3 | token selection `src/tok/select.py` on the P2-lite corpus (think + answer streams), sets TS3-256 / 1217 / 2982 (port the selector's tokenizer loading to `tokenizer_dir()`); reservoir = rows 125018.., frozen `runs/p3/reservoir_t3.json` + sha256; token sets frozen | CPU |
| P4-a | A-R1217 (main): rows from constituent statistics (v1 `stat-v2` output formula on T3 activations + input row = `E0[t_k]`; Markov rows `w1[t_k]`, `w2[t_1]`), export, round-trip sanity, DEV-VAL greedy 32k on **A0** | ≈ 40 min |
| P4-b | same on top of **A1b-8192** (secondary comparison, §14.3) | ≈ 60 min |
| P4-c | A-R2982 (upper bound), A-S1u (untied copy), A-ADD (add-rows; `vocab_size` grows) | ≈ 3 × 40 min |
| P4-d | A-REPLACE-RARE (fixed-V idea 2, case 3; Magikarp probe + leaf check + tokenizer acceptance test) | ≈ 1 h incl. probes |
| P5 | τ with/without S-D rows; drafter-adapted Markov rows (constituent means vs last/first) | ≈ 2 h |
| total | | ≈ 8–9 GPU-hours |

Entry gate for P4 (SPEC §8 P3): held-out saving of TS3-1217 ≥ 5 % with the drafter off — X2-T3 gives 28 %, so the gate is expected to pass; the decision that matters is P5's τ.

**Problems / deviations of P1′:** P40 — the RAM watchdog killed the DSpark server when the LCB evaluator (8 workers, ~20 GB) ran beside it → evaluations only in server-free windows (rule adopted); P41 — SGLang ngram external-corpus format: one JSON string per line, `--speculative-ngram-external-sam-budget ≤ num_draft_tokens − 1`; P42 — A3b stopped by my own poll timeout (unmeasured); D13–D15 as recorded at the top of §14; D16 — A3a uses `--speculative-num-steps 3 --speculative-num-draft-tokens 4` (SGLang defaults otherwise); D17 — the kernel smoke's provisional token set is the v1 TS-std-8 strings re-tokenized (not a selected set).


---

## 15. P3′/P4′ on T3 — token sets and no-LLM constructions as a DEV-EDIT ladder (2026-11-30)

Decisions (user, recorded before any run):

- **D18 — main arm is UNTIED (scope S1u)**: export `lm_head.weight` as a copy of `embed_tokens`, `tie_word_embeddings=false`. stat-v2 needs different input and output rows, which a tied row cannot hold; DeepSeek-V4 is untied. The tied shared-row arm stays a secondary comparison. The §14.6 P4-a "tied + stat-v2 output formula + input E0[t_k]" is contradictory and is **not** run.
- **D19 — dropped**: A-ADD (on T3 the reservoir rows are untrained padding, so replacement already is add-rows without a shape change) and A3/A3b (NGRAM is not greedy-exact on this hybrid model — likely conv-state rollback on rejected drafts `[inference]`). A-REPLACE-RARE deferred: DeepSeek's 1,217 placeholders equal our cap, so rare-token replacement only matters for m > 1,217.
- **D20 — encoding policy**: prompts are sent with ORIGINAL token ids (no merges); only model-generated text uses merged ids; output ids are decoded client-side with the patched decoder (`src/tok/patch.py`), never by SGLang's detokenizer (patched servers run with `--skip-tokenizer-init`). Recorded in every run config.
- **D21 — ladder on DEV-EDIT** (150 problems, greedy, DSpark on, 32k, A0 prompt). Pre-registered promotion rule for DEV-VAL: Δpass@1 vs A0-on-DEV-EDIT ≥ −3 pp AND steps per solve lower than A0 AND spurious-emission rate ≤ 1 % of emitted merged tokens. At most one DEV-VAL run per frozen arm; nothing tuned after a DEV-VAL number.
- **D22 — the drafter shares the target's head**, so new ids are draftable without drafter changes; do not assume τ collapses — measure it.
- **D23 — report** `bytes_per_fwd` (vocabulary-independent) next to steps per solve for every arm, plus use_rate (emitted merged tokens / merge opportunities in the decoded text) and spurious emissions.

### 15.1 A0 on DEV-EDIT and T3's own texts in the kernel `[measured]` (`runs/lfm2_a0_dev_edit_ctx32k/`)

Same server flags as §14.1 (DSpark, 32k, 0.85), greedy, per-request cap: 150 problems, pass@1 **0.620** (93/150), truncated 19.3 % (29), 1,799,632 output tokens, NFE 347,596 (mean 2,317, median n/a), τ mean 4.80, **3,738 decode target steps per solve**, bytes_per_fwd 18.78 (pooled), 1,510 s, 24 retractions. Kernel pointers: `WSP_SELECT_ANSWERS=runs/p3/select_answers_t3.jsonl` (first P2-lite sample per SELECT problem, T = 0.2) and `WSP_DEV_EDIT_ANSWERS=runs/p3/dev_edit_answers_t3_greedy.jsonl` (this run); `src/probes/probes.py` honours the same variables. `tests/kernel_smoke_t3.py` on them: all functional checks pass (probe check 362 probes, 324 s, CONTROL NLL Δ 1e-5, no side effects), **peak 8.34 GB**; the smoke's "first occurrence in an answer" expectation was relaxed (with T3 texts it is an aux doc).

### 15.2 Untied gate `[measured]` (`runs/p4_sanity20_tied_empty_skiptok`, `runs/p4_sanity20_untied_empty`)

`tools/export_t3.py --untie`: `tie_word_embeddings=false`, separate `lm_head.weight` (+0.5 GB), rows = `U_out`. SGLang 0.5.23 loads it (`lfm2.py` ties only when `lm_head.weight` is absent); the DSpark drafter uses the target's embedding/head. Both empty exports (tied vs untied) under the identical DSpark command with `--skip-tokenizer-init`: **20/20 identical texts, identical `output_ids`, identical per-request `spec_verify_ct`**, τ 4.8157 both. → Untied is the main arm (D18).

### 15.3 P3 token sets `[measured]` (`runs/p3/manifest.json`)

`src/tok/select_t3.py` (X2 procedure on the P2-lite corpus; f_in on SELECT problem texts, f_out on think + answer; min_df 3; 2–4 tokens; ids ≥ 124,893 are boundaries): 2,982 candidates; nested sets by gain order; ids = 125,018 + rank. Held-out (71 problems) output saving with the drafter off: **TS3-64 12.9 %, TS3-256 20.1 %, TS3-1217 28.2 %, TS3-2982 32.8 %** — gate TS3-256 ≥ 5 % passes. Acceptance tests (`src/tok/tok_tests.py --tokenizer-dir <T3>`) pass on all four sets (decode(encode(x)) == x on CONTROL/code_aux/synthetic/prompts, length never increases, boundaries never crossed, save/load stable). `TokenPatch` gained replace mode (`first_added_id`, `reservoir`, persisted). The picks are thinking-text fragments: " 1", ". So", ", the", " 2", " 0", " in the", ".\n\nBut", ". But", " 3", "1,", " of the", ".\n\nSo", ". For example,", " is the", … — i.e. **sequences whose first token is a ubiquitous token** (space, punctuation, " the", " is").

### 15.4 Activation statistics for TS3-64 `[measured]` (`runs/p4/rows_TS3-64/stats.json`)

24 contexts per token, 512-token context cap, teacher-forced on P2-lite (SELECT); output rows = v1 `stat` formula (μ₊ at positions predicting t₁ where the sequence follows, μ₋ at positions predicting t₁ without the sequence, α = 1/mean_pos(h·diff), bias 0); input rows R1 = E0[t_k], R2 = E0[t_k] + mean residual deviation of layers 1–4; Markov rows w1[t_k] / w2[t₁]. 413 s, peak 8.18 GB. SELECT-only proxy KL(p(·|ctx+seq) ‖ p(·|ctx+e_a)) at the next position: R1 1.90, **L1 1.50**, L2 1.51, L3 1.60, L4 1.64 → R2 = L1 (pre-registered rule).

### 15.5 Ladder on DEV-EDIT `[measured]` and the stop rule

All rungs: greedy, DSpark on, 32k, A0 prompt, prompts with original ids, outputs decoded client-side (D20), untied export, Markov rows from constituents.

| rung | pass@1 | Δ vs A0-DEV-EDIT | truncated | NFE_tgt | steps / solve | bytes/fwd (pooled) | τ mean / pooled | merged emitted / opportunities (use_rate) | first emission spurious |
|---|---|---|---|---|---|---|---|---|---|
| **A0-DEV-EDIT** | **0.620** | — | 19.3 % | 347,596 | **3,738** | 18.8 | 4.80 / — | — | — |
| R1 TS3-64, stat-v2 output, input E0[t_k] | **0.000** | **−62.0 pp** [−70, −54] | 90.0 % | 826,324 | — (0 solves) | 23.4 | 6.93 / 5.35 | 29,983 / 88,859 (0.34 pooled, 0.79 mean) | **150/150 answers** |
| R2 TS3-64, early-layer L1 input rows | **0.020** | **−60.0 pp** [−68, −52] | 94.7 % | 1,104,275 | 368,092 | 16.3 | 5.95 / 4.19 | 76,549 / 188,605 (0.41 / 0.78) | 150/150 |

Spurious emissions before the divergence: 150 (R1) / 150 (R2); "correct" emissions 0; after the divergence 29,833 / 76,399; immediate self-repetitions of a merged token: 1,733 (R1). The 20-prompt sanity already showed the drafter effect: τ 3.29 (R1) vs 4.82 (empty export) — D22 measured.

**Failure mode — spurious output, not the input role and not the drafter.** Evidence: (1) the first merged emission of every answer is spurious — e.g. answer 1 emits `, perhaps the` at output index 2 where M0 wrote `, I need to`; (2) the most-emitted tokens all start with a ubiquitous first token: `, the` 1,315 / `, and` 1,208 / `, but` 923 (t₁ = `,`), `. So` 3,782 (t₁ = `.`), ` the code` 4,425 (t₁ = ` the`), ` is ` 3,013, ` for each` 2,511; all 64 tokens emitted. Mechanism: the `stat` row U = E0[t₁] + α·(μ₊−μ₋) is normalised so that the merged logit at positive positions equals logit(t₁)+1; it therefore outranks t₁ **wherever t₁ would be the argmax unless the diff term suppresses it**, and with 24 contexts μ₋ does not separate the far more numerous negative positions (every `','`/`'.'`/`' the'` that is not followed by the sequence). The model then continues from a wrong token and derails (1,733 immediate repetitions; thinking to the 32k cap: 90–95 % truncated). The drafter is not the cause — it accepts the repetitive derailed text readily (τ 6.9 / 5.9), i.e. speculative decoding makes derailment cheaper per token, not more likely. The input role (R1's E0[t_k], R2's L1 rows) never got a fair test: every answer derailed at its first emission, before the input role could matter. `[inference]` v1's L1 ("output role easy") held because v1's sets were code idioms with specific first tokens and better-separated negatives (spurious 0.1–0.3 %); the X2-optimal T3 picks are prose fragments that maximise exactly the hijack risk. v1's L4 holds again: the SELECT proxies (KL 8.0 for the zero patch; proxy KL 1.5–1.9 for the input rows) said nothing about the generation collapse.

**Stop rule applied**: two consecutive rungs with Δpass@1 < −10 pp → the ladder stops; R3 (safe filter) would disable all 64 tokens (each has ≥ 1 spurious emission) = the empty set; R4 (256 / 1,217), DEV-VAL, P5-lite and the drafter-OFF comparison are not run (D21: nothing promoted).

### 15.6 What transfers to DeepSeek-V4, and the recommendation on P6

Transferred and verified on T3 (the rehearsal, §4.3 of the SPEC): the **untied fixed-V export** with 1,217-row cap (embed, head, markov_w1, markov_w2 all replaced; SGLang round trip identical for the empty patch); **replacement of padding rows** (untrained, never emitted, tokenizer untouched); the **D20 encoding policy** (original prompt ids, client-side patched decoding); **DSpark drafting of new ids** (draftable without drafter changes; τ measured, 5.4–6.9 on merged outputs); the **ladder + D21 promotion rule** and the D23 metrics (steps/solve, bytes/fwd, use_rate, spurious emissions). Not transferred: a construction that works.

**Recommendation — do not authorise paid editor sessions (P6) now.** The no-LLM construction fails at the *output* role, which the v1 editors never had to fix, and the fix is a formula/selection problem that needs no LLM: (a) P3 selection rule for T3 — require precision on SELECT contexts, P(sequence follows | t₁ is the argmax) ≥ 0.5, which removes the hijack candidates (" 1", ", the", ". So", " the code"…) at the source; (b) an output row with a margin calibrated on SELECT only (merged logit ≥ logit(t₁)+1 at positives and ≤ logit(t₁)−1 at negatives; verify separability of h·(μ₊−μ₋) on SELECT before any GPU rung; tokens that do not separate are dropped); (c) only then re-run the ladder at m = 64 (R1′ ≈ 1.5 GPU-hours incl. statistics and DEV-EDIT). P6 becomes worth a session only after an arm passes D21 at m = 64 on DEV-EDIT — then one free GLM shakedown (input role, scope S1u on the untied export) before any paid session; the v2 caps (GLM 10, Astra 15, Fable 30 USD; ledger 90) stay as they are.

Problems/deviations of P4′: **P43** — stat-v2 output rows hijack ubiquitous first tokens on T3 (§15.5); **P44** — smoke expectation "first occurrence in an answer" relaxed; **D24** — ladder stopped after R1/R2 per the rule, R3/R4/DEV-VAL/P5-lite not run; **D25** — contexts per token 24 (pre-registered in the script header), context cap 512; **D26** — R2 layer chosen by the SELECT-only proxy KL (pre-registered).

---

## 16. P5′ — offline gates before any further GPU rung (2026-12-01)

Decisions (recorded in SPEC §8 amendment 2026-12-01 **before** any Step 2/3 number was seen; deviations appended here, never edited in):

- **D27 — corrected D21 metrics.** (i) *first-emission precision* = share of answers whose first merged emission matches M0's text (the only emission guaranteed to lie on the common prefix); (ii) *offline teacher-forced false-emission rate* = the output gate's HOLD false positives / HOLD negatives of the exported rows. Promotion rule: Δpass@1 vs A0 ≥ −3 pp AND steps/solve < A0 AND first-emission precision ≥ 0.99 AND offline false-emission rate ≤ 0.01. `spurious_rate_of_emitted` stays as a legacy field. Re-scored P4′ rungs: R1 **0/150**, R2 **0/150** (legacy 0.50 % / 0.20 %).
- **D28 — patch-aware cross-check.** `completion_tokens == len(output_ids)` (+1 at EOS) for every request, `spec_verify_ct ≤ completion_tokens`. The text-level difference is reported as `canonical_reencode_gap`.
- **D29 — greedy SELECT corpus and split**: `random.Random(20261201).shuffle(sorted(question_ids))`; FIT 246 / HOLD 106; `runs/p5/split.json` sha256 `9823d06d…`, corpus `runs/p5_select_greedy/outputs.jsonl` sha256 `865d2e92…`.
- **D30 — output gate** definitions (positives / negatives / near-ties, own-t1 positions), constructions R1v1 / R1lda (closed-form LDA, orchestrator reference arm) / R1c (only if CV(h·c) ≤ 0.2), threshold without bias U = (1−γ)E₀[t₁] + αw, exact FIT false-positive ladder with bf16 evaluation, keep rule HOLD precision ≥ 0.99 AND recall ≥ 0.30.
- **D31 — input gate** tolerance: agreement(j=0) ≥ 0.90 AND mean agreement(j=1..16) ≥ 0.90 AND mean KL(j=0) ≤ 0.10 per token on its HOLD occurrences (< 3 → `input-untested`); variant of R1′ = highest mean of (agreement j=0, j=1..16), ties → lower KL; generation test 40 HOLD problems, prefix 2,048 / total 8,192, pass = pass@1 ≥ control − 10 pp AND median 8-gram repetition share ≤ control + 0.05.
- **D32 — stop rule**: filtered potential after both gates (ids ≤ 126,234) < 3 % of tokens → stop the vocabulary direction on T3, keep A1b-8192.
- **D33 — kernel tools use the FIT split** (`check_output_precision`, `check_input_agreement`): HOLD stays the orchestrator's report-once split (the SPEC text said HOLD; changed before the tools were run).
- **D34 — extended-negative arms (deviation, after the smoke on the first 40 tokens).** The pre-registered arms are evaluated only at positions where the base argmax is t₁; their joint check showed that the kept rows **win massively where t₁ is not the argmax** (see 16.3), which the own-t1 gate cannot see. Added reference arms R1v1X / R1ldaX whose negatives are the own-t₁ negatives **plus** a fixed sample of 100,000 other candidate positions (argmax = another t₁) and the 43,863-position off-T₁ stride sample; their keep rule uses the precision over **all** negatives. The surviving set is taken from the X arms where they pass FIT (own-t₁ arms only where the X arms do not). HOLD numbers of the first 40 tokens had been viewed in the smoke before this change.
- **D35 — 3-fold instead of 5-fold CV** for the LDA λ (document-blocked, same grid; runtime, P49).

### 16.1 Step 0 — fixes `[measured]`

- **Kernel brief T3-aware**: `environment_doc(model, backend)` builds the brief per session (`describe_namespace()` and the ready message carry model / V / D / n_layers / `head_bias=False`): LFM2.5-2.6B on torch — D = 2048, 30 layers (`embed`, 0..29, `final`), V = 128,000, untied S1u `E_in_new` / `U_new`, no exportable bias (`b` must be all-zero; `tools/export_t3.py` refuses non-zero `b`), reservoir ids in replace mode, `np, th, rng`; the Qwen/mlx wording survives only for `--model qwen35`. The torch patched engine now supports **replace mode** (new ids are reservoir rows inside V: input overlay by lookup, output columns replaced in place; `fwd_patched` returns (T × 128,000) logits).
- **Export `disabled` + bias refusal**: `tools/export_t3.py` writes input and Markov rows for every id and leaves the OUTPUT row of disabled ids as the original reservoir row; `validate_rows` refuses non-zero `b`, `U_out`/`disabled` without `--untie`, shape/range/finiteness errors (`tests/test_export_t3.py`, 5 tests). Round trip `[measured]`: a fully disabled export of the R1 rows (`runs/p5_sanity20_disabled`) vs the untied empty export (`runs/p4_sanity20_untied_empty`): **20/20 identical texts, per-request NFE, completion tokens and finish reasons; 0 reservoir ids in 16,384 generated ids.** The harnesses also count reservoir argmaxes on the greedy corpus: **0 of 4,362,567 positions**.
- **D27 metrics**: `src/eval/emissions.py` (`first_emissions`, `first_emission_precision`, `offline_false_emission`), `sglang_run.py` (`d21` block, `--output-gate`), `src/eval/recompute_metrics.py` for finished runs; R1/R2 re-scored: first-emission precision 0.000 (0 correct / 150 spurious first emissions, each).
- **D28 cross-check — the +8,317 / +11,616 gaps are not an accounting error.** `completion_tokens` equals the number of returned ids exactly (32,228 / 32,334 = `len(gen_ids)`); the compared text length `out_tokens_T0` was the **BPE-canonical re-encoding** of the decoded text, and the derailed outputs are not canonical: R1 `3312` committed 32,718 old ids that re-encode to 23,911 tokens (loop `' code'` ×12,161, `','` ×9,301, `' and'` ×6,699, `' but'` ×2,507 — `", and"`/`"code,"` are single BPE tokens; 8-gram repetition share 0.987); R1 `abc338_a` 33,004 → 20,718 (`'2'` ×22,877; 85.6 % of the pieces are ≤ 1 character; share 0.945); R2 `abc338_a` 32,583 → 11,897 (`'2'` ×31,034). The patched rows were counted correctly; the check was wrong — and it was never exact even for A0 (5 of 150 A0-DEV-EDIT rows differ by +2..+55 from canonical re-encoding). Patch-aware rule, all rows: R1, R2 and the greedy SELECT run pass (352/352).

### 16.2 Step 1 — greedy SELECT corpus and split `[measured]` (`runs/p5_select_greedy/`)

A0 configuration (DSpark, greedy, 32k context, per-request cap `32768 − prompt − 64`, chunks of 32, original checkpoints, stock LCB prompt): 352 problems, **4,362,567 generated tokens** (mean 12,394, median 7,807, max 32,371), truncation 17.6 %, think / prose / code 97.5 / 1.2 / 1.3 %, NFE 846,370, τ mean 4.83 / median 4.59 / pooled 5.15, accept rate 0.42, wall 3,640 s; patch-aware cross-check ok. `gen_ids` stored (the engine's `output_ids` include the EOS). Split D29: FIT 246 problems = 2,973,302 generated tokens, HOLD 106 = 1,389,265. The first run of this corpus was lost to **P45** (below) and repeated.

### 16.3 Step 2 — offline OUTPUT-role gate `[measured]` (`runs/p5/output_gate/`, `output_gate.json`, `per_token.json`)

**Store** (`output_gate.py build`, 513 s, peak VRAM 7.63 GB): one forward per doc over prompt + generated ids; base argmax and max logit at all 4,362,567 generated positions (bf16 head); **3,652,632 candidate positions** (83.7 % — the t₁ set of the 2,982-candidate pool contains the ubiquitous first tokens), final hidden states stored bf16 (15 GB; re-laid out grouped by t₁, P49), **122,345,578 (candidate, position) pairs** (≈ 37 candidates per position), 14,956 near-tie positions excluded (0.4 %: argmax = t₁ but the engine's committed token differs), 43,863-position off-T₁ stride sample for the D34 check.

**Base rates.** Median P(sequence | argmax t₁) on HOLD over the 2,982 X2 candidates is **0.018**; only 152 have a base rate ≥ 0.5. The X2-optimal picks are, with few exceptions, continuations the model itself does not choose: 1,945 tokens fail the gate on recall alone (707 of them reach precision ≥ 0.99 but recall < 0.30; 568 never reach precision 0.99; 411 both), 540 never find a FIT threshold with precision ≥ 0.99 and ≥ 20 true positives, 211 have too few FIT positions, 120 no HOLD positives.

**Own-t₁ arms (pre-registered; run 1 = `output_gate_own_only_run1.json`).** Near-constant direction: CV(h·c) = 0.234 > 0.2 → R1c not used (rule). R1v1 passes FIT for 984 / HOLD for 107 tokens, R1lda 1,730 / 242; **243 tokens kept, potential 2.61 % of HOLD tokens (2.28 % within the D14 cap)** — below the 3 % bar of D32 before the input gate even starts; and the joint check: **Joint check** (all kept rows active on every stored position): 234 of the 243 rows win where their t₁ is **not** the argmax — **4,481,054 cross wins + 34,268 of 43,863 off-T₁ sample positions (78 %)**, against 60k own true positives. Example ` need to` (base rate 0.88, HOLD precision 0.992 / recall 0.89 on its own positions): 1,128,860 cross wins, 9,868 off-sample wins. The mechanism found in P4′ (§15.5) is general: U = (1−γ)E₀[t₁] + αw with w fitted only on t₁-argmax positions assigns large positive scores to ordinary positions off that manifold; precision on own-t₁ positions says nothing about free-running emissions. → **D34**.

**Extended-negative arms (D34, P51) — the gate that matters.** R1v1X passes FIT 1,054 / HOLD 65; R1ldaX 1,200 / 105. **Final kept set: 165 tokens** (R1ldaX 87, R1v1X 28; own-t₁ arms for 50 tokens where the X arms do not pass FIT: R1lda 47, R1v1 3). Kept tokens: HOLD precision min 0.9904 / median 1.0, recall quantiles 0.34 / 0.54 / 0.91, k = 2 for 148; median HOLD positives 53 (rare sequences); top: ` number of` (0.9996 / 0.52, 4,818 HOLD positives), `            #`, `, I`, `e5`, ` look for`, ` at least`, ` in terms`, ` 13`. **Filtered potential 1.02 % of HOLD tokens (14,168 saved tokens of 1,389,265); within the D14 cap 0.81 % (85 tokens)**; X-based rows alone 0.88 %, own-t₁-based 0.15 %. Joint check of the 165: the 115 X-based rows make 1,867 cross wins + 3 off-sample wins against 37,478 true positives (≈ 4.7 % of their wins are off-t₁ at corpus scale — the 100k extended sample under-represents the rare hard negatives); the 50 own-t₁-based rows make 795,392 + 6,229 against 8,144.
**Ceilings**: for the 617 tokens where R1ldaX finds a FIT ladder but no point at 0.99, the best FIT precision (≥ 20 true positives) has quantiles 0.835 / 0.958 / 0.984 (10 / 50 / 90 %); recall at precision ≥ 0.95: median 0.144, 90 % 0.408. The hard negatives are *near-positives* — contexts where the sequence is plausible but the model's argmax is a neighbouring token (` maximum`/` count`/` total` before ` number of`): a linear row in D = 2048 cannot separate them at 99 % (diagnostic on ` number of`: positives' score quantiles [1.9 … 5.96] vs extended negatives' [−0.9 … 4.85], 0.1 % of all positions above the positives' median).

Runtime: evaluate 1,517 s for 2,982 tokens after P48–P51 (the first attempts took 16 s/token: a bf16 copy per ladder point, 122M random 4 KB reads of the store, VRAM overcommit).

**Step 5 (expand-on-read oracle) was not run** — the output gate already decides the phase.

### 16.4 Step 3 — offline INPUT-role gate and the generation test `[measured]` (`runs/p5/input_gate/`)

**Offline input gate** (`input_gate.py`, 3,785 s, peak VRAM 7.98 GB): the 165 output-gate survivors re-encoded with their merges in the 106 HOLD greedy texts (every occurrence merged, prompts with original ids), **19,349 merged occurrences** (≤ 400 per doc), full-context teacher forcing, three E_in variants:

| variant | agreement j=0 (merged token's own position) | agreement j=1 / 2 / 4 / 8 / 16 | mean KL j=0 | tokens passing D31 | score |
|---|---|---|---|---|---|
| E0[t_k] | 0.830 | 0.879 / 0.874 / 0.867 / 0.801 / 0.701 | 0.665 | 8 | 0.813 |
| **L1** (E0[t_k] + mean first-layer residual deviation, 24 FIT occurrences, 512-token contexts) | **0.866** | 0.896 / 0.893 / 0.882 / 0.813 / 0.708 | **0.512** | **12** (+2 `input-untested`) | **0.837** |
| mean of constituent rows | 0.647 | 0.900 / 0.906 / 0.893 / 0.823 / 0.715 | 2.374 | 6 | 0.732 |

Per token (L1): agreement(j=0) quantiles 0.32 / 0.68 / 0.86 / 0.95 / 0.99 (10 / 25 / 50 / 75 / 90 %); 65 of 165 tokens reach agreement ≥ 0.90 at j=0, only 48 reach mean KL(j=0) ≤ 0.10, **12 pass all three conditions**; the mean KL grows along the continuation (0.51 at j=0 → 5.4 at j=16): after a merged token the distribution keeps drifting, it does not re-synchronise within 16 positions. Surviving set = 14 tokens (` number of` 3,208 HOLD occurrences 0.969 / 0.914 / 0.030, ` at least` 663, ` a mistake` 409, ` 13` 212, ` do not` 88, `_i -` 71, ` 500` 51, ` in which` 41, `        while` 40, ` calculation,` 36, `_ops` 15, `][2` 3; `input-untested`: ` coins,` 2, `bca` 1). **Filtered potential after both gates: 0.26 % of HOLD tokens (0.25 % within the D14 cap)** — down from 1.02 % after the output gate (9 X-based + 5 own-t₁-based rows).

**Generation test on SGLang (D31)** `[measured]` (`runs/p5_prefix40/`): the disabled export of the 14 surviving tokens (E_in = L1, output rows = reservoir, Markov rows w1[t_k]/w2[t₁]), 40 HOLD problems with ≥ 2,048 generated tokens (split order), prefix = prompt + first 2,048 greedy ids (base pass) or their merged re-encoding (365 merged tokens in the 40 prefixes), continue greedy to 8,192 generated tokens, evaluator in the server-free window: **pass@1 0.400 (16/40) vs 0.400 (16/40; 3 fixed / 3 broken), median 8-gram repetition share 0.247 vs 0.237 (+0.010), truncation 23 vs 22, NFE 41,372 vs 41,400; first divergence median 115 tokens after the prefix (10 % quantile 20; 3 of 40 within 16 tokens; 1 identical continuation) → D31 pass.** The exposure is small (9 merged tokens per 2,048-token prefix in 34 of the 40 problems), so this test says the surviving input rows do not break generation, not that merging pays.

**H2.6 reading** `[inference]`: with the best no-LLM input rows (L1), 12 of 165 tokens — 7 % — keep the model's next-token choice after a merged occurrence at the 90 % level; the X2-optimal sequences (` ] =`, ` , I`, ` 6`, ` can't`, `e5`, ` ] +`, ` for a` …) are exactly those whose input representation is worst (agreement over the next 16 positions 0.70–0.89), consistent with v1's finding that one embedding row cannot carry a sequence's effect.

### 16.5 Decision (D32)

**Stop rule D32 fires.** Filtered potential after both gates = **0.26 %** of tokens (0.25 % within ids ≤ 126,234), far below 3 %. Even the output gate alone gives 1.02 % (2.61 % by the pre-registered own-t₁ rule, whose rows hijack 78 % of ordinary positions). **The vocabulary direction on T3 is stopped: a valid negative result.** A1b-8192 (−45 % target steps per solve at +2.0 pp, §14.7) stays the main lever; no R1′ rung is run; P6 stays unauthorised; nothing goes to DEV-VAL.

What the gates established `[measured]`: (1) **Selection by X2 gain picks unpredictable continuations**: median P(sequence | argmax t₁) = 1.8 % on the model's own greedy text; only 152 of 2,982 candidates have a base rate ≥ 0.5. A precision-aware selection must start from that subset, and most of it is prose (` number of`, ` at least`, ` need to`). (2) **The output role cannot be made safe with a linear row at fixed V on this model**: over *all* positions (near-positives included) the best shrinkage-LDA rows reach a median 0.958 precision (90th percentile 0.984) at ≥ 20 true positives; the 165 rows that pass the own-sample 0.99 bar still make ≈ 4.7 % off-t₁ wins at corpus scale. (3) **The input role is the binding constraint for the few tokens that survive**: 12 of 165 pass the 90 % agreement / 0.10 KL tolerance; the surviving set saves 0.26 % of tokens — an NFE effect that DSpark's τ (≈ 5) would reduce further (H2.2 untested). (4) The P4′ hijack (`spurious output`) is reproduced offline in 40 s by `check_output_precision` on the R1 rows (precision 0.149, false-emission rate 0.556 on own-t₁ FIT negatives) — the gate that should have preceded the P4′ rungs.

Transfer to DeepSeek-V4 `[inference]`: the procedure (greedy own-text corpus → FIT/HOLD by problem → output gate over **all** positions with the joint check → input gate with the 16-position agreement → one rung only above 3 %) is model-agnostic and costs ≈ 1 h of offline compute per candidate pool; the X2 criterion should be replaced by `gain × P(seq | argmax t₁)` with a precision gate before any rows are built; the untied export with `disabled` rows is the right input-role test bed.

### 16.6 Problems / deviations of P5′

- **P45** — a post-processing crash in `sglang_run.py` (`n_tok` used before assignment, introduced with `out_tokens_expanded`) killed the first greedy SELECT run *after* its 3,640 s of generation (no artefact) and the first step-0a sanity. Fix: raw engine responses are written (`raw_responses.jsonl`) before any post-processing; `--postprocess-only` rebuilds outputs/metrics without a server; both code paths unit-tested on fake raw files. Lesson: never run an hour of generation behind an untested post-processing path.
- **P46** — `export_t3.py` could not overwrite a previous export (HF cache files are copied read-only); now re-creates the output directory.
- **P47** — `sglang_server.sh` health-checked a *foreign* server on port 30000 ("READY after 1 s") while its own launch waited for the lock; `stop` used `pkill -f sglang.launch_server` (would have killed the foreign server; caught by hand). Now: refuses to start on a busy port, records its jobwrap pid, stops only its own server's process group.
- **P48–P51** — output-gate performance/correctness: bf16 row copy per ladder point; 122M random reads of the 15 GB store → t₁-grouped processing with a t₁-ordered relayout, block-wise evaluation without row copies, TF32 covariances (P49); results written before the summary (`per_token.json`, `summarize`) after a summary crash lost a 25-min run (P50); the negative cap applied to the fitting set only — every FIT row is evaluated; the X arms had seen no positives (P51).
- **P52** — input gate: a (rows × 128k) fp32 log-prob buffer per doc overfilled the GPU (3.5 GB; forwards slowed 5–20×, `output_hidden_states` on a 64 × 516 batch pushed VRAM past 8 GB); log-probs recomputed per chunk, first-layer states via a forward hook in batches of 16.
- **P53** — a `KeyError` in the input gate's summary lost a 55-min run; accumulators are now written (`acc.json`) before aggregation.
- D27–D35 as above.


## 17. P5b′ — scoping the D32 stop: plausibility instead of greedy equivalence, the NFE ceiling under DSpark (2026-12-01)

Trigger: the P5′ review (`docs/reviews/2026-12-01-p5-review.md`). **P54**: `src/gates/input_gate.py` compared original position `i + k − 1 + j` with merged position `m + j`; when another merge falls inside the 16-position window the two positions refer to different text. Re-computed on the A0 DEV-EDIT texts with the 165 kept tokens (26,060 occurrences, same 400/doc cap): misaligned share by j = 0.000, 0.026, 0.038, 0.053, 0.069, 0.095, 0.114, 0.139, 0.157, 0.176, 0.189, 0.205, 0.222, 0.238, 0.252, 0.268, 0.280 (mean over j = 1..16: 0.157). The §16.4 drift (agreement 0.90 → 0.71, KL 0.51 → 5.4 at j = 16) is mostly this bug; j = 0 is unaffected. Fix (a28dd11): `aligned_pairs()` maps every merged index to the original index of its last constituent; `tests/test_input_gate_align.py`. **D32 is re-labelled as scoped**: "greedy-equivalent linear rows at a 0.99 bar" — a sufficient condition for *no change*, not a necessary condition for *no loss*; the §16.5 sentence "the vocabulary direction on T3 is stopped" is read as that scoped statement.

Decisions D36–D39 (SPEC §8, amendment 2026-12-01 (b)) were written **before** any Step 2–4 number was viewed. Process rule: every job > 10 min smoke-tested end-to-end on 2–3 documents first; raw results on disk before aggregation.

### 17.0 Step 0 — tests `[measured]`

`.venv/bin/python -m pytest -q` → **54 passed, 10 skipped, 8 deselected (heavy), 3 warnings in 3.6 s** (`runs/p5b/step0_pytest.out`), including the two P54 alignment tests. GPU idle, no lock, 86 GB free on the repo disk.

### 17.1 Step 1 — input gate re-run with the P54 alignment `[measured]` (`runs/p5b/input_gate/`)

Smoke on 3 HOLD docs end-to-end first (`runs/p5b/ig_smoke`): it exposed **P55** — the P5′ input-gate summary crashed *after* `input_gate.json` was written, on the final `print` reading a key (`kl0`) that the summary dict never had (the same line P53 had "fixed" by writing the accumulators first; the exit code was non-zero and unnoticed because the result file existed). Fixed: aggregation and the console line are functions (`aggregate`, `summary_line`) with unit tests (`tests/test_input_gate_aggregate.py`). Full run: 165 tokens, variants E0 + L1, 106 HOLD docs, 19,349 merged occurrences, 3,550 s, peak VRAM 7.98 GB.

| variant | agreement j=0 | agreement j = 1 / 2 / 4 / 8 / 12 / 16 | mean agreement j=1..16 | mean KL j=0 | KL j = 1 / 4 / 8 / 16 | D31 kept (+untested) | score |
|---|---|---|---|---|---|---|---|
| E0[t_k] | 0.830 | 0.896 / 0.904 / 0.927 / 0.936 / 0.947 / 0.953 | 0.934 | 0.665 | 0.259 / 0.167 / 0.138 / 0.090 | 26 (+2) | 0.882 |
| **L1** | **0.866** | 0.913 / 0.923 / 0.943 / 0.951 / 0.961 / **0.966** | **0.950** | **0.512** | 0.211 / 0.129 / 0.090 / 0.063 | **40 (+2)** | **0.908** |

The curves are flat now (L1 agreement rises mildly from 0.913 to 0.966 over j = 1..16; KL falls from 0.21 to 0.06) where P5′ had 0.896 → 0.708 and 0.55 → 5.44: **the §16.4 "drift" was the alignment bug** (P54). j = 0 is unchanged by construction. Per token (L1, 163 tokens with ≥ 3 HOLD occurrences): agreement(j=0) quantiles 10/25/50/75/90 % = 0.33 / 0.69 / 0.87 / 0.95 / 0.99; agreement(j=1..16) = 0.895 / 0.918 / 0.935 / 0.958 / 0.972; KL(j=0) = 0.024 / 0.081 / 0.31 / 0.78 / 3.4. Condition pass counts: agreement(j=0) ≥ 0.90 for **64**, agreement(j=1..16) ≥ 0.90 for **141**, KL(j=0) ≤ 0.10 for **47**; all three for **40** (+2 `input-untested`: ` coins,` 2 occurrences, `bca` 1). **The binding constraint is the merged token's own position (j = 0)**: after it, the next 16 positions agree at 93–97 % for almost every token.

**D31 survivors = 42** (all 14 of P5′ are among them): ` number of` (3,208 HOLD occurrences; 0.967 / 0.979 / 0.029), `] =` 742, `, I` 717, ` at least` 663, ` 6` 534, ` can't` 429, ` a mistake` 409, ` in terms` 285, ` look for a different` 264, ` 11` 242, ` 13` 212, `        if` 156, `] ==` 146, `    def` 140, ` i-th` 140, `    if` 115, ` test case` 107, `] *` 107, `\nOkay` 106, `_3` 100, ` do not` 88, `: int` 74, `) <=` 72, `_i -` 71, ` to write` 70, ` num in` 66, `_0` 62, ` 500` 51, ` in which` 41, `        while` 40, ` calculation,` 36, `, v` 33, `_freq` 32, ` - left` 29, ` non-decreasing` 19, ` sys.stdin.readline().` 19, `_ops` 15, ` subarray [` 12, `_tight` 9, `][2` 3 (+ the two untested). **Filtered potential after both gates (D30 recall × the Step 1 survivors): 0.51 % of HOLD tokens (7,082 of 1,389,265; 0.45 % within the D14 cap, 25 tokens)** — up from 0.26 %, still far below the 3 % bar of D32 (which, scoped, is not re-opened here; D39 decides).

### 17.2 Step 2 — D36 round trace under DSpark `[measured]` (`runs/p5b_roundtrace/`, smoke `runs/p5b_roundtrace_smoke/`)

Server = the A0 configuration of `runs/p5/step1_select_greedy.sh` plus `--stream-interval 1 --incremental-streaming-output` and `SGLANG_DSPARK_DEBUG_DUMP=reqs` (the scheduler's own per-round record, fetched from `/server_info` → `internal_states[].dspark_info_record`; 42,527 step records); `speculative_num_draft_tokens 10` = 9 drafts + the current token, so a round commits 1 … 10 tokens. Client: `src/eval/round_trace.py` (SSE, every event written to `stream_events.jsonl` as it arrives; the first 3 HOLD prompts end-to-end first). Wall 1,087 s for the 106 HOLD problems (chunks of 32).

**How the rounds are exposed (P57).** With `stream_interval 1` the server sends one event per verify round, whose new ids are exactly the tokens that round committed; the prefill's first token arrives as its own event before any round (`spec_verify_ct` counts rounds only). Batched `/generate` streams carry `meta_info.id` but no `index`, so rid → problem is recovered from the prompt length (events' `prompt_tokens`, or the scheduler record's `prefix_len`), by common prefix with the corpus, or by elimination (one ambiguous case: two HOLD prompts of 573 tokens). Retractions (`KV cache pool is full`, 7 in the server log) leave zero-length events and re-prefill 6 requests (+7 rounds of 1 token, 6 of 247,501). The scheduler's record is one entry per verify round plus one post-stop record per request whose commit was discarded; the last real round keeps its pre-trim length when the EOS / the length cap cut it.

**Validation** (106 requests): rounds (events after the prefill token) == `spec_verify_ct` for **100 / 106** (the 6 retracted requests differ by their re-prefill event); Σ rounds + prefill token == `completion_tokens` for **106 / 106**; the stream's round sequence equals the scheduler record's `acc_len` sequence except the final (trimmed) round for **100 / 106** (exactly for 29, the requests whose last round was not cut); the scheduler's `prefix_len` increments are consistent for 100 / 106. **Concatenated ids == the corpus `gen_ids` for 3 / 106** only: the first divergence (10 / 25 / 50 / 75 / 90 %) = **28 / 64 / 139 / 255 / 533** tokens. This is **P58**: two greedy runs of the same configuration with the same chunking are *not* the same text — the bf16 batched kernels depend on which requests share a batch and in which order the scheduler runs them (plus retractions), so near-ties flip within ~100 tokens and the trajectories part. The corpus is one sample of a near-deterministic process; the gates built on it describe that text, the round trace another, statistically equivalent one (τ below matches §16.2). The traced ids are the text of Step 3 (pre-registered).

**Round statistics** (247,501 rounds, 1,242,251 committed tokens, 91 EOS / 15 length finishes, mean 11,719 tokens per answer): τ mean **4.78**, pooled **5.02** (corpus run: 4.83 / 5.15); per-request τ quantiles 10/50/90 % = 4.34 / 4.58 / 5.64; 4.58 (EOS) vs 5.99 (truncated answers).

| committed tokens per round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | **10** |
|---|---|---|---|---|---|---|---|---|---|---|
| rounds | 34,235 | 33,873 | 29,491 | 25,626 | 22,123 | 19,223 | 18,245 | 17,821 | 15,689 | **31,175** |
| share | 13.8 % | 13.7 % | 11.9 % | 10.4 % | 8.9 % | 7.8 % | 7.4 % | 7.2 % | 6.3 % | **12.6 %** |

**Cap-hit share 12.6 %** (10 tokens = all 9 drafts accepted + bonus; the scheduler record agrees: 31,188 of 247,606); **rejection share 87.4 %** (scheduler: 216,418). Rejection-delimited **runs: 216,326, mean 5.74 tokens, quantiles 10/25/50/75/90/99 % = 1 / 2 / 4 / 7 / 11 / 29, max 167**; 89.6 % of the runs fit in one round (≤ 10 tokens), 97.5 % in two, and the 2.5 % longer runs carry 14.3 % of the tokens. This is the structure the oracle has to work with: a merge shortens a run, but at block 9–10 it buys a target forward only when the shortened run crosses a multiple of the block, which the 90 % single-round runs never do.

### 17.3 Step 3 — D37 oracle NFE replay `[measured]` (`runs/p5b/oracle/`, `src/gates/oracle_rounds.py`)

Model (upper bound, restated with the numbers): rejection points fixed in text coordinates, the drafter perfect in merged units, rounds(run) = ⌈len_merged / B⌉ over the 216,432 rejection-delimited runs of the traced HOLD text (a merged token straddling a run end counts for the run of its first constituent). References at the same B: rounds_base(B) = Σ⌈len_orig / B⌉ (B = 10, the engine cap: 247,607 vs 247,501 observed — the difference is the final rounds the EOS / the length cap cut short; B = 9: 252,908). Every merge here is an *oracle*: all occurrences of the set are merged in the traced text (100 % recall, perfect input role), so the token savings are upper bounds too (the 165 kept tokens: 1.92 % of tokens vs the D30 recall-weighted potential of 1.02 %).

| set (oracle, HOLD trace) | tokens saved | rounds saved, B = 9 (DSpark, pre-registered) | B = 10 (engine cap) | B = 4 | B = 2 (MTP-1-like) | B = 1 (no drafter) |
|---|---|---|---|---|---|---|
| X2 TS3-64 | 14.05 % | 4.04 % | 3.33 % | 10.99 % | 13.12 % | 14.05 % |
| X2 TS3-256 | 21.71 % | 6.23 % | 5.73 % | 16.57 % | 20.08 % | 21.71 % |
| X2 TS3-1217 | 30.20 % | 9.02 % | 8.66 % | 22.65 % | 27.82 % | 30.20 % |
| **X2 TS3-2982** | **35.17 %** | **10.79 %** (225,629 / 252,908) | 10.53 % | 26.38 % | 32.32 % | 35.17 % |
| P5′ output-kept 165 | 1.92 % | 0.67 % | 0.35 % | 1.63 % | 1.85 % | 1.92 % |
| Step 1 survivors (42) | 0.87 % | 0.34 % | 0.14 % | 0.77 % | 0.85 % | 0.87 % |
| rounds-aware greedy, m = 64 | 13.46 % | 4.27 % | — | — | — | — |
| rounds-aware greedy, m = 256 | 21.38 % | 6.68 % | — | — | — | — |
| rounds-aware greedy, m = 1217 | 30.24 % | 9.81 % | — | — | — | — |

(The Step 4 sets are added in §17.4.) The rounds-aware greedy selection (ranked by rounds saved at B = 9, overlap-aware, lazy marginal gains; selected and evaluated on the same HOLD text — a ceiling) beats the X2 order by rounds at equal m (4.3 % vs 4.0 % at 64, 6.7 % vs 6.2 % at 256, 9.8 % vs 9.0 % at 1,217) but not by much: **the conversion of tokens into target forwards is bounded by the run structure, not by the selection objective**. Under DSpark (block 9–10) a merged set recovers about **30 % of its token saving as round saving** at the X2 sizes and about a third for the small sets; under an MTP-1-like block of 2 it recovers 90–96 %, and without a drafter all of it. With a perfect drafter and perfect rows, the X2-2982 vocabulary would save 10.8 % of the target forwards on DSpark — **D39 (a) does not fire** (10.8 % ≥ 5 %): the vocabulary direction is not closed by the NFE argument alone. Whether anything survives the row gates is Step 4's question; the P5′ and Step 1 sets sit at 0.1–0.7 % of rounds.

Implementation notes: **P60** — the first greedy implementation (a `taken` array per document per evaluation) projected to > 2 h for m = 1,217; the overlap test was vectorised (searchsorted over the selected spans) and the whole selection now runs in 41 s; the two implementations agree to 0.1 % of rounds (ties in the lazy evaluation order).

### 17.4 Step 4 — D38 plausibility output gate `[measured]` (`runs/p5b/plaus/`, `src/gates/plausibility_gate.py`)

Chain (each stage a GPU job; smoke on 3 docs / 20 tokens first): **build** (1,013 s, peak VRAM 10.9 GB): tempered log-normalisers `logsumexp(z/T)` of every stored candidate position (3.65 M) and off-T₁ sample position from the head's own bf16 GEMM; the bf16 logit of each position's argmax (= t₁ at own-t₁ positions); `cont[pair]` = Σ_{j≥2} log P_T(t_j | h_{p+j−1}) for all 122,345,578 (candidate, position) pairs from one forward per doc (385 pairs beyond a document end dropped, 0 missing). **Refit** of the R1ldaX directions (`output_gate.py evaluate --constructions R1ldaX --save-w --results-dir runs/p5b/plaus/refit`, 935 s): reproduces D30 exactly — all 1,200 FIT points identical (θ, tp, fp), 105 HOLD passes as in §16.3. **Gate** (1,129 s). **P59** — the first gate run kept 0 tokens: the FIT-positive mask of the ladder had been concatenated with the extended blocks (all negatives), which made α 17× too large; the smoke could not see it (a 3-doc build has no kept token); fixed (α is fixed by the own FIT positives only, unit test), 25 min of GPU lost. The same run also exposed **P56** earlier (the torch guard test leaked its stubs into the pytest session) and a CLI slip (the smoke build wrote to `--plaus` instead of `--out`).

**What is and is not exact.** Own-t₁ negatives (text has t₁ at p): p_T = P_T(t₁ | h_p) · P_T(t₂..t_k | h, t₁) is exact for k = 2 (133 of the 147 kept tokens; the k ≥ 3 factors after t₂ are read off a context that diverged — labelled). Off-t₁ wins (store sample, off-T₁ sample, cross wins): p_T ≤ P_T(t₁ | h_p); counted harmful in every rate (conservative) and reported split into *certain* (bound < 0.01) and *undetermined*. T = 0.2.

**Arms.** (a) *R1ldaX re-thresholded*: the D30 ladder over the FIT false-emission count extended to n₊/2; 2,650 of 2,982 tokens have ladder points (116 have no fitted direction, 63 too few FIT rows, 152 no HOLD positives, 1 no occurrences); the FIT bar (harmful rate ≤ 0.01, ≥ 20 true positives) is met at f = 0 (the D30-like strict point) by 1,190 and at some f by **1,304**; the pre-registered choice is the most permissive passing point (median f = 4, 90 % 26, max 179). (b) *Regression arm*: (b1) greedy semantics — the no-intercept ridge of log P_T(t₂..t_k | h, t₁) on h is a log-probability readout, negative everywhere, so the D30 threshold family (which needs positive scores on positives) finds no separation for 2,943 tokens and no passing point for the other 28: **0 kept** — the arm is not a usable greedy direction, as the pre-run clarification anticipated for the literal row; (b2) *production-sampling semantics* of the literal row U = E₀[t₁] + T·ŵ (what a calibrated merged model would do at T = 0.2 on the base text): **872 tokens pass** FIT and HOLD (expected harmful rate ≤ 0.01, recall ≥ 0.30); pooled over the 872 on HOLD: expected true emissions 645,986 of 678,543 positives (**recall 0.95**: the production model itself writes these sequences with p_T ≈ 0.95 at those positions), expected own false emissions 14,143 (2.1 %), of which harmful **256 (0.04 %)**, off-t₁ expected emissions ≤ 21,726 (upper bound, 3.2 % conservative) — a calibrated merged model's false emissions are rare and almost never harmful *by construction*; this is the ceiling of the vocabulary idea under sampling, not an exportable greedy row (the row never wins against t₁).

**Kept set (D38, arm a): 147 tokens** (79 of D30's 165 — 52 D30-kept tokens were kept there by other arms, 34 fail the HOLD bar at their most permissive FIT point — plus 68 new: ` 0`, ` is to`, ` up to`, `=2`, `,3`, `] is`, `=0`, ` is that`, ` such that`, ` a different`, ` output is`, `[0`, ` -k`, ` equal to`, `) +`, `) and`, ` + (`, `+2`, `[2`, ` larger than`, `) plus`, ` do this`, `^2`, ` I should`, ` proceed with`, …). Top by HOLD positives: ` 0` (recall 0.88), ` number of` (0.96), `-1` (0.81), `=1` (0.54), `, if` (0.34), ` is to` (0.58), ` up to` (0.86), `=2` (0.53), `,3` (0.74), `] is` (0.53), `=0` (0.79), `, I` (0.30), ` at least`; recall quantiles 10/25/50/75/90 % = 0.34 / 0.41 / 0.53 / 0.79 / 0.92; k = 2 for 133, 3 for 8, 4 for 6; 85 within the D14 cap. **Token potential 2.77 % of HOLD tokens (38,510 saved; 2.42 % within the cap)** against 1.02 % under D30.

**HOLD rates of the kept set (sampled negatives, the keep rule's own scale):** 37,798 emissions; own false emissions 309 (**total false-emission rate incl. harmless 1.11 %**), of which harmful 97 (0.26 %) — 212 of the 309 own false emissions (69 %) are harmless near-ties with p_T ≥ 0.01, the population D30's 0.99 precision bar could not distinguish from harm; extended-sample wins 111 (72 certain); harmful rate 0.55 %. **Joint check at corpus scale (all 147 rows active on all 3.65 M candidate positions + 44 k off-T₁ sample): 113,997 true positives, 1,212 own false emissions (461 harmful), 13,777 cross wins (8,978 certainly harmful), 85 off-sample wins (56 certain) → total false-emission rate 11.6 %, harmful 11.0 % conservative / 7.3 % certain.** The 100 k-position sample that the keep rule sees holds 111 cross wins; the full store holds 13,862 — the cross wins concentrate on frequent contexts (` 0` 3,266, ` number of` 2,409, ` up to` 847, ` such that` 769, ` in terms` 453) that a random 2.7 % sample misses, the D34 finding (4.7 % at scale vs ≤ 1 % in the sample) an order of magnitude larger. **The D38 keep rule is too permissive at corpus scale: the 147-row set would emit harmfully in 7–11 % of its emissions**, and the pre-registration reports this (the joint check is not a keep criterion). D30's X-based rows (1,867 cross wins for 115 rows) were the cleaner set; the harmless-tolerant threshold buys recall by lowering θ, and a lower θ wins wherever t₁ is a near-argmax.

### 17.5 Step 4 — the input gate on the D38 set, the final set, its oracle `[measured]` (`runs/p5b/input_gate_d38/`, `runs/p5b/oracle/oracle.json`)

Input gate (D31 tolerance, P54 alignment, E0 / L1) on the 147 D38-kept tokens, 3,534 s: L1 agreement j = 0 **0.864**, j = 1..16 0.921 → 0.949 (flat), KL(j = 0) 0.474 → 0.09 at j = 16; E0 0.827 / 0.898 → 0.933 / 0.622. D31 keeps **40 (+2 untested) = 42 tokens** (E0 would keep 20). **Final set = D38 kept ∩ input-kept = 42** (` 0` 3,329 HOLD occurrences 0.955 / 0.942 / 0.065, ` number of` 1,803, `, if` 1,069, ` at least` 448, ` a mistake` 277, ` can't` 267, ` larger than` 196, ` in terms` 173, `^2` 150, `            if` 142, ` have to` 130, `' →` 126, `    def` 119, ` look for a different` 110, `, ...,` 109, `\nOkay` 106, ` I should` 96, ` i-th` 87, `] *` 83, `" (` 80, `] <` 75, ` num in` 63, `: int` 60, `            for` 55, ` multiple of` 49, ` + X` 45, `            return` 36, `e3` 33, ` in which` 32, ` = mid` 28, ` total +=` 27, `    return` 25, ` to write` 23, `] if` 21, ` sys.stdin.readline().` 18, ` non-decreasing` 16, `_freq` 15, ` re-read` 12, ` has started` 10, ` = ["` 9, ` ==0` 2, `bca` 1): 18 of Step 1's 42 are in it, 24 of Step 1's survivors were not kept by D38 (10 fail FIT, 8 fail HOLD, 6 are outside the R1ldaX ladder), 24 are new through D38. **Token potential of the final set (D38 recall-weighted): 1.14 % of HOLD tokens (15,785; 1.06 % within the D14 cap, 25 tokens).**

Oracle rows added to §17.3's table (same model, 100 % recall):

| set | tokens saved | B = 9 | B = 10 | B = 4 | B = 2 | B = 1 |
|---|---|---|---|---|---|---|
| D38 kept (147) | 3.57 % | **1.29 %** | 0.67 % | 2.98 % | 3.43 % | 3.57 % |
| **final set (42)** | 1.24 % | **0.50 %** (251,642 / 252,908) | 0.23 % | 1.09 % | 1.23 % | 1.24 % |

Rates of the final 42 with their D38 rows: sampled HOLD false-emission rate 1.08 % (harmful 1.06 % — the per-token bar holds by construction); **joint check at corpus scale: 44,573 true positives, 330 own false emissions (111 harmful), 7,445 cross wins (4,862 certainly harmful), 57 off-sample wins (35 certain) → false-emission rate 15.0 %, harmful 14.5 % conservative / 9.6 % certain.** Even after the input gate, the rows that survive the 100 k-sample bar emit harmfully in about a tenth of their emissions at corpus scale (concentrated in the frequent near-tie contexts of ` 0`, ` number of`, `, if`); the input gate does not touch the output role.

### 17.6 Decision (D39) — (c): stop with the scoped negative result

- **(a) does not fire**: the X2-2982 oracle saves 10.79 % of the target forwards at B = 9 (10.53 % at the engine cap of 10) with perfect rows and a perfect drafter — the vocabulary direction is *not* closed by the NFE argument on DSpark. The regime that matters for MTP-1 / no-drafter deployments is reported above: at B = 2 a merged set recovers 90–96 % of its token saving as forwards, at B = 1 all of it.
- **(b) does not fire**: the final set's oracle round saving is **0.50 % at B = 9** (0.23 % at B = 10) — far below 3 %; its token saving is 1.24 % (oracle) / 1.14 % (recall-weighted), and its rows would emit harmfully in ≈ 10 % of their emissions at corpus scale. No R1″ rung is run.
- **(c) stop.** The scoped negative result of P5′ stands and is now bounded from both sides: the row gates (greedy-equivalent *or* merely harmless at the production temperature) leave 1 % of tokens' worth of merges — 0.5 % of DSpark target forwards — and even those rows are not clean at corpus scale; the NFE structure would allow ≈ 11 % with perfect rows, so what fails is the **row construction** (linear readouts in D = 2,048 cannot separate the near-positives from the positives at the 1 % level, §16.3), not the merged-token idea as such. Under production sampling a *calibrated* merged token (b2) is harmless by construction and would be written by the model itself with p_T ≈ 0.95 where the text has it — but a calibrated row never wins the greedy comparison against its own first token, so it is not reachable by writing a row.

What P5b′ established `[measured]`: (1) the P5′ input-role "drift" was the alignment bug — after a merged token the next 16 positions agree at 93–97 %; the binding input constraint is the token's own position (j = 0: KL ≤ 0.10 for 47 of 163, agreement ≥ 0.90 for 64); (2) under DSpark a round commits 1–10 tokens with mean 4.8, 12.6 % of rounds hit the cap, 87.4 % end in a rejection, 90 % of the rejection-delimited runs fit in one round — so merges convert into target forwards at only ≈ 30 % of their token saving at block 9–10, ≈ 90 % at block 2, 100 % without a drafter; (3) re-thresholding the rows for *harmlessness at T = 0.2* instead of greedy equivalence raises the kept potential from 1.02 % to 2.77 % of tokens (147 rows) and 69 % of the own-t₁ false emissions of the kept rows are harmless near-ties — but the 100 k-position sample that the keep rule sees under-represents the corpus-scale cross wins by 100×, and the kept rows emit harmfully in 7–11 % of emissions at scale; (4) greedy generation under batching is not reproducible run to run (P58): 3 of 106 texts identical, first divergence at a median of 139 tokens — the gates and the trace describe two samples of the same process.

Transfer note input `[inference]`: for a production model at T = 0.2 the relevant output-role gate is the plausibility of a false emission, but it must be evaluated on **all** positions (or a stratified sample of the frequent near-tie contexts), never on a random sample; the selection objective for a block drafter is rounds saved (≈ a third of tokens saved at block 9–10), which changes which tokens are worth building; and the input role at j = 0 is where the next effort would have to go if the row-construction problem were solved.

Problems of P5b′: **P54** (input-gate alignment, §17 header), **P55** (input-gate summary crashed after writing the result file; same line as P53 — fixed, unit-tested), **P56** (torch guard test leaked its stubs into the pytest session; restored after the test), **P57** (streaming rounds: no `index` in batched stream chunks, the prefill token is its own event, the scheduler record has a post-stop entry and pre-trim final lengths, retractions leave zero-length events), **P58** (greedy texts not reproducible across batch compositions), **P59** (plausibility ladder's FIT-positive mask included the extended negatives → α 17× off → 0 kept; found by inspecting the result, not by the smoke, which had no kept token on 3 docs), **P60** (first rounds-aware greedy implementation projected > 2 h; vectorised), plus a CLI slip in the step-4 smoke (`--out` vs `--plaus`).

### 17.7 Orchestrator note (2026-12-01, appended)

(b2) in §17.4 is an oracle: `sampling_semantics()` uses the base model's true continuation log-prob, not `w_hat`, and
counts P_T(t1)·q as the emission probability although t1 alone stays available (a calibrated row takes a share
q/(1+q) ≤ 0.5 of the t1 mass). Read "872 tokens, recall 0.95" as the set of a perfectly calibrated row, with about
half that recall. On A0 DEV (32k, DSpark) 52–53 % of all generated tokens sit in truncated answers, 80 % of which are
degenerate loops (8-gram repetition > 0.5) — see docs/reviews/2026-12-01-p5b-review.md; next phase P7′ targets them.


## 18. P7′ — loop-breaking weight edits on T3 (LFM2.5-2.6B + DSpark) (2026-12-11)

Trigger: the P5b′ review (`docs/reviews/2026-12-01-p5b-review.md`) and §17.7. On A0 DEV (32k, DSpark) 52–53 % of all generated tokens sit in truncated answers and ≈ 80 % of those are degenerate loops (8-gram repetition > 0.5), which fail. Reference: "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, Nov 2026) — a rank-1 removal of a loop direction from 64 `down_proj` columns in 2 layers cut token-limit hits 93 % → 33 % on Qwen3.5-0.8B without training.

Decisions D40–D46 are pre-registered in SPEC §8 (amendment 2026-12-11) **before any loop number was computed**; restated here:

- **D40 — vocabulary-on-DSpark closed** (D37/D39 + the §17.7 note: (b2) is an oracle with recall overstated ≤ 2×; the decision is unaffected). Not re-opened; no rung with merged tokens.
- **D41 — acceptance**: on DEV-EDIT (150, greedy, A0 config) pass@1 ≥ A0 − 2 pp (≥ 0.600) AND target forwards per solve ≤ 0.80 × A0 (≤ 2,990; A0 = 3,738). Report vs A1b-8192 alone (2,552 steps/solve on DEV-VAL, §14.7); combination measured, not assumed. One DEV-VAL run per frozen winning arm.
- **D42 — loop detector** (`src/eval/loops.py`): sliding 1,024-token window (stride 1, generated ids), **8-gram repetition share > 0.5** = share of window positions covered by an 8-gram occurring ≥ 2× inside the window; onset = start of the first looping window; answer loop share = tokens from onset / generated tokens; labels `loop` (≥ 0.25), `borderline` (> 0), `clean` (0).
- **D43 — cap and screen**: cap = 16,384 generated tokens if the Step 1 p90 onset over loopers is < 12,000, else 24,576. Screen = all A0 loopers of SELECT FIT + an equal number of passing non-loopers of SELECT FIT (lowest question-id order), A0 config with that cap, DSpark, greedy + one T = 0.2 seed.
- **D44 — screening promotion** (greedy run, per arm): loop share on the looper half ≥ 30 % lower than the A0 screen, relative AND pass count on the non-looper half ≥ A0 screen − 1 AND forwards per solve on the whole screen < A0 screen. Ties → lowest forwards per solve.
- **D45 — editor sessions** only if `P6_AUTHORISED=yes` and no arm passes D41 (≤ 3 paid, strongest editor model, kernel tools, 50-generation budget on SELECT FIT, brief "remove the loop failure, keep pass rate", Step 1–2 artefacts supplied; evaluated exactly like the arms).
- **D46 — transfer note for DeepSeek-V4-Flash**: measure the share of requests hitting `max_tokens` and their loop share (D42 detector) in the production logs before porting.

Hard rules unchanged: no training, no gradients through training, weight edits only; closed-form/statistical edits are orchestrator reference arms (`ALLOW_CLOSED_FORM_FOR_EDITOR=false`); every new script smoke-tested on 2–3 problems before any long run. Primary metric: **target forwards (DSpark rounds) per solved problem**.

_(Steps 0–5 and the results table follow; deviations get D-numbers and are appended.)_

### 18.0 Step 0 — loop detector `[measured]`

`src/eval/loops.py` (D42): rolling O(n) 8-gram repetition share over a 1,024-token window (unit-tested against brute force on mixed random + degenerate texts: `tests/test_loops.py`, 8 tests), onset, loop share, labels, repeating-unit period. `src/eval/loop_stats.py` adds the pass rates, the token / round shares after onset and the per-corpus summaries. The A0 DEV runs predate `gen_ids` storage, so their texts are re-encoded with the pinned tokenizer (canonical BPE; the SELECT corpus uses the stored ids). Full suite: see 18.6.

### 18.1 Step 1 — where the loops are `[measured]` (`runs/p7/step1_loops.json`)

| corpus | n | loopers (`loop` label) | truncated (all loopers) | tokens after onset / all tokens | **rounds after onset / all rounds** | onset median / p90 / max | pass loopers / non-loopers / clean |
|---|---|---|---|---|---|---|---|
| SELECT-FIT (32k) | 246 | 72 (29 %) | 41 (17 %) | 44.1 % | 39.1 % † | 7,133 / 14,995 / 21,459 | n/a (SELECT) |
| SELECT-HOLD (32k) | 106 | 31 (29 %) | 21 (20 %) | 48.8 % | **29.3 % (exact, round trace)** | 5,534 / 12,794 / 17,348 | n/a |
| DEV-EDIT (32k) | 150 | 44 (29 %) | 29 (19 %) | 51.9 % | 46.8 % † | 5,089 / 13,843 / 18,652 | 7/44 = 0.159 / 86/106 = 0.811 / 0.838 |
| DEV-VAL (32k) | 151 | 58 (38 %) | 35 (23 %) | 49.9 % | 45.8 % † | 7,499 / 17,066 / 23,987 | 9/58 = 0.155 / 79/93 = 0.849 / 0.884 |

† rounds after onset ≈ tokens_after / τ_answer (the exact count exists only for the 106 HOLD problems of the P5b′ round trace). Note the gap between the token share (48.8 %) and the exact round share (29.3 %) on HOLD: the loop is where the drafter is best — τ inside the loop is higher than the 4.8 average, so **the loop costs 49 % of the tokens but 29 % of the target forwards**. That is the honest ceiling of a loop-breaking edit on DSpark: removing every loop would save at most ≈ 30 % of forwards on HOLD (≈ 45 % by the τ-approximation on DEV, to be measured exactly in the screen), not 50 %.

Other facts: every truncated answer is a looper (FIT 41/41, HOLD 21/21, DEV-EDIT 29/29, DEV-VAL 35/35); on SELECT no finished looper passes (0/31 FIT, 0/10 HOLD), on DEV 7/15 and 9/23 do (loops that the model breaks out of before the answer, or benign repetition inside the code block). What the loop repeats: the median period of the repeated 8-grams is **460–495 tokens** (p10 ≈ 120–230, p90 ≈ 760–850) — a *step / paragraph*-scale unit ("Let me think about this … So the answer is … Wait, let me reconsider …"), in 92–95 % of the loopers; line-scale (≤ 120 tokens) in 3–13 %, block-scale (> 1,000) in ≤ 2. So the degenerate loop is a repeated reasoning step, not a stuck token or a repeated code line.

**D43 cap = 24,576** (p90 onset ≥ 12,000 on every corpus). All 41 FIT truncated loopers have onset ≤ 21,459, so at cap 24,576 they still reach their loop; the 31 finished FIT loopers keep their label only if their loop lies before the cap (28 have n_gen < 24,576).

### 18.2 Step 2 — the loop direction and its writers `[measured]` (`runs/p7/dirs/`, `src/gates/loop_directions.py`)

Smoke on 3 short FIT docs end-to-end first (`runs/p7/dirs_smoke`, 2 s; it exposed the left-context slice of the captured chunk — P61). Full pass: 352 SELECT docs (246 FIT + 106 HOLD), 3.49 M class positions, 695 s, peak VRAM 6.73 GB, one teacher-forced forward per 1,024-position chunk with full context, no generation. Classes (FIT): **L** 1,943,847 positions (≥ onset of 72 loopers), **P** 199,334 (the 2,048 tokens before onset), **H** 1,342,582 (finished clean answers). HOLD states stored at a stride for the separability test (83,389 L / 7,569 P / 25,464 H).

**Separability of `u_l = normalise(mean_L − mean_H)` on HOLD** (1-D projection `h·u_l`, AUC of L vs H; P vs H with `u_l^P`):

| layer | embed | 0 | 2 | 5 | 9 | 12 | **17** | 18 | 21 | 24 | **27** | 28 | 29 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AUC L/H (↓ = better) | 0.422 | 0.391 | 0.231 | 0.189 | 0.177 | 0.215 | **0.155** | 0.162 | 0.178 | 0.178 | **0.148** | 0.173 | 0.239 | 0.237 |
| AUC P/H | 0.448 | 0.405 | 0.260 | 0.257 | 0.239 | 0.278 | 0.251 | 0.265 | 0.262 | 0.260 | 0.255 | 0.283 | 0.328 | 0.320 |
| effect size d (L−H, pooled sd) | −0.27 | −0.37 | −1.03 | −1.26 | −1.33 | −1.17 | **−1.46** | −1.43 | −1.36 | −1.33 | **−1.49** | −1.35 | −1.02 | −1.03 |
| cos(u_L, u_P) | 0.910 | 0.865 | 0.874 | 0.849 | 0.787 | 0.863 | 0.755 | 0.751 | 0.761 | 0.796 | 0.790 | 0.831 | 0.857 | 0.844 |

(Full table `directions.json`; layers 1, 3, 4, 6–8, 10, 11, 13–16, 19, 20, 22, 23, 25, 26 lie between their neighbours: AUC 0.162–0.245.) The loop state is a single strong direction from layer 9 on (AUC 0.15–0.20 ≙ 0.80–0.85 after the sign flip; d ≈ −1.3 to −1.5), best at **27 (0.148) and 17 (0.155)**. **The pre-onset state P is already half-way there**: d(P−H) = −0.9 at layers 9–27, AUC 0.24–0.29, and cos(u_L, u_P) = 0.75–0.85 — the drift into the loop direction starts before the first repeated 8-gram, which is what makes a direction-removal edit plausible: the P positions are where it would have to act. `[inference]`

**Writers** (column score `|u^T W[:,c]|·scale_c`, summed over columns; the top-64 share = mass of the 64 best columns):

| writer | Σ L | Σ P | top-64 share | near-constant channels (CV < 0.1) |
|---|---|---|---|---|
| `layers.29.feed_forward.w2` | 5.56 | 5.56 | 0.20 | 0 |
| `layers.28.feed_forward.w2` | 3.04 | 3.15 | 0.13 | 0 |
| `layers.27.feed_forward.w2` | 2.87 | 2.95 | 0.17 | 0 |
| `layers.24.feed_forward.w2` | 2.34 | 2.38 | 0.13 | 0 |
| `layers.27.self_attn.out_proj` | 2.00 | 1.96 | **0.32** | 0 |
| `layers.20.feed_forward.w2` | 1.94 | 1.97 | 0.15 | 0 |
| `layers.25 / 26 / 23 .feed_forward.w2` | 1.85 / 1.77 / 1.77 | 1.94 / 1.85 / 1.78 | 0.10–14 | 0 |
| `layers.28.conv.out_proj` | 1.44 | 1.43 | **0.43** | 2 (dead: mean ≈ 0) |
| `layers.17.self_attn.out_proj` | 0.47 | 0.46 | 0.16 | 0 |
| `layers.17.feed_forward.w2` | 0.50 | 0.50 | 0.10 | 1 (chan 10397: mean 0.132, CV 0.077) |
| all writers of layers 0–16 | ≤ 0.66 | ≤ 0.67 | 0.05–0.47 | many, all dead (mean ≈ 0, std ≈ 0) |

The loop direction is written mainly by the **late MLPs** (layers 20–29 `w2`, Σ 1.3–5.6) and, concentrated in few columns, by the **attention of layer 27** (32 % of its mass in 64 of 2,048 columns). The two best-AUC layers (27, 17) differ in kind: in 27 both writers carry the direction (2.87 MLP + 2.00 attn), in 17 neither carries much (0.50 + 0.47) — layer 17 is where the direction becomes visible, not where it is written. `[inference]` **Bias-emulation candidates (E3)**: live near-constant channels are rare — `layers.9.self_attn.out_proj` (4, mean ≈ 0.044), `layers.17.feed_forward.w2` (chan 10397, mean 0.132), `layers.19.feed_forward.w2` (chan 1680, mean −0.155), a few more with |mean| < 0.05; the 400–800 "near-constant" channels of the early conv `out_proj`s are dead zeros. A constant steering vector along u through such channels needs α ≈ gap / 0.13 at best (E3 is therefore built on `layers.17.feed_forward.w2` and `layers.19.feed_forward.w2`, the two with the largest |mean|).

**Correction to §18.2 (P62, appended — the numbers above are struck, not edited).** The first `analyze` read the stored HOLD states (bf16 saved as uint16 bit patterns) with `.astype(np.float32)` **without decoding bf16**, so every HOLD-based number of the first table (AUC, d, the `hold_L_H_mean` gaps, hence the "best layers 27 / 17" and the E3 α ≈ 6·10⁵) was garbage; the FIT means (`u_l`), the writer scores and the near-constant channels were computed from fp64 sums and are correct. The smoke could not see it (3 FIT docs, no HOLD L/P). Found by a scale sanity check (a projection gap of −80,000 against per-coordinate residual RMS of 0.1), before any arm was exported or run. Fixed: bf16 decoded in blocks (`proj_block`); re-run (`runs/p7/step2_analyze.out`).

**Corrected Step 2 table (HOLD)**:

| layer | embed | 0 | 2 | 5 | 9 | 13 | 16 | **17** | **18** | 19 | 21 | 24 | 27 | 29 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AUC L/H (↑ = better) | 0.578 | 0.596 | 0.692 | 0.749 | 0.782 | 0.796 | 0.720 | **0.817** | **0.804** | 0.797 | 0.801 | 0.779 | 0.788 | 0.729 | 0.763 |
| AUC P/H | 0.554 | 0.584 | 0.682 | 0.696 | 0.728 | 0.729 | 0.646 | 0.715 | 0.693 | 0.685 | 0.697 | 0.686 | 0.698 | 0.649 | 0.680 |
| d (L−H, pooled sd) | 0.26 | 0.34 | 0.71 | 0.96 | 1.13 | 1.21 | 0.79 | **1.33** | **1.28** | 1.26 | 1.24 | 1.11 | 1.15 | 0.86 | 1.03 |
| mean `h·u` L / H | 0.102 / 0.050 | | 0.026 / 0.006 | 0.036 / 0.012 | 0.055 / 0.017 | 0.062 / 0.006 | −0.123 / −0.205 | **0.155 / 0.039** | 0.204 / 0.080 | 0.240 / 0.104 | 0.300 / 0.072 | 0.809 / 0.419 | 1.671 / 1.069 | 2.089 / 1.339 | 23.24 / 12.61 |

(Layers 1, 3, 4, 6–8, 10–12, 14, 15, 20, 22, 23, 25, 26, 28 are between their neighbours: AUC 0.72–0.80.) With the decoding fixed the picture is: **the loop direction is a moderate, positive direction from layer 9 on (AUC 0.72–0.82, d ≈ 1.1–1.3), best at 17 (0.817) and 18 (0.804)**; the pre-onset state P is shifted by about 60 % of the L shift (d 0.68–0.87, AUC 0.65–0.73) — the drift starts before the first repeated 8-gram, but it is not the loop state yet. The attention layers alternate with the conv layers (16: 0.720, 18: 0.804, 24: 0.779 …), i.e. the attention writers reset part of the direction. The writer table of §18.2 (FIT sums) stands: the late MLPs and the layer-27 attention carry most of the direction.

**D47 (deviation, before any arm was exported)** — the pre-registered rule "2 best layers by HOLD AUC" now yields **17 and 18** (first pass: 27, 17); the E2 band is **16–19** (was 25–28). E3's α is 0.88 (gap 0.116 / mean 0.132 at `layers.17.w2`; 0.136 / −0.155 at `layers.19.w2`), not 6·10⁵. The arm definitions are unchanged otherwise.

### 18.3 Step 3 — screening `[measured]` (`runs/p7_screen_*`, `src/eval/screen_score.py`, driver `runs/p7/step3_arm.sh`)

Screen (D43): 72 FIT loopers + 72 FIT finished-clean answers (`runs/p7/screen_set.json`; SELECT has no pass labels, so the "passing non-loopers" are the finished clean answers of the A0 run — **clarification C1**, recorded before the screen ran), cap **24,576**, A0 config, DSpark, greedy, chunks of 32. Smoke of the whole chain (export → SGLang load → 3 problems → labels) on E1_b3_top64 first (`runs/p7_screen_E1_b3_top64_greedy_smoke`): it found the `--limit`/`--qids-file` order bug (limit applied before the id filter). Each run ≈ 26–30 min (5 chunks); the ten pre-registered runs take ≈ 4.5 h, more than the 2× of the estimate rule — **D48**: the runs stay in the pre-registered order of promise (E1 β3/β1/β6 × top64, then × all, E2, E3, E4) and the Step 4 decision is taken from the arms that have finished when the budget is spent; T = 0.2 seeds only for A0 and the arms considered for Step 4. A deadlock between the outer driver's `jobwrap` and the server's own `jobwrap` (P63) is fixed by running the driver unwrapped (it holds no model; each server is its own jobwrap job).

| arm (greedy, 144) | pass | **forwards / solve** | tokens / solve | τ | truncated | loopers (label) | looper half: loop share | looper pass / trunc | non-looper pass / trunc | loop share rel | D44 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A0** (original checkpoints) | 75 | **5,136** | 25,395 | 4.80 | 42 | 52 | **0.381** | 20 / 35 | 55 / 7 | 1.000 | — |
| E1 β=3 top-64 (17+18) | 78 | 5,232 | 23,720 | 4.52 | 36 | 45 | 0.287 | 21 / 28 | 57 / 8 | 0.754 | no (loop −25 %, forwards +2 %) |
| **E1 β=1 top-64 (17+18)** | **85** | **4,768** | 22,084 | 4.60 | **28** | **39** | 0.275 | **25** / 24 | **60** / 4 | 0.723 | no (loop −28 %, 2 pp short of the bar) |

Paired view of E1 β=1 against A0 (same 144 problems; P58 applies — the A0 screen is itself a re-run of the SELECT texts at a new cap, 10 of the 72 "clean" answers loop in it): on the looper half 22 of 42 A0-loopers stop looping but 13 formerly finished loopers now loop (net 42 → 33), pass 20 → 25 (8 fixed / 3 broken); on the non-looper half pass 55 → 60 (7 fixed / 2 broken), tokens 8.3k → 8.8k (no shortening), τ unchanged (4.57 → 4.56). **Where the forwards go**: the edit shortens the loopers' answers (18.1k → 17.3k tokens) but their τ falls from 5.04 to 4.65, so their forward count *rises* (3,545 → 3,703 per answer); the saving in forwards per solve (5,136 → 4,768, −7 %) comes from **more problems solved at a similar total forward count** (385k → 405k), not from fewer forwards per answer. `[inference]` This is the DSpark penalty of D37/D39 seen from the other side: a loop is the drafter's best case, so breaking it buys tokens but few forwards; the forward metric rewards the edit only through the solved count. β = 1 (pure removal) beats β = 3 (overshoot, the reference's value) on every count here.

**D49 (deviation, Step 3, appended).** After E1 β = 3 all (pass 66, loop share +1 %), E1 β = 1 all (pass 82, loop −19 %, forwards/solve −1 %) and E1 β = 6 all (pass 22 — destructive), the E2 band arm (β = 3, all columns, 8 tensors of layers 16–19) needed **1,851 s for its first chunk of 32** against 419 s for A0's (4.4×), i.e. > 2 h for the run and the most destructive configuration of the ladder by the E1 pattern (β × column count). Per the SPEC §8 rule ("if a phase step takes > 2× its estimate, stop it, record why, and re-plan") E2 is **aborted after chunk 1 (unmeasured, not scored)**; E3 and the E4 control are run instead, and the Step 3 budget ends with them.

| E1 β=6 top-64 (17+18) | 66 | 6,747 | 29,752 | 4.45 | 46 | 68 | 0.473 | 15 / 34 | 51 / 12 | 1.242 | no (destructive) |
| E1 β=1 all columns (17+18) | 82 | 5,081 | 23,342 | 4.60 | 34 | 42 | 0.307 | 25 / 28 | 57 / 6 | 0.807 | no (loop −19 %) |
| E1 β=3 all columns (17+18) | 66 | 6,600 | 30,661 | 4.65 | 40 | 61 | 0.385 | 17 / 30 | 49 / 10 | 1.011 | no |
| E1 β=6 all columns (17+18) | 22 | 22,419 | 89,014 | 4.25 | 40 | 81 | 0.526 | 2 / 29 | 20 / 11 | 1.382 | destructive |
| E2 band 16–19, β=3 all | aborted (D49): chunk 1 took 1,851 s vs 419 s for A0 | | | | | | | | | | |

**The β ladder is monotone in β × (column count)**: top-64 at β = 1 is the best arm on every count (pass +10, truncation −14, loop share −28 %, forwards/solve −7 %); top-64 at β = 3 keeps the pass gain (+3) and loses the forwards (+2 %) through τ (4.80 → 4.52); β = 6 flips the direction and *creates* loops (loop share +24 %, pass −9); over all columns the same β is twice as destructive (β = 1 all ≙ between β = 1 and β = 3 top-64; β = 3 all ≙ A0's loops with −9 pass; β = 6 all collapses). The 64 columns of the Step 2 score are the right column set; the pre-registered β grid brackets the optimum from above — **β < 1 is not measured** (not pre-registered; see the Step 4 note).

Problems of Step 3: **P61** — the Step 2 smoke captured each chunk with its 3 tokens of left context but drained the statistics without slicing them off (`IndexError` on the mask; fixed before the full run). **P62** — HOLD bf16 states read as uint16 without decoding (§18.2 correction). **P63** — the outer Step 3 driver ran under `jobwrap` and so held the GPU lock the server's own `jobwrap` waited for (deadlock; the driver now runs unwrapped — it holds no model — and each server is its own jobwrap job). **P64** — `edit_export_t3.py` looked up `u` before branching on the edit type, so the bias-only E3 export failed (`KeyError: 'u'`; fixed, unit test `test_export_with_edits_bias_only_has_no_u`). **P65** — on this WSL2 host a global `sync` (`os.sync()` / `sync`) blocks for good in a stuck 9p flush of the Windows drives (`request_wait_answer`, D state, un-killable): it hung the E2 arm's post-run `sync` and the E4 exporter *after* all bytes were on disk; `tools/edit_export_t3.py` and the Step 3/4 scripts now flush the repo filesystem only (`sync -f $ROOT`), which returns immediately. Three such processes are left in D state on the host (no GPU, no lock). Also two `pkill -f` self-kills of the orchestrating shell during the clean-up (no data lost; the drivers were re-launched).
| **E4 control** (random direction, top-64, β=3, 17+18) | 77 | 4,927 | 24,712 | 4.83 | 39 | 54 | **0.420** | 23 / 31 | 54 / 8 | **1.104** | control: loops +10 % |
| E3 bias emulation (17.w2 c10397, 19.w2 c1680) | 76 | 5,039 | 25,082 | 4.82 | 41 | 50 | 0.376 | 18 / 34 | 58 / 7 | 0.989 | no (no effect) |

**No arm passes D44.** The control decides the question of directionality: with the same 64 columns, the same β and the same layers, a random direction *raises* the looper loop share (+10 %, 0.381 → 0.420) and leaves pass at +2, while the loop direction lowers it (β = 3: −25 %; β = 1: −28 %) — the loop-share effect of E1 is directional, not a 64-column perturbation artefact. The control also calibrates the run-to-run noise of the screen under P58: forwards/solve −4 % and pass +2 for a direction that does nothing, so the forwards/solve differences of ±4 % in the table are within noise and E1 β = 1 top-64's −7 % is only partly beyond it; its pass gain (+10) and truncation drop (42 → 28) are beyond what the control shows. E3 (a constant step of 0.12 along u through two near-constant MLP channels, ≈ 20 % relative change of those two columns) does nothing: the step is applied at every position and a single channel carries too little of the direction `[inference]`.

**D50 (deviation, written before any DEV-EDIT number was viewed).** E1 β = 1 top-64 misses the loop bar by 2.3 pp (0.723 vs ≤ 0.70) and passes the other two criteria (non-loopers +5, forwards/solve −7 %); it is the only arm with that profile, and the control shows loop-share movements of ±10 % between runs. It is therefore **promoted to Step 4 as the single top arm** despite the strict miss; the second arm is E1 β = 1 all-columns (the only other arm with loop share ≤ 0.81 and pass ≥ 82). If the user prefers the strict rule, Step 4's result reads as the measurement of a non-promoted arm and the phase ends with D44's negative. The T = 0.2 seed was not run (budget; the greedy metric is the dev metric, D13).

### 18.4 Step 4 — DEV-EDIT `[measured]` (`runs/p7_dev_edit_*`, `src/eval/accept_score.py`, driver `runs/p7/step4_arm.sh`)

| run (DEV-EDIT, 150, greedy, DSpark) | pass@1 | Δ vs A0 [95 % CI] (fixed / broken) | **forwards / solve** | ratio vs A0 | tokens / solve | τ pooled | truncated | loopers (label) | loop token share | D41 |
|---|---|---|---|---|---|---|---|---|---|---|
| **A0** (32k) | 0.620 | — | **3,738** | 1.000 | 19,351 | 5.18 | 29 | 44 | 0.519 | — |
| **E1 β=1 top-64 (17+18), 32k** | **0.680** (102) | **+6.0 pp** [0.0, +12.0] (15 / 6, p = 0.078) | **3,278** | **0.877** | 15,834 | 4.83 | **15** | 41 | 0.411 | pass ✓, forwards ✗ (0.877 > 0.80) → **not accepted** |
| **E1 β=1 top-64 + A1b-8192** (D15) | 0.613 (92) | −0.7 pp [−6.0, +4.7] (8 / 9) | **2,237** | **0.598** | 9,781 | 4.44 | 7 | 21 | — | pass ✓, forwards ✓ → accepted by the letter of D41 (63 forced continuations; 557,845 continuation-prefill tokens reported separately, as in §14.2) |
| A1b-8192 alone — *DEV-VAL*, §14.7 | 0.603 | | 2,552 | | 6,713 | 4.36 | 9.9 % | | | not the same split |

**The edit alone (E1 β=1 top-64) does not pass D41**: it removes half of the truncations (29 → 15), gains 6 pp pass rate (15 fixed / 6 broken; the screen's random-direction control showed +2 / −3 pp-scale noise, so the gain is directional) and cuts tokens per solve by 18 % — but **target forwards per solve by only 12 %**, against the 20 % the rule asks for. Mechanism as in the screen: total forwards fell 3.8 % (347,596 → 334,371) while solves rose 9.7 %; the loop is where DSpark's drafter is strongest (τ on loopers 5.04 vs 4.57 elsewhere), so the tokens removed there are the cheapest tokens of the answer. Rounds spent after onset fell from ≈ 46.8 % to ≈ 38.7 % of all rounds (τ-approximation).

**The combination with A1b-8192 passes the letter of D41** (0.613 ≥ 0.600 and 2,237 ≤ 2,990) — but D41 was written for "edit alone vs A0"; for the combination the relevant reference is **A1b alone**, and no A1b-only run on DEV-EDIT exists (A1b was measured on DEV-VAL only: 2,552 steps/solve at 0.6026). Cross-split, edit + A1b is 12 % below A1b alone on forwards/solve at −0.7 pp pass on a different split; that is about the size of the edit's own effect and consistent with the two levers composing, but it is **not a paired comparison**. **D51 (deviation, written before the second arm and DEV-VAL are scored): an A1b-8192-only run on DEV-EDIT is added as the paired reference for the combination arm** (same driver, original checkpoints), and the D41 decision on the combination is taken against it: accepted iff pass@1 ≥ A1b − 2 pp AND forwards/solve ≤ 0.90 × A1b on the same problems (the edit's expected forward effect on top of a budget is smaller, since A1b already cuts the loops off at 8,192 tokens).
| E1 β=1 all columns (17+18), 32k | 0.620 (93) | 0.0 pp [−6.7, +6.7] (12 / 12) | 3,664 | 0.980 | 17,462 | 4.77 | **14** | **27** | — | not accepted (forwards −2 %) |
| **A1b-8192 alone** (D51, paired reference) | **0.613** (92) | −0.7 pp [−6.7, +5.3] | **2,276** | 0.609 | 10,019 | 4.40 | 12 | 21 | — | reference |

**The paired comparison (D51) decides against the combination**: on the same 150 problems A1b-8192 alone gives 2,276 forwards/solve at 0.613; edit + A1b gives 2,237 at 0.613 — a 1.7 % forward difference, inside the ±4 % run-to-run variation the screen's control showed, at an identical solve count. **D51 not met** (0.983 vs ≤ 0.90). The reason is visible in the loop counts: the budget already removes the loops (loopers 44 → 21, truncation 29 → 12 on DEV-EDIT), which is the terrain the edit works on; with the budget in place there is nothing left for it to break. The all-columns arm confirms the screen's ordering on DEV-EDIT: it breaks as many loops as top-64 (truncation 14) but gains no pass (12 fixed / 12 broken, forwards −2 %) — the larger perturbation costs what the loop-breaking buys.

**Step 4 decision.** *No arm passes its acceptance.* The edit alone fails D41 on forwards (0.877 > 0.80; its pass gain of +6 pp is real but the primary metric is forwards per solve); the combination fails D51 against its paired reference. **There is no winner, so Step 5's DEV-VAL run is not made** (D41: at most one DEV-VAL run per *frozen winning arm*; nothing is tuned or confirmed on DEV-VAL). **D45 fires**: `P6_AUTHORISED=yes` and no arm passes D41 → up to 3 paid editor sessions.

### 18.5 Step 5 — DEV-VAL and editor sessions

**DEV-VAL: not run.** D41 allows one DEV-VAL run per frozen *winning* arm; no arm passed its acceptance (§18.4), so nothing is confirmed or tuned on DEV-VAL. The DEV-VAL references remain the P1′ numbers (A0 0.5828 / 4,679; A1b-8192 0.6026 / 2,552, §14.7).

**Editor sessions (D45): fired, not executable in this environment (blocker B3, 2026-12-12).** D45's condition is met (`P6_AUTHORISED=yes`, no arm passes D41), but the session harness cannot run a loop-breaking session as it stands: (i) no editor-provider key is available here (`OPENROUTER_API_KEY` is absent from the environment; the only key present is the orchestrator's own `ZAI_API_KEY`) and `ext/wsp-editor/preflight.sh` refuses without it; (ii) the harness is bound to the vocabulary task — `cli.mjs` requires `--tokens <tokens.json>` and `src/model/brief_facts.py`, the brief, the probe check and the mini-check score merged-token use rate / spurious emissions, and the pre-flight's evidence items are `e2_tok_tests`, `stat-v2-safe` etc.; a loop task needs a new brief (`--brief-file`), a new check (loop share / forwards per solve on a mini set) and a new start-patch format; (iii) the kernel's S2 limit (0.02 % of parameters ≈ 520k values) is **below** the reference edit of this phase (4 × 131,072 = 524,288 values), so the winning arm itself could not be submitted. Three un-pre-registered harness changes plus real spend, outside the "resolve in 30 minutes" rule → recorded as a blocker for the user instead of improvised. `ALLOW_CLOSED_FORM_FOR_EDITOR=false` is untouched: no editor saw the orchestrator's E1–E4 recipes. **USD spent: 0.**

### 18.6 Tests

`.venv/bin/python -m pytest -q` → **83 passed, 10 skipped, 8 deselected (heavy), 3 warnings in 2.5 s** (P7′ added `tests/test_loops.py` 9, `tests/test_edit_export_t3.py` 3, `tests/test_screen_accept.py` 2). **P66** — after P65 the full suite hung in D state: `tests/test_export_t3.py` runs the exporter CLI, whose `os.sync()` blocked on the same stuck flush; `tools/export_t3.py` now flushes the repo filesystem only (like `edit_export_t3.py`, the drivers and `jobwrap.sh`). Five `pytest` / `sync` processes are left in D state on the host (no GPU, no lock; they clear on a WSL restart).

### 18.7 Results table and decision

**Screen (144 SELECT-FIT problems, cap 24,576, greedy, DSpark)** — forwards per solve is the primary metric:

| arm | pass | forwards / solve | vs A0 | loop share (loopers) | vs A0 | truncated | τ |
|---|---|---|---|---|---|---|---|
| A0 | 75 | 5,136 | — | 0.381 | — | 42 | 4.80 |
| **E1 β=1 top-64 (17+18)** | **85** | **4,768** | **−7.2 %** | 0.275 | **−27.7 %** | **28** | 4.60 |
| E1 β=3 top-64 | 78 | 5,232 | +1.9 % | 0.287 | −24.7 % | 36 | 4.52 |
| E1 β=1 all | 82 | 5,081 | −1.1 % | 0.307 | −19.3 % | 34 | 4.60 |
| E1 β=3 all | 66 | 6,600 | +28.5 % | 0.385 | +1.0 % | 40 | 4.65 |
| E1 β=6 top-64 | 66 | 6,747 | +31.3 % | 0.473 | +24.2 % | 46 | 4.45 |
| E1 β=6 all | 22 | 22,419 | +337 % | 0.526 | +38 % | 40 | 4.25 |
| E2 band 16–19 β=3 all | aborted (D49) | | | | | | |
| E3 bias emulation | 76 | 5,039 | −1.9 % | 0.376 | −1.1 % | 41 | 4.82 |
| E4 control (random u, top-64, β=3) | 77 | 4,927 | −4.1 % | 0.420 | **+10.2 %** | 39 | 4.83 |

**DEV-EDIT (150, greedy, 32k, DSpark):**

| arm | pass@1 | Δ vs A0 | forwards / solve | vs A0 | tokens / solve | truncated |
|---|---|---|---|---|---|---|
| A0 | 0.620 | — | 3,738 | — | 19,351 | 29 |
| **E1 β=1 top-64** | **0.680** | **+6.0 pp** [0, +12] | 3,278 | −12.3 % | 15,834 | 15 |
| E1 β=1 all | 0.620 | 0.0 pp | 3,664 | −2.0 % | 17,462 | 14 |
| A1b-8192 alone | 0.613 | −0.7 pp | 2,276 | −39.1 % | 10,019 | 12 |
| E1 β=1 top-64 + A1b-8192 | 0.613 | −0.7 pp | 2,237 | −40.2 % (**−1.7 % vs A1b alone**) | 9,781 | 7 |

**Decision (P7′).** (1) *The loop direction is real and editable without training*: a closed-form rank-1 removal of `u_17`, `u_18` from the 64 highest-scoring columns of the four writer matrices of layers 17–18 (524,288 values, the reference's number) halves the truncation rate (29 → 15) and gains +6.0 pp pass@1 on DEV-EDIT, while a random direction on the same columns raises the loop share instead (control +10 %). To our knowledge the first such result on a hybrid conv/attention model under speculative decoding. (2) *It does not pay in the primary metric*: target forwards per solve fall by 12 %, not the 20 % D41 requires — a degenerate loop is the drafter's best case (τ on loopers 5.0 vs 4.6 elsewhere; the loops hold 52 % of the tokens but 29 % of the HOLD rounds), so breaking them buys tokens, not forwards; the forward saving comes only through the additional solves. (3) *It does not compose with the thinking budget*: A1b-8192 alone removes the same loops (44 → 21 loopers) and leaves the edit nothing to gain (−1.7 % forwards, within noise, identical solve count). **A1b-8192 stays the lever; the edit is a pass-rate lever (+6 pp at −12 % forwards), not a forwards lever.** No DEV-VAL, no editor session (B3). The vocabulary direction stays closed (D40).

What would change the verdict `[inference]`: (a) a deployment *without* a drafter (B = 1), where tokens saved = forwards saved — there the edit's 18 % token saving per solve would be 18 % of forwards, still short of a 0.80 bar unless the effect is larger; (b) a better-targeted edit that does not lower τ (the τ loss 5.18 → 4.83 costs ≈ 6 % of forwards, about half of the shortfall); β < 1 was not measured (the grid bracketed the optimum from above), nor lower layers (9–15 have the same AUC but lower writer scores), nor a smaller column set.

### 18.8 Transfer note for DeepSeek-V4-Flash (D46)

Before porting anything, measure in the production logs: **(i) the share of requests hitting `max_tokens`** and **(ii) the loop share of those requests** with the D42 detector (`src/eval/loops.py`: 1,024-token window, 8-gram repetition share > 0.5; onset, loop share, repeating-unit period). The T3 result is worth porting only if that share is material *and* no thinking budget is already in place: on T3 the budget (A1b-8192) did everything the edit did for forwards and more (−39 % vs −12 %), and the two did not compose. If a budget is in place, the edit is a candidate only for pass rate at a small forward cost. The procedure transfers as is: own greedy corpus → D42 labels → Step 2 direction + writer scores (`src/gates/loop_directions.py`, model-agnostic hooks on the writer matrices) → β ∈ {1, 3} × top-64 screen **with a random-direction control** → DEV run in **target forwards per solve**, next to a thinking-budget arm on the same problems (the paired reference is what decided P7′). DeepSeek-V4 is untied with biases on its writers (the bias-emulation path E3 exists there natively, although on T3 it did nothing); its DSpark block is the same 9–10, so the same ≈ 30 % token-to-forward conversion of loop-breaking applies `[inference]`. No production change is made by the agent.

---

## 19. P8′ — does the loop edit move the pass@1-vs-forwards frontier under a thinking budget? (2026-12-13)

Trigger: the P7′ review (`docs/reviews/2026-12-12-p7-review.md`) and §18. The review's reading of Step 4: the edit's fixes are long-thinking solutions that the 8k budget cuts off (of the 15 problems the edit fixes, A1b-8192 alone solves 5 and edit + A1b-8192 solves 4; edit + A1b vs A1b is 10 fixed / 10 broken), so the right comparison is a **frontier over budgets** — A0+B vs edit+B for B ∈ {8k, 12k, 16k, none} — not a single budget. P8′ is the final bounded phase. Constraints unchanged: weight edits only, no training; closed-form / statistical edits are orchestrator reference arms (`ALLOW_CLOSED_FORM_FOR_EDITOR=false`); every new script is smoke-tested on 2–3 problems before any long run; the time rule (a run that exceeds 2× its estimate is aborted and recorded); decisions are written here before any number is viewed and deviations are appended, never edited in.

**Pre-registration (written 2026-12-13, before any P8′ number of Step 1–3 was viewed; Step 0's numbers are diagnostics of the driver, not a decision):**

- **D52 — frontier success (Step 2, DEV-EDIT 150, greedy, DSpark).** Existing points: A0 (no budget) 93 / 3,738 forwards per solve; A0+8192 = `p7_dev_edit_A1b8192_only` 92 / 2,276; E+8192 = `p7_dev_edit_E1_b1_top64_a1b8192` 92 / 2,237; E (no budget) = `p7_dev_edit_E1_b1_top64` 102 / 3,278 (pass counts of 150; forwards per solve = Σ `spec_verify_ct` over all 150 problems / passes; the continuation prefill forwards are reported separately, D15). New points: A0+B and E*+B for B ∈ {12,288, 16,384}. **Success iff (a) for some B, pass(E*+B) ≥ pass(A0+B) + 3 pp (≥ 5 problems of 150) AND forwards/solve(E*+B) ≤ 1.05 × forwards/solve(A0+B), AND (b) some E* point (B ∈ {8,192, 12,288, 16,384, none}) dominates A1b-8192 — pass ≥ 0.613 + 3 pp (≥ 97 / 150) at forwards/solve ≤ 1.15 × 2,276 = 2,618 — or matches the A0 pass rate (≥ 93 / 150) at forwards/solve ≤ 0.90 × 2,276 = 2,049. Otherwise the project is closed with a negative result** (README final summary, transfer note, push).
- **D53 — Step 1, the arm E\*.** Screen of P7′ (144 SELECT-FIT problems, cap 24,576, greedy, DSpark, chunks of 32; the A0 and β = 1 references are the P7′ runs `p7_screen_A0_greedy` 75 / 5,136 and `p7_screen_E1_b1_top64_greedy` 85 / 4,768). New arms, all on the four writer matrices of layers 17 + 18 with the P7′ top-64 columns unless stated: E1 β = 0.5 top-64, E1 β = 0.75 top-64, and **E1-τ** (β = 1, τ-preserving column choice, D54). An arm is *eligible* iff its screen pass count ≥ 85 − 2 = 83; **E\* = the eligible arm with the lowest forwards per solve on the screen** (ties → the higher pass count, then the smaller τ loss vs A0); if no new arm is eligible, **E\* = E1 β = 1 top-64** (the P7′ arm; its no-budget and +8,192 DEV-EDIT points exist). Each screen run is estimated at 30 min (P7′: 26–30 min); a run that passes 60 min is aborted (time rule). Run order β = 0.5, E1-τ, β = 0.75; if the step's GPU budget (2 × 1.5 h) is spent before all three finish, E\* is decided from the finished arms.
- **D54 — E1-τ, the τ-preserving column choice (first-order, closed form).** *Drafter tap layers* `[measured from the installed SGLang 0.5.23 and the drafter config]`: DSpark reads `target_layer_ids [2, 9, 17, 21, 27]`; SGLang marks layer L and captures its **input** = the residual after layer L−1 (`Lfm2Model.set_dflash_layers_to_capture`: "capture its input, which is the output of layer L-1"), so the drafter reads the residual **after layers 1, 8, 16, 20 and 26**. An edit of the writers of layers 17–18 therefore changes two of the five drafter inputs (after 20 and 26) and leaves the tap after 16 (and 1, 8) untouched. *Per column c of each edited writer* W (output space direction u of that layer, as in E1): the E1 removal changes the residual the writer produces by −β (uᵀW[:, c]) x_c u (x_c = the channel's activation), so to first order the change it causes in the drafter's input on a class of positions is β |uᵀW[:, c]| · RMS_class(x_c). **Loop score** s_c = |uᵀW[:, c]| · RMS_L(x_c) (the P7′ Step 2 score: what the column writes along u on loop positions); **drafter penalty** p_c = |uᵀW[:, c]| · RMS_H(x_c) (the same on finished clean answers — the states the drafter was trained on and where it must keep working). **E1-τ takes the 64 columns of each writer with the largest s_c − p_c (λ = 1), β = 1.** Both statistics are measured on **HOLD** (the 106 SELECT-HOLD documents, teacher-forced, no generation): the P7′ dumps hold layer outputs only, not writer-input activations, so a HOLD-only pass stores the per-class channel moments (`src/gates/loop_tau.py collect`); the dumps are the unedited reference of an arm-level probe (`probe`: the edited model on the same HOLD documents, change of the drafter's tap inputs per class, RMS ‖Δh‖ / sd(h), for the β = 1 top-64 set and the E1-τ set). The probe is reported with the screen; it is not a selection criterion.
- **D55 — Step 2 run plan.** Fixed budget driver (P67), chunks of 32, DEV-EDIT, greedy. Order A0+12,288, E*+12,288, A0+16,384, E*+16,384 (+ E*+8,192 if E\* is not the default arm, so that the paired 8k point exists for a new arm; the no-budget point of a new arm is not re-run — the screen's forwards stand in). Each run is estimated at 20 min; a run that passes 40 min is aborted. Scoring by `src/eval/frontier_score.py` (smoked on the existing runs): per point pass@1, fixed / broken vs A0 (no budget), forwards per solve, total target forwards, τ (pooled), truncation; the decision is D52. One plot `report_assets/p8_frontier.png`.
- **D56 — Step 3, confirmation (only if D52 succeeds).** DEV-VAL once per arm: A0+B\* and E\*+B\*, B\* = the smallest B ∈ {12,288, 16,384} whose DEV-EDIT point satisfies D52 (a); references A0 (32k) 0.5828 / 4,679 and A1b-8192 0.6026 / 2,552 (§14.7). **Confirmed iff** on DEV-VAL (a′) pass(E\*+B\*) − pass(A0+B\*) has the sign of the DEV-EDIT margin and is ≥ half of it, at forwards/solve ≤ 1.05 × (A0+B\*), AND (b′) the D52 (b) clause against the DEV-VAL A1b-8192 reference with the margin halved the same way (pass margin ≥ half the DEV-EDIT margin over A1b-8192 at forwards/solve ≤ 1.15 × 2,552, or the A0-match clause at ≤ 0.90 × 2,552). Nothing is tuned after a DEV-VAL number.
- **D57 — Step 4, editor sessions (only if `P6_AUTHORISED=yes`).** Harness retooled for S2 loop edits; ≤ 3 sessions within the USD cap (20 USD). An editor edit is evaluated exactly like E\* (DEV-EDIT at B\*, plus its screen if no screen exists) and is **accepted iff pass ≥ pass(E\*+B\*) − 2 problems AND forwards/solve < forwards/solve(E\*+B\*)**; spend is reported whatever the outcome.

_(Steps 0–4 follow; deviations get D-numbers ≥ 58 and are appended.)_

**Clarification of D55/D57 (appended 2026-12-13, still before any Step 1–3 number).** (i) Step 4 is run whenever `P6_AUTHORISED=yes`, whether or not D52 succeeds. (ii) B\* is defined for Step 4 also when D52 fails: the budget B ∈ {8,192, 12,288, 16,384} whose E\*+B point has the lowest forwards per solve among the points with pass count ≥ pass(A0+B) − 2 problems; if no E\*+B point qualifies, the B with the highest E\*+B pass count. (iii) A DEV-EDIT budget run that the time rule aborts is re-launched once from scratch (the driver has no resume); a second abort leaves the point absent and D52 is evaluated on the remaining points (an absent point cannot satisfy a clause).

### 19.0 Step 0 — the budget driver (P67) `[measured]` (`src/eval/budget.py`, `src/eval/budget_check.py`, `runs/p8/step0_fix.sh`, runs `p8_step0_{smoke3,b20_batched,b20_serial}`)

**P67 — diagnosis.** (1) *Throughput.* The `--budget` branch of `sglang_run.py` posted every request of both phases **one at a time** (it asserted `--chunk` but never used it, and `config.json` / `metrics.json` still said "batched requests in chunks of 32"). At batch 1 this server decodes at 220–245 tok/s (P0′ sanity: 245 tok/s at batch 1); with chunks of 32 (`--max-running-requests 8`) the A0 runs reach 1,121–1,192 tok/s. The A1b runs' 220 tok/s (engine wall 4,178 s on DEV-EDIT, 4,667 s on DEV-VAL) are exactly the batch-1 rate: nothing else was slow. Both phases were serial; a forced request also paid a second prefill of its 8–9k-token continuation prompt. (2) *`cross_check_ok = false`.* For a forced request the old driver rebuilt the response from `text` and a hand-made `meta_info` and **dropped `output_ids`**, so `gen_ids` was `None` and the D28 check fell back to the text level; the text contains the injected closing tag `\n</think>\n\n` (4–5 tokens the engine never committed), hence `completion_tokens − len(tokenize(text))` = −3 / −2 / −1 on all 65 forced rows of `p7_dev_edit_A1b8192_only` (8 / 45 / 12) while all 85 unforced rows were exact. (3) *Verify accounting across the two phases is correct*: `spec_verify_ct` and `completion_tokens` are the sums of the two phases, the continuation prefill is one extra forward per forced request (reported separately, D15), and the engine's own per-round record sums to the verify count — `Σ spec_correct_drafts_histogram == spec_verify_ct` holds for **876 / 876** raw responses of six P7′ runs, retracted or not. (The token identity `Σ (k+1)·hist[k] == completion_tokens` holds for only ≈ 60 % of responses — trimmed final rounds — and is not used as a check.) So the flag was a reporting artefact, not an accounting error; every P7′ budget number stands.

**Fix (`src/eval/budget.py`, P67).** The D15 driver is now a module: phase 1 and the forced continuations (phase 2) are each sent in **chunks of `--chunk` requests per server call** (`--budget-mode batched`, the default); `--budget-mode serial` keeps the old one-request-per-call pattern as the control. The merged response of a forced request carries the **concatenated output ids of both phases** (`gen_ids`), the per-phase records (tokens, verify steps, retractions, correct / proposed drafts, continuation prefill tokens, injected closing-tag tokens), and the cross-check is ids-based per phase with the histogram identity as a second check (`cross_check_budget` in `metrics.json`); `budget_stats.json` records the calls and the wall time of each phase. Nothing else changed (same closing tag, same re-encoded continuation prompt, same caps). Tests: `tests/test_budget_driver.py` (6: call shapes of both modes, merged response, ids-based cross-check, end-to-end post-processing of a budget run); suite **89 passed, 10 skipped, 8 deselected**.

**Confirmation on DEV-EDIT** (first 20 problems of the part = the first 20 rows of `p7_dev_edit_A1b8192_only`; one server on the original checkpoints; 3-problem smoke first: `cross_check_ok = true`, 2 forced of 3):

| run (B = 8,192, 20 problems) | pass | both / fixed / broken vs old | forced | tokens | target forwards | τ pooled | **texts identical to the old run** | median first divergence | cross-check | decode tok/s | engine wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| old driver (`p7_dev_edit_A1b8192_only`, first 20 rows) | 11 | — | 9 | 114,803 | 26,426 | 4.344 | — | — | false (P67) | 221 | 557 s |
| **new driver, serial** (same call pattern) | 11 (12 †) | 11 / 1 † / 0 | 9 (same set) | **114,803** | **26,426** | 4.344 | **20 / 20** | — | **true** | 219 | 524 s |
| **new driver, batched** (chunks of 32 = the fix) | 11 | 10 / 1 † / 1 | 7 | 120,092 (+4.6 %) | 27,564 (+4.3 %) | 4.357 | 1 / 20 | 394 chars | **true** (20 / 20 ids-exact, 20 / 20 hist) | **920** | **130 s** |

† `abc339_d`: identical code in both runs, graded *Time Limit Exceeded* in the P7′ evaluation and *pass* (22.6 s of test time) now — **P68: the stock evaluator's 6-s timeout is flaky near the limit**; the same code can flip, which puts a ± 1 problem floor under every pass comparison.

The driver is therefore confirmed: in serial mode it **reproduces the old A1b outputs exactly** (20 / 20 texts, tokens and forwards identical — batch-1 greedy decoding of this server is deterministic across restarts), and it passes the cross-check everywhere. In batched mode the outputs differ by the P58 mechanism (batch composition; 19 / 20 texts part at a median of 394 characters) but not in level: same pass count, τ unchanged, tokens and forwards within +4.6 %, and 4.2× the throughput on 20 requests (three 8-request waves; a full 32-chunk runs at the ≈ 1,100 tok/s of the A0 runs). Consequence for comparability `[inference]`: the P8′ budget points are batched like every A0 / edit run, whereas the P7′ 8k points were batch-1 samples of the same near-deterministic process; the fixed/broken counts between a new point and an old one carry the P58 noise of two batch compositions (as any pair of P7′ runs did).

**D57 — harness parameters (appended 2026-12-13 before any session; no Step 1–3 number had been viewed).** *Kernel* `src/guard/loop_kernel.py`: CPU-only (no model copy; the screen server is the session's only GPU job), same JSON-RPC protocol and no-train guard as the vocabulary kernel (`exec` statically and dynamically guard-checked; `np.linalg` solvers blocked; no file access, no network, bubblewrap sandbox). *Scope*: pointwise edits of transformer-block weights only (264 tensors `model.layers.*.weight`; no embedding / head / drafter), **≤ 600,000 values** (the reference geometry of P7′, 4 writers × 64 columns × 2,048 rows = 524,288, did not fit the vocabulary kernel's 0.02 % ≈ 520k). *Supplied*: `loop_info` = the Step 1 loop statistics and per-answer labels of the SELECT halves (never DEV splits), the Step 2 directions `u_L` / `u_P` per residual position, per-layer HOLD separability and writer column scores, the drafter tap layers; `select_answer(qid)`; the screen subset and the original model's reference numbers on it. The E1 projection recipe (β, column rule) is **not** disclosed (`ALLOW_CLOSED_FORM_FOR_EDITOR=false`). *Check* (`wsp_check kind='screen'`, the only one): export (`tools/body_export_t3.py`, the kernel's `W.view(-1)[indices] = values` semantics) → SGLang + DSpark on a fixed 48-problem subset of the P7′ screen (first 24 loopers + first 24 clean answers, cap 24,576, greedy; `runs/p8/editor_screen.json`) → stock evaluator → pass, **forwards per solve**, loop share on the looper half, τ, truncation, next to A0's numbers on the same subset (27 / 48, 4,467, 0.294, 4.75, 12) — ≈ 12–15 min each. *Brief*: `src/model/loop_brief.py` → `runs/p8/editor/brief.md` (generated from the artefacts; states B*, the DEV-EDIT point to beat and the acceptance rule; no DEV-VAL number). *Sessions*: ≤ 3, model `openai/gpt-6.2-astra-pro` (the newest Astra line in the catalogue for this key; SPEC §10 names GPT-6 Astra as the paid editor; fallback `anthropic/claude-opus-5.5` if the provider refuses it), thinking high, cap 6.5 USD each (3 × 6.5 = 19.5 ≤ the 20 USD budget), 3 checks and 120 min each. *Order*: (1) model-free end-to-end smoke of the real kernel under bubblewrap with one real screen check (`tools/loop_e2e.py --screen`), (2) a shakedown session with `z-ai/glm-5.4` (cap 1 USD, 1 check, 45 min), (3) `ext/wsp-editor/preflight_loop.sh`, (4) the paid sessions. *Evaluation*: every submitted edit is scored on its screen; the best edit of all sessions (lowest screen forwards per solve at pass ≥ 27 − 2) is evaluated exactly like E\* — DEV-EDIT at B\* (and its own full screen if time allows) — and **accepted iff pass ≥ pass(E\*+B\*) − 2 problems AND forwards/solve < forwards/solve(E\*+B\*)**. Spend is reported whatever the outcome.

### 19.1 Step 1 — the arm E\* (D53 / D54)

**Drafter tap layers** `[measured from the installed SGLang 0.5.23]`. The drafter config gives `target_layer_ids [2, 9, 17, 21, 27]`; `Lfm2Model.set_dflash_layers_to_capture` marks layer L and captures its **input** ("which is the output of layer L-1"), so the DSpark drafter reads the target's residual **after layers 1, 8, 16, 20 and 26**. The E1 edit (writers of layers 17–18) therefore changes two of the five drafter inputs (after 20 and 26) and leaves the other three untouched.

**HOLD statistics and the E1-τ selection** `[measured]` (`src/gates/loop_tau.py collect | select`, `runs/p8/tau/hold_sums.json`, `select.json`; smoke on 2 HOLD documents first). Teacher-forced pass over the 106 SELECT-HOLD documents (the P7′ position classes): 40.0 M / 3.6 M / 24.4 M channel positions of class L / P / H, 189 s, peak VRAM 5.96 GB. Stability: the top-64 columns by the loop score alone, recomputed on HOLD only, overlap **62–63 of 64** with the P7′ (FIT + HOLD) top-64 of every writer. The E1-τ sets (rank `s_c − p_c`, λ = 1) overlap the P7′ top-64 in 29 / 35 / 32 / 34 columns (`17.self_attn.out_proj`, `17.feed_forward.w2`, `18.conv.out_proj`, `18.feed_forward.w2`); first-order size of the change along u (Σ over the selected columns of |uᵀW[:, c]| · RMS(x_c)): on loop positions 0.0074 / 0.0045 / 0.0055 / 0.0041 against 0.0099 / 0.0064 / 0.0064 / 0.0051 for the P7′ sets (−25 to −30 %), and the ratio healthy / loop drops from 0.93 / 0.74 / 0.84 / 0.66 to **0.75 / 0.57 / 0.76 / 0.49**: the E1-τ columns are markedly more loop-specific.

**What the edits do to the drafter's inputs** `[measured]` (`loop_tau.py probe`, `runs/p8/tau/probe_{top64_b1,tau64_b1}_full.json`): the edited model on the same 106 HOLD documents, compared position by position with the stored unedited states (all 83,389 L / 7,569 P / 25,464 H rows of the P7′ dumps; pairing check with the unedited model: max |Δ| = 0.0). RMS change of the tap input over the natural per-coordinate sd of the class:

| edit | tap after layer | loop (L) | pre-onset (P) | clean (H) | mean `h·u` on L → | on H → |
|---|---|---|---|---|---|---|
| P7′ E1 β = 1 top-64 | 1, 8, 16 | 0 (exact) | 0 (exact) | 0 (exact) | unchanged | unchanged |
| | 20 | 0.22 % | 0.11 % | 0.09 % | −0.060 → −0.123 | −0.227 → −0.247 |
| | 26 | 0.21 % | 0.10 % | 0.09 % | 0.927 → 0.847 | 0.501 → 0.474 |
| E1-τ (β = 1) | 20 | 0.24 % | 0.10 % | **0.075 %** | −0.060 → −0.127 | −0.227 → −0.248 |
| | 26 | 0.23 % | 0.10 % | **0.077 %** | 0.927 → 0.838 | 0.501 → 0.470 |

`[inference]` The edit moves the two drafter inputs that lie downstream of it by **≤ 0.25 % of their natural variation** on teacher-forced states of unchanged texts — far too little to put the drafter off its training distribution. The τ loss of the P7′ edit (5.18 → 4.83 on DEV-EDIT) is therefore **not** a corruption of the drafter's input; it is a composition effect: a loop is the drafter's best case (τ ≈ 5.0 inside loops vs ≈ 4.6 elsewhere; the P7′ paired view had τ unchanged on the non-looper half, 4.57 → 4.56), so removing loop tokens lowers the pooled τ. The E1-τ selection shifts the clean-state inputs slightly less than the P7′ set (0.075 % vs 0.09 %) while removing no less of the loop direction on loop positions; whether that buys anything on the screen is the question of the three runs below — the probe predicts at most a small τ difference.

**The three screening runs** `[measured]` (`runs/p8/step1_arm.sh`, runs `p8_screen_{E1_b0p5_top64,E1_b1_tau64,E1_b0p75_top64}_greedy`; each 27 min of generation at 1,150–1,185 tok/s, cross-check true; the whole step took 1 h 39 min of GPU against an estimate of 1.5 h). Screen of P7′ (144 SELECT-FIT problems, cap 24,576, greedy, DSpark); the A0 and β = 1 rows are the P7′ runs:

| arm (greedy, 144) | pass | **forwards / solve** | vs A0 | loop share (loopers) | vs A0 | truncated | τ | loopers pass / trunc | non-loopers pass / trunc | total forwards | D53 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 (P7′) | 75 | 5,136 | — | 0.381 | 1.000 | 42 | 4.80 | 20 / 35 | 55 / 7 | 385,212 | reference |
| E1 β = 1 top-64 (P7′) | **85** | 4,768 | −7.2 % | 0.275 | 0.723 | **28** | 4.60 | **25** / 24 | **60** / 4 | 405,264 | the default arm |
| **E1 β = 0.5 top-64** | 83 | **4,738** | **−7.7 %** | 0.362 | 0.951 | 37 | 4.72 | 24 / 33 | 59 / 4 | 393,271 | **eligible (pass = 83) → E\*** |
| E1-τ (β = 1, τ-preserving columns) | 79 | 4,985 | −2.9 % | 0.357 | 0.938 | 36 | 4.69 | 21 / 30 | 58 / 6 | 393,821 | no (pass < 83) |
| E1 β = 0.75 top-64 | 79 | 5,107 | −0.6 % | 0.335 | 0.880 | 34 | 4.67 | 23 / 28 | 56 / 6 | 403,491 | no (pass < 83) |

Reading `[measured / inference]`: (i) *The β ladder is not monotone on this screen*: pass 75 (β = 0) → 83 (0.5) → 79 (0.75) → 85 (1) → 78 (3) → 66 (6); forwards per solve 5,136 → 4,738 → 5,107 → 4,768 → 5,232 → 6,747. A run-to-run spread of ± 3–4 problems and ± 4 % forwards between neighbouring arms is the noise floor of this screen (P58 batch composition, P68 evaluator timeouts; the P7′ random-direction control showed ± 4 %). The differences between β = 0.5, 0.75 and 1 are inside it. (ii) *β = 0.5 gets the pass gain without the loop-breaking*: it lowers the looper loop share by only 5 % (0.381 → 0.362; truncation 42 → 37) yet gains 8 problems (loopers +4, clean +4) at a total forward count 2 % above A0 — forwards per solve fall through the solved count, not through shorter or better-drafted answers (τ 4.72, the best of the edited arms). (iii) *E1-τ answers the τ question negatively*: its τ (4.69) is higher than the P7′ set's (4.60) only because it removes fewer loops (loop share 0.938 vs 0.723 of A0; exactly what the probe predicted — the drafter's inputs were never the problem), and it loses 6 problems against the P7′ set with *more* forwards per solve (+4.5 %). A τ-preserving column choice is not a forwards lever.

**D53 decision.** Exactly one new arm is eligible (β = 0.5 top-64, pass 83 = 85 − 2), and it has the lowest forwards per solve of the screen (4,738; the default arm's are 4,768): **E\* = E1 β = 0.5 top-64 (layers 17 + 18)** by the pre-registered rule. The margin over the default arm (−0.6 % forwards per solve, − 2 problems) is far inside the noise floor stated above, so this is a rule-based choice, not a measured superiority; the Step 2 frontier therefore carries E\* at all three budgets (the + 8,192 point is added, D55) next to the P7′ 8k points of the default arm, which remain in the table.

### 19.2 Step 2 — the frontier on DEV-EDIT (D52 / D55) `[measured]` (`runs/p8/step2_front.sh`, runs `p8_front_{A0,E1_b0p5_top64}_b{8192,12288,16384}`, `src/eval/frontier_score.py`, `report_assets/p8_frontier_dev_edit.png`)

Five runs with the fixed budget driver (chunks of 32; 1,054–1,117 tok/s; 14–20 min of generation each against a 20-min estimate; every run 18–24 min wall including evaluation; cross-check true on all 5; no retractions). The whole step took 1 h 47 min of GPU against 2–3 h estimated. E\* = E1 β = 0.5 top-64 (§19.1). Forwards per solve = Σ `spec_verify_ct` over all 150 problems / passes; the forced continuations are one extra prefill forward each (reported separately, D15).

| arm | B | pass | pass@1 | vs A0 no budget: Δ pp (fixed / broken) | **forwards / solve** | vs A0+B | total forwards | forced | τ pooled | truncated | tokens | tok/s | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | none (32k) | 93 | 0.620 | — | 3,738 | — | 347,596 | 0 | 5.18 | 29 | 1,799,632 | 1,192 | 1,510 s |
| A0 | 8,192 (P7′) | 92 | 0.613 | −0.7 (11 / 12) | 2,276 | — | 209,421 | 65 | 4.40 | 12 | 921,769 | 221 † | 4,178 s |
| A0 | 12,288 | 93 | 0.620 | 0.0 (5 / 5) | 2,710 | — | 252,071 | 52 | 4.63 | 11 | 1,167,860 | 1,117 | 1,046 s |
| A0 | 16,384 | **98** | 0.653 | +3.3 [−1.3, +8.0] (9 / 4) | 2,839 | — | 278,236 | 39 | 4.66 | 5 | 1,297,080 | 1,112 | 1,166 s |
| **E\*** | 8,192 | **97** | 0.647 | +2.7 (15 / 11) | **2,161** | **−5.1 %** | 209,644 | 67 | 4.37 | 9 | 916,140 | 1,064 | 861 s |
| **E\*** | 12,288 | **103** | **0.687** | +6.7 [0.0, +12.7] (16 / 6) | **2,444** | **−9.8 %** | 251,752 | 43 | 4.49 | 7 | 1,129,640 | 1,086 | 1,040 s |
| **E\*** | 16,384 | 102 | 0.680 | +6.0 [0.0, +12.0] (16 / 7) | 2,744 | −3.3 % | 279,914 | 34 | 4.56 | 4 | 1,276,327 | 1,054 | 1,210 s |

† the P7′ run made with the serial driver (P67). For reference the P7′ default arm at 8,192 (β = 1 top-64 + A1b-8192, batch-1 driver): 92 / 2,237.

**Paired, E\\*+B against A0+B on the same 150 problems:**

| B | pass E\\*+B vs A0+B | Δ pp [95 % CI] | fixed / broken | McNemar p | forwards / solve |
|---|---|---|---|---|---|
| 8,192 | 97 vs 92 | +3.3 [−3.3, +10.0] | 15 / 10 | 0.42 | 2,161 vs 2,276 (−5.1 %) |
| 12,288 | **103 vs 93** | **+6.7 [0.0, +13.3]** | **18 / 8** | **0.076** | 2,444 vs 2,710 (−9.8 %) |
| 16,384 | 102 vs 98 | +2.7 [−4.0, +9.3] | 15 / 11 | 0.56 | 2,744 vs 2,839 (−3.3 %) |

**D52 evaluation (pre-registered in full before any of these runs).** (a) *for some B, pass(E\\*+B) ≥ pass(A0+B) + 5 problems AND forwards/solve(E\\*+B) ≤ 1.05 × forwards/solve(A0+B)*: **B = 8,192: 97 ≥ 97 and 2,161 ≤ 2,390 → holds; B = 12,288: 103 ≥ 98 and 2,444 ≤ 2,846 → holds**; B = 16,384: 102 < 103 → not. (b) *some E\\* point dominates A1b-8192 (pass ≥ 97 at forwards/solve ≤ 2,618) or matches the A0 pass rate at ≤ 2,049*: **8,192: 97 at 2,161 → holds; 12,288: 103 at 2,444 → holds**. **D52 succeeds** → Step 3 (DEV-VAL) is run; B\\* = the smallest B satisfying (a) = **8,192** by the letter of D56, see the clarification below.

**Clarification of B\\* (appended before the DEV-VAL runs were viewed; D58).** D56 defines B\\* as the *smallest* B whose DEV-EDIT point satisfies D52 (a). That is 8,192, where the margin is exactly the threshold (+ 5 problems, McNemar p = 0.42, CI [−3.3, +10.0]), while 12,288 carries the real margin (+ 10 problems, p = 0.076, CI touching 0) and the larger forwards saving (− 9.8 %). The rule was written for a monotone case; taking the weakest qualifying point to DEV-VAL would confirm a coin flip. **Deviation D58: the DEV-VAL confirmation is run at B\\* = 12,288 — the budget with the largest DEV-EDIT pass margin among the qualifying ones — and, time permitting, also at 8,192 so that both qualifying points are seen once.** Nothing else in D56 changes.

What the table says `[measured / inference]`: (1) *The edit moves the frontier.* At every budget the edited model's point lies up-left of the original model's point at the same budget, and **E\\*+12,288 (0.687 at 2,444) dominates every A0 point**: the original model never exceeds 0.653 at any budget, and reaches 0.62 only at ≥ 2,710 forwards per solve. Against the P7′ lever, A1b-8192 (0.613 at 2,276), the edit + 12k budget gives **+ 7.3 pp for + 7.4 % forwards per solve**, and the edit + 8k budget gives + 3.3 pp for − 5.1 %. (2) *The review's reading is confirmed where it matters.* The P7′ default arm (β = 1) lost its whole pass gain at 8k (92 = A0+8k); β = 0.5 keeps + 5 there and the gain grows to + 10 at 12k and falls back to + 4 at 16k, where the budget itself already rescues the original model (98, its best point): the edit fixes long-thinking answers that the 8k budget cuts off (at 12k, 3 of the 18 fixed problems are A0 truncations and the median fixed answer is 2,000 tokens shorter under the edit), and the budget does part of the same job at 16k. (3) *The forwards still come from the solves.* Total forwards are equal to A0's at the same budget (251,752 vs 252,071 at 12k; 209,644 vs 209,421 at 8k): the edit converts failed attempts (47 vs 57 at 12k) into solved ones at the same forward budget; τ stays 3–4 % below A0's (4.49 vs 4.63) because it removes the drafter's best-case loops (§19.1). (4) *Noise.* The P58 / P68 noise floor of this testbed is a few problems per run (the A0 curve itself is not monotone: 92 → 93 → 98), so the 12k margin (p = 0.076) is suggestive, not conclusive — which is what the DEV-VAL run is for.

### 19.3 Step 3 — DEV-VAL once (D56 / D58) `[measured]` (`runs/p8/step3_devval.sh`, runs `p8_front_{A0,E1_b0p5_top64}_b12288_dev_val`, `src/eval/confirm_score.py`, `runs/p8/confirm_dev_val.json`)

**P69 (process).** The first Step 3 launch (15:22 UTC) was wrong: `step3_devval.sh` passed `--part dev_val` as two words while `step2_front.sh` compared its third argument with the one-word string, so the part stayed `dev_edit` and the chain started a **DEV-EDIT A0+8,192 run under the run id `p8_front_A0_b8192`** (a branch no script referenced). I noticed it three minutes later in the process list, killed the client and the server before any output existed, and deleted the partial directory; no number was produced or seen. The DEV-VAL branch of the driver script had not been smoked — the rule exists for exactly this. Fixed (both argument forms accepted, `P8_SMOKE=n` smoke of the path on 3 DEV-VAL problems: part `dev_val`, cross-check true), the run ids of DEV-VAL runs carry `_dev_val`, and the two log files of the aborted launch are kept in the repository. The DEV-EDIT artefacts of Step 2 were not touched (the E\\*+8,192 run directory is intact).

DEV-VAL (151 problems, greedy, DSpark, fixed driver, 24 min each; cross-check true), one look per arm at B\\* = 12,288 (D58):

| arm | B | pass | pass@1 | forwards / solve | total forwards | forced | τ pooled | truncated | tokens |
|---|---|---|---|---|---|---|---|---|---|
| A0 (§14.1) | none (32k) | 88 | 0.5828 | 4,679 | 411,733 | 0 | 5.18 | 35 | 2,132,546 |
| A1b-8192 = A0+8,192 (§14.2) | 8,192 | **91** | **0.6026** | **2,552** | 232,253 | 79 | 4.36 | 15 | 1,013,619 |
| A0 | 12,288 | 86 | 0.5695 | 3,332 | 286,593 | 66 | 4.55 | 13 | 1,302,926 |
| **E\\*** | 12,288 | **90** | 0.5960 | **3,137** | 282,300 | 59 | 4.44 | 9 | 1,253,453 |

Paired E\\*+12,288 vs A0+12,288: **90 vs 86, + 2.6 pp [− 3.3, + 8.6], 13 fixed / 9 broken, McNemar p = 0.52**; forwards per solve − 5.9 % (the solved answers take + 13,179 forwards for 4 more solves, the failed ones − 17,472 for 4 fewer failures; total 282,300 vs 286,593). Against A1b-8192: 90 vs 91 at 3,137 vs 2,552.

**D56 — not confirmed.** (a′) the DEV-VAL margin has the right sign but is + 2.6 pp, below half of the DEV-EDIT margin (+ 6.7 → 3.3 pp); the forwards condition holds (3,137 ≤ 1.05 × 3,332). (b′) the clause that held on DEV-EDIT (dominates A1b-8192) fails: the margin over the DEV-VAL A1b-8192 reference is − 0.7 pp (needs ≥ half of + 7.3) and 3,137 > 1.15 × 2,552. The original model's own DEV-VAL curve is not monotone in the budget either (91 at 8k, 86 at 12k, 88 without), and **A1b-8192 remains the best DEV-VAL point of this testbed**: 0.603 at 2,552 against the edit's 0.596 at 3,137.

`[inference]` The DEV-EDIT gain (18 fixed / 8 broken) is **the same size as the DEV-VAL noise** (13 / 9): on the second 150-problem sample the edit is + 4 problems, indistinguishable from zero, at a forwards saving that comes from the same mechanism (fewer failed attempts). Nothing is tuned after this look (D56). The phase decision is taken in §19.5.

### 19.4 Step 4 — editor sessions (D57; `P6_AUTHORISED=yes`, cap 20 USD)

**Harness (D57) and its validation before any paid session** `[measured]`. The loop kernel is CPU-only and holds no model; the session's only GPU job is the screen check, started orchestrator-side by `tools/loop_screen.sh` (export → SGLang + DSpark on the 48-problem SELECT-FIT subset → stock evaluator → score). Tests: `tests/test_loop_kernel.py` (4), the extension self-test with a loop cycle on the stub kernel (`node ext/wsp-editor/selftest.mjs`, 5 loop assertions), suite **93 passed / 10 skipped / 8 deselected** when the GPU is idle. *Model-free end-to-end smoke* (`tools/loop_e2e.py --session e2e_loop_screen --screen`, 12 min): the real kernel under bubblewrap, a patch that zeroes two columns of `layers.18.conv.out_proj` (4,096 values) → `wsp_check` → real screen → `eval_screen` charges it → submit. Screen of that edit: pass 24 / 48 against the reference 27, loop share 0.429 vs 0.294 (+46 %), 18 truncated vs 12, forwards per solve 5,140 vs 4,467 — flagged **destructive** (pass < 27 − 2), hence never an auto-submit candidate; an incidental observation: deleting two conv channels of layer 18 creates loops. The exporter was verified value by value against the expected bf16 result (§ "D57 harness"). *Shakedown session* `ed-loop-shakedown` (GLM-5.4, cap 1 USD, 1 check, 45 min): completed in **17 min, USD 0.46, 30 turns, 1 scored screen check, explicit submit**; its edit (598,016 values, rank-1 removal along `u_L` on six writers chosen by itself from `loop_info`) screened at 28 / 48, forwards per solve 4,296 (−3.8 % vs the reference 4,467), τ 4.75, loop share 0.419 (+42 %) — more loops, one more pass, a forwards difference inside the noise. `ext/wsp-editor/preflight_loop.sh`: **18 ok, 0 failed**. One kernel fix after the shakedown started (the reference's per-problem rows flooded the editor's 8,000-character stdout window; `screen_info` is compact now).

**Paid sessions.** Model `openrouter/openai/gpt-6.2-astra-pro`, thinking high, cap 6.5 USD, 3 checks and 120 min each; brief `runs/p8/editor/brief.md` (generated after Step 3: B\\* = 12,288, the DEV-EDIT point to beat = 103 / 150 at 2,444; no DEV-VAL number in it). One session at a time; each is inspected before the next is launched.

| session | model | wall | USD | turns | checks | submitted edit (by the editor's own description; values) | screen of the submitted edit: pass / forwards per solve | loop share (loopers) | τ | truncated |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (original model, same 48) | — | — | — | — | — | — | 27 / 4,467 | 0.294 | 4.75 | 12 |
| `ed-loop-shakedown` | GLM-5.4 | 17 min | 0.46 | 30 | 1 | rank-1 removal along `u_L` on six writers it chose itself from `loop_info` (598,016) | 28 / 4,296 (−3.8 %) | 0.419 | 4.75 | 12 |
| `ed-loop-1` | GPT-6.2 Astra Pro | 49 min | 3.04 | 24 | 3 | "attention-feedback attenuation" on layers 24 and 27 (v_proj + out_proj) plus a "soft current-token gate" in the layer-29 MLP (557,056) | 33 / 3,569 (−20.1 %) | 0.259 | 4.68 | 11 |
| `ed-loop-2` | GPT-6.2 Astra Pro | 49 min | 3.11 | 26 | 3 | rank-1 removal along `u_L` on the six writers of layers 27–29 (598,016) | **33 / 3,560 (−20.3 %)** | 0.304 | 4.53 | 8 |
| `ed-loop-3` | GPT-6.2 Astra Pro | 55 min | 3.94 | 34 | 3 | a constant subtraction along `u_L` in one column of layer 17's `w2` plus a loop-conditioned correction in the layer-18 MLP (198,656) | 30 / 3,812 (−14.7 %) | 0.191 | 4.36 | 8 |

All four sessions completed with explicit submits (no auto-submit, no budget or time abort); **USD spent 10.56 in total** (10.10 on the three paid sessions + the 0.46 shakedown; cap 20). Every session read the Step 2 artefacts and reinvented, without being told, a projection along the loop direction on writer columns (the P7′ recipe) or a variant of it.

**Evaluation of the submitted edits exactly like E\\*** (DEV-EDIT 150, B\\* = 12,288, same driver; `runs/p8/step4_eval.sh`; D57 rule):

| edit | pass | pass@1 | vs A0+12,288 (93 at 2,710): Δ pp [95 % CI] (fixed / broken), McNemar p | forwards / solve | vs E\\*+12,288 (103 at 2,444) | D57 |
|---|---|---|---|---|---|---|
| `ed-loop-2` (the best by screen) | 97 | 0.647 | +2.7 [−3.3, +8.7] (12 / 8), 0.50 | 2,661 (−1.8 %) | − 6 problems, + 8.9 % | **not accepted** |
| `ed-loop-1` | 91 | 0.607 | −1.3 [−7.3, +4.7] (9 / 11), 0.82 | 2,767 (+2.1 %) | − 12 problems, + 13.2 % | **not accepted** |
| for scale: E\\*+12,288 (closed form) | 103 | 0.687 | +6.7 [0.0, +13.3] (18 / 8), 0.076 | 2,444 (−9.8 %) | — | — |

Full screen of `ed-loop-2` (144 problems, cap 24,576, `runs/p8_screen_ed_ed-loop-2_greedy`): **75 / 144 at 5,468 forwards per solve (+ 6.5 % vs A0's 75 at 5,136)**, loop share 0.379 (= A0), 45 truncated (A0 42), τ 4.66 — against E\\*'s 83 at 4,738 (− 7.7 %).

`[inference]` **P70 — the 48-problem check cannot rank edits.** On the subset the best submitted edits scored 33 / 48 at − 20 % forwards per solve; on the full 144-problem screen the same edit is neutral (+ 6.5 % forwards, same pass count as A0), and on DEV-EDIT at 12,288 it is + 4 problems against the original model and − 6 against E\\*. Each editor picked its best of three edits on the same 48 problems, i.e. it selected on noise of ± 3–4 problems (the brief said so, but a best-of-3 choice is a selection nonetheless), and the subset's loopers-half is only 24 problems. An editor check that is meant to rank edits needs the whole screen (≈ 30 min of GPU per check) or several disjoint subsets; the closed-form E\\* was ranked on all 144. Within this budget the editor did not find an edit better than the five-minute closed-form construction; what it did find, twice, is the same mechanism (projection along `u_L` on late writers), which is independent evidence that the direction is the right one.

### 19.5 Decision (P8′)

1. *Does the loop edit move the pass@1-vs-forwards frontier under a thinking budget?* **On DEV-EDIT, yes** (pre-registered D52 met at B = 8,192 and 12,288): every edited point lies up-left of the original model's point at the same budget, and E\\*+12,288 (0.687 at 2,444) dominates all four original-model points and the P7′ lever A1b-8192 (+ 7.3 pp at + 7.4 % forwards / solve). **On DEV-VAL the sign is the same and the size is not resolved** (pre-registered D56 not met): + 2.6 pp [− 3.3, + 8.6] (13 fixed / 9 broken, p = 0.52) at − 5.9 % forwards / solve, against a required ≥ + 3.3 pp; A1b-8192 (0.603 at 2,552) remains the best held-out point of this testbed. Post hoc, pooled over both splits (301 problems, not a pre-registered test): + 4.7 pp [+ 0.3, + 9.1], 31 fixed / 17 broken, p = 0.06.
2. *What stands.* (i) **A1b-8192 is the only lever confirmed on held-out data** (− 45 % forwards / solve at + 2.0 pp, §14.7). (ii) The **loop-breaking edit is a training-free pass-rate lever** with a consistent sign on both splits (+ 6.7 pp DEV-EDIT, + 2.6 pp DEV-VAL at 12k; + 6.0 pp without a budget in P7′), cheap (one rank-1 removal on 64 columns of four matrices, 524,288 values, a 16-s export), control-validated (a random direction on the same columns does not do it), and independently rediscovered by an LLM editor that was given the directions but not the recipe. Its forwards saving is always the solves (total forwards equal to the original's at the same budget). (iii) The vocabulary direction on a block drafter stays closed (D37 / D39).
3. *What does not stand.* The edit as a replacement of the budget: on DEV-VAL, edit + 12k (0.596 at 3,137) is not better than the plain 8k budget (0.603 at 2,552). The τ-preserving column idea (the drafter's inputs are not the problem). The editor route at this check size (P70): three edits, none better than the closed-form arm on DEV-EDIT; USD 10.10.
4. *Recommendation.* Do not deploy the edit on this evidence. If the direction is pursued, the next measurement is fixed here so that it is not tuned: the frozen arms A1b-8192, A0+12,288 and E\\*+12,288 (β = 0.5 top-64, layers 17–18), T = 0.2 with n = 4 seeds (the SPEC §6.1 metric; every number in v2 is greedy), on DEV-VAL once — ≈ 2.5 h of GPU — promoted only if E\\*+12,288 beats A1b-8192 on pass@1 at ≤ 1.15 × its forwards / solve with a CI excluding 0. The project itself is **closed as a bounded programme**: P0′–P8′ are complete and no further phase is pre-registered.

### 19.6 Transfer note for DeepSeek-V4-Flash (D46, updated by P8′)

1. **Measure first, in the production logs** (no production change is made by the agent): (i) the share of requests hitting `max_tokens`; (ii) the loop share of those requests with the detector of `src/eval/loops.py` (1,024-token window, 8-gram repetition share > 0.5). On T3, 52–53 % of all generated tokens sat in truncated, looping answers.
2. **A thinking budget comes first.** On T3 it removed most loops by construction and gave the only held-out-confirmed saving (− 45 % forwards / solve at + 2 pp). Value a weight edit only where a budget is already in place and the remaining loss is pass rate.
3. **The loop-breaking procedure transfers as is**: own greedy corpus → D42 labels → Step 2 direction + writer scores (`src/gates/loop_directions.py`, model-agnostic hooks on the writer matrices) → screen with a random-direction control → **frontier A0+B vs edit+B for B ∈ {8k, 12k, 16k, none} in target forwards per solve** (the single-budget comparison of P7′ misread the result) → one held-out confirmation with a pre-registered bar. With a budget in place use β = 0.5 on layers 17–18 (it kept the pass gain at 8k where β = 1 lost it); without one, β = 1. Sizing for a 2.6B model: 2 layers × 2 writers × 64 columns.
4. **Expect the held-out gain to be about half the dev gain** (DEV-EDIT + 6.7 pp → DEV-VAL + 2.6 pp on 150 problems each; the run-to-run noise floor of the testbed is ± 3–4 problems per 150 from batch composition and evaluator timeouts). Budget the confirmation for that: at least 300 held-out problems or repeated seeds.
5. **The drafter is not the obstacle.** The edit moves the drafter's tap inputs by ≤ 0.25 % of their natural variation; τ falls by 3–6 % as a composition effect (removed loops were the drafter's best-case text), so value the edit in solves, not in tokens. DeepSeek-V4-Flash is untied with a 128k vocabulary and the same block size; nothing in the edit touches vocabulary-sized matrices.
6. **Do not rank edits on a small screen** (P70): a 48-problem check made three independent edits look like − 20 % when the full screen and DEV-EDIT showed 0 to − 4 %.

### 19.7 Tests, problems, deviations

Tests: `.venv/bin/python -m pytest -q` → **93 passed, 10 skipped, 8 deselected (heavy)** with the GPU idle (P8′ added `tests/test_budget_driver.py` 6, `tests/test_loop_kernel.py` 4); `node ext/wsp-editor/selftest.mjs` passes with the loop cycle (5 assertions). Problems of P8′: **P67** (budget driver serial + ids dropped → fixed, §19.0), **P68** (evaluator timeout flakiness near the 6-s limit: identical code graded TLE then pass), **P69** (unsmoked `--part dev_val` branch launched a DEV-EDIT job under a wrong id; killed at 3 min, nothing seen, §19.3), **P70** (the 48-problem editor check cannot rank edits, §19.4); a harness fix each for a missing import and a bytes-in-list assertion in a smoke, caught by the smokes. Deviations: **D58** (B\\* = the budget with the largest DEV-EDIT margin among the qualifying ones, not the smallest), the D55 / D57 clarifications (Step 4 runs whatever D52 says; B\\* defined when D52 fails), and the D57 model id written in OpenRouter's qualified form.
