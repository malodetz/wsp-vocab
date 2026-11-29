# Report: vocabulary editing without fine-tuning

Project: Weight-Space Programming on an LLM vocabulary (SPEC v1.1-en, 2026-11-27).
Executor: pi-agent orchestrator (model `glm-5.4`, provider `zai`). Hardware: MacBook Pro, Apple M5 Pro, 48 GB unified memory, macOS 27.2 (Darwin 23? — see §4), 655 GiB free disk at start.

Report language: English. Tags used throughout: `[measured]`, `[inference]`, `[hypothesis]`.
Nothing in this report is ever deleted; corrections are appended as new entries.

---

## 1. Status

| | |
|---|---|
| **Current stage** | **STOPPED after the pilot (user instruction 2026-11-29)**: Decision point written (§6b); queue paused; nothing else started |
| **Done** | E0.1–E0.6 (model, facts, LCB v6, splits, runner, corpora, M0 on DEV-VAL/DEV-EDIT/SELECT); E1 (sets, tests, saving potential, gate); E2 impl. + tests; E3 on TS-std-8 DEV-VAL: mean = M0 (0 emissions, H1 confirmed), last-first = M0 (KL_in 0.61), input-only = M0 (probes only matter), exp probes only (A9); E4: `stat` harms (−21.2 pp, input row), `stat-v2` frozen (A3); E5 harness + self-test + shakedown + dry run ed-glm-1 (aborted_time) |
| **Next** | A27 gain-safe finished at gate 1 (2/32 tokens, potential 0.13 % < 0.5 %, no generation). Queue paused; nothing until the user decides |
| **USD spent (OpenRouter)** | **34.80** (astra-1 2.03, fable-1 4.80, astra-2 9.96, fable-2 18.01); 90 USD stop untouched |
| **Gate state** | Pilot complete: ed-astra-2 completed (explicit submit); ed-fable-2 aborted_budget (auto-submitted, not an editor result); ed-astra-1 / ed-fable-1 aborted_watchdog (harness). No further sessions authorised |
| **Blockers** | none — `OPENROUTER_API_KEY` is now set (73 chars, verified non-empty, never printed) |
| **Last update** | 2026-11-29 14:10 UTC |

---

## 2. Main results

Summary of arms. Column "fitting" is mandatory (SPEC §7.5): arms with fitting never count towards the verdict "works without fine-tuning". **Reading rule (A8): every pass@1 / Δ / saving number carries its split in brackets — "(DEV-VAL)" means measured on DEV-VAL against `m0_dev_val`; only numbers marked "TEST" (or in the TEST-only columns after a TEST run) are TEST results. As of 2026-11-28 no arm has a TEST number.**

| Arm | Vocabulary | Weights / edit | Editor LLM | Fitting | pass@1 TEST | Δpass@1 vs M0 [95% CI] | saving_out | saving_vs_M0 | KL_in | emit_recall | emit_fp | Stage | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | original | original | — | no | — | — | — | 0 (ref) | — | — | — | E0 | — |
| A0 | original | original, "compact" prompt | — | no | — | — | — | — | — | — | — | E1 | — |
| mean | A | S0, mean | — | no | 0.4636 (DEV-VAL; = M0) | 0.0000 [0, 0] (DEV-VAL; 0 fixed / 0 broken; 0 new tokens emitted, all 151 texts identical to M0) | 0.0000 | 0.0000 | 5.67 | 0.00 | 0.0000 | E3 | `runs/mean_dev_val/` |
| exp | A | S1, exponential weights | — | no | — (generation stopped by user, A9; probes only) | — | — | — | 0.59 | 0.00 | 0.0000 | E3 | `runs/exp_dev_val/probes/` |
| last-first | A | S1 (e=E₀[t_k], u=E₀[t1], b=0) | — | no | 0.4636 (DEV-VAL; = M0) | 0.0000 [0, 0] (DEV-VAL; 0 fixed / 0 broken; 0 new tokens emitted) | 0.0000 | 0.0000 | 0.61 | 0.00 (exact tie with t1, see E3) | 0.0019 | E3 | `runs/lastfirst_dev_val/` |
| input-only | A, output masked | S0, mean rows | — | no | 0.4636 (DEV-VAL; = M0) | 0.0000 [0, 0] (DEV-VAL; masked output, 0 emissions) | 0.0000 | 0.0000 | 5.61 | 0.00 (masked) | 0.0000 | E3 | `runs/inputonly_dev_val/` |
| stat | A | S1, formula on activations | — | no | 0.252 (DEV-VAL) | -0.212 [-0.278, -0.146] (DEV-VAL; 0 fixed / 32 broken, p<1e-9) | 0.0015 | -0.081 | 6.21 | 0.28 (probes) / 0.62 in generation | 0.0002 | E4 | `runs/stat_dev_val/` |
| stat-v2 | A | S1, output/bias as `stat`, input e_a = E₀[t_k] (A3) | — | no | 0.3608 (DEV-VAL-fast, 97 eos problems; M0 on same 97: 0.6907) | −0.3299 [−0.4227, −0.2371] (DEV-VAL-fast; 0 fixed / 32 broken, p = 5e-10) | 0.0037 (A7 eos∩eos 83: 0.0041) | −0.345 (arm 1,313 tok/answer vs M0 976) | 0.61 | 0.28 (probes) / 0.63 in generation | 0.0002 | E4 | `runs/statv2_dev_val/` |
| stat-v2 (TS-gain-32) | A | S1, output/bias as `stat`, input e_a = E₀[t_k] | — | no | 0.1237 (DEV-VAL-fast, 97 eos problems; M0 on same 97: 0.6907) | −0.5670 [−0.6701, −0.4639] (DEV-VAL-fast; 1 fixed / 56 broken, p = 8e-16) | 0.0351 (A7 eos∩eos 29: 0.0309) | −1.98 (arm 2,910 tok/answer vs M0 976) | probes pending (A5) | — | — | E4 | `runs/statv2_gain32_dev_val/` |
| stat-rand | A | S1, random direction | — | no | — | — | — | — | — | — | — | E4 | — |
| ridge | A | S1, output closed-form fit, input from `stat` | — | **yes, closed form** | — | — | — | — | — | — | — | E4 | — |
| ed-glm-2 | A | S1, input rows = sub-token blends (GLM-5.4) | GLM-5.4 | no | 0.4742 (DEV-VAL-fast) | −0.2165 [−0.299, −0.134] (DEV-VAL-fast; 0 fixed / 21 broken) | 0.0040 | −0.219 | 0.326 | 0.286 (probes) / 0.742 in generation | 0.00021 | E5 | `runs/ed-glm-2_dev_val/` |
| ed-astra-2 | A | S1, input rows (sub-token/lexical blends + gate correction), 2 tokens disabled (GPT-6 Astra) | GPT-6 Astra | no | 0.4433 (DEV-VAL-fast) | −0.2474 [−0.3402, −0.1649] (DEV-VAL-fast; 0 fixed / 24 broken) | 0.0034 | −0.233 | 0.495 | 0.286 (probes) / 0.646 in generation | 0.00021 | E6 | `runs/ed-astra-2_dev_val/` |
| ed-fable-2 | A | S2 body edit (MLP layers 0–3 + norm 31), auto-submitted after budget abort (Claude Fable 5.2) — **not an editor result** | Claude Fable 5.2 | no | 0.1546 (DEV-VAL-fast) | −0.5361 [−0.6392, −0.4330] (DEV-VAL-fast; 1 fixed / 53 broken) | 0.0042 | — | 13.27 | 0.378 (probes) / 0.814 in generation | 0.00009 | E6 | `runs/ed-fable-2_dev_val/` |
| R1–R6 | A | S0/S1/S2 | pilot winner | no | — | — | — | — | — | — | — | E7 | — |

Conclusions (2026-11-29 05:58 UTC; DEV-VAL or DEV-VAL-fast as labelled; TEST/A0/E7/E8 suspended by the user, A13):
1. `[measured]` M0 (Qwen3.5-4B text backbone, non-thinking, greedy, 4,096-token limit): pass@1 **0.4636** on DEV-VAL (70/151; **0.6907 on the 97-problem eos subset**), 0.56 on DEV-EDIT; 36 % of DEV-VAL answers truncated; **75 % of output tokens are prose**.
2. `[measured]` Saving potential is small (H0 confirmed): TS-std-8 0.18 %, TS-std-32 0.24 %, TS-gain-32 3.65 %, TS-gain-128 5.36 % of output tokens on DEV-VAL; the tokenizer merges `(` with the next character, so stdlib "name(" idioms are rare at token level. Realised saving of every TS-std-8 arm: 0.09–0.42 %.
3. `[measured]` **H1 confirmed**: tied `mean` rows are never emitted; `last-first`/`exp` (input E₀[t_k], output E₀[t1]) are never emitted either (exact tie with t1) — all identical to M0, harmless, useless.
4. `[measured]` **H3 refuted**: the formula arms `stat` (−21.2 pp) and `stat-v2` (−33.0 pp on DEV-VAL-fast) harm — their output row works (use_rate 0.63) but the merged token's input representation does not carry the sequence's effect; continuations derail immediately. **stat-v2-safe** (3 tokens kept by a SELECT top-1 rule, 5 disabled) is the best no-LLM arm: 0.629 vs 0.691 (−6.2 pp, CI [−11.3, −2.1], 0/6), use_rate 0.20.
5. `[measured]` **Editors (GLM-5.4, GPT-6 Astra) reach a common input-role floor (KL_in ≈ 0.48 on DEV-EDIT) with input-rows-only patches and still harm generation** (0.474 and 0.443 vs 0.691; 0 fixed / 21–24 broken); both are bounded by stat-v2-safe on pass@1. Raising emission increases spurious emissions and lowers mini results. The one measured S2 body edit (Fable, auto-submitted after a budget abort) was destructive (0.155, KL_in 13.3, side effects). H4: input-role gain real, practical gain refuted; H5: new rows alone insufficient, body-edit necessity untested (Decision point §6b).
6. `[measured]` Harness: the v1.4 harness works end to end (sandboxed kernel, two-phase mini, forward accounting that stopped a 5 M-token sweep at 300 units, auto-submit, watchdog at 38 GB); it cost two paid sessions to the earlier 30 GB watchdog (P20/P22) and one S2 route to the P24 bug before those were fixed. 34.80 USD spent in total.
7. Nothing was measured on TEST (suspended); the ridge arm was dropped (A16).

---

## 3. Hypotheses

| ID | Hypothesis | Status | Evidence | Links |
|---|---|---|---|---|
| H0 | Saving potential on LCB is small: 8–128 new tokens → output tokens drop by a few percent | **confirmed** (E1) | Potential output saving on DEV-VAL: TS-std-8 0.18 %, TS-std-32 0.24 %, TS-gain-32 3.65 %, TS-gain-128 5.36 %; M0 output is 75 % prose | `runs/e1_saving/metrics.json`, `runs/e2_tok_tests/metrics.json` |
| H1 | Tied weights + mean init → model almost never emits a new token | **confirmed** (emit_recall 0.00 on 276 probes; 0 emissions in 151 DEV-VAL answers) | `runs/mean_dev_val/` |
| H2 | Mean init breaks the input role: continuation distribution after a new token differs from the original | **confirmed for the `stat` input row** (KL_in 6.2 at the first position, pass@1 −21 pp); mean/exp/last-first/input-only pending | `runs/stat_dev_val/` |
| H3 | A fixed formula on activation statistics (no LLM) delivers most of the effect | **refuted** for `stat` (−21.2 pp) and `stat-v2` (−33.0 pp on DEV-VAL-fast): the output role fires (use_rate 0.63) but continuations after a merged token derail; ridge pending | `runs/stat_dev_val/`, `runs/statv2_dev_val/` |
| H4 | The LLM editor adds gains on top of the H3 formula | **partly confirmed on the input-role metric (KL_in 0.326/0.495 vs stat-v2 0.609 on DEV-VAL), refuted as a practical gain (pass@1 0.474/0.443 vs stat-v2-safe 0.629)** | `runs/ed-glm-2_dev_val/`, `runs/ed-astra-2_dev_val/`, §6b |
| H5 | Editing only the new rows is enough; body edits not needed | **refuted (new rows alone: every emitting patch harms); body-edit necessity indeterminate (one destructive unvalidated attempt; Astra's S2 checks lost to P24)** | §6b |
| H6 | The effect is unstable across editor sessions | open | — | — |
| H7 | The editor without a solver reaches the `ridge` level on the output role | open | — | — |

---

## 4. Setup

### 4.1 Environment (measured 2026-11-27, `[measured]`)

| Item | Value |
|---|---|
| OS | macOS (Darwin 27.2.0, arm64), Apple M5 Pro, 48 GB RAM |
| Disk free at start | 655 GiB |
| Default `python3` | 3.14.5 (Homebrew) — **no MLX/numpy installed** in it |
| Python interpreters available via `uv` | CPython 3.11.15, 3.12.13, 3.13.13, 3.14.5 |
| `uv` | 0.11.14 |
| git | 2.54.0 |
| node / pi | node v26.10.0; pi 1.6.1 (install root `~/.pi/agent/install/releases/1.6.1`) |
| Orchestrator model / provider | `glm-5.4` / `zai` (from `PI_MODEL`, `PI_PROVIDER`) |
| Docker | CLI 29.5.2 present, **daemon not running** |
| `OPENROUTER_API_KEY` | **not set** (checked in the inherited environment and in a login shell; value never printed) |
| HF cache | 17 GB present; `Qwen/Qwen3.5-4B` not cached |

**E0.1 additions** (`[measured]`): project venv `.venv` = CPython 3.13.13; mlx 0.32.5, mlx-lm 0.32.2, numpy 2.5.5, tokenizers 0.23.3, transformers 5.24.1, datasets 5.2.0, matplotlib 3.11.2, pytest (full list in `requirements-lock.txt`). Base model: `Qwen/Qwen3.5-4B` @ HF revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, converted with the SPEC command (no `-q`) → `models/qwen35-4b-bf16/` (8.41 GB weights, two bf16 shards), made read-only (`chmod -R a-w`). Canonical `base_sha256 = 61d953cd6e4ceed9120664e743ffa91ae76c77aa405d07b5c318b3548febbba2` (sha256 over the two weight shards' sha256 lines); per-file manifest in `models/qwen35-4b-bf16/SHA256SUMS` and `runs/e0_convert/base_sha256.txt`.

### 4.2 Model facts (SPEC §3.4 checks)

Final values (E0.2, `src/model/facts.py`, output `runs/e0_facts/facts.json` + `summary.txt`) `[measured]`:

| # | Check | Result | How verified |
|---|---|---|---|
| 3.4.1 | Vocab size V, embedding dim d, parameter count | **V = 248,320** rows (248,044 BPE + 26 added = 248,070 used → **250 padding rows**, which are *not* zero: max abs 0.064, vs mean abs 0.010 for used rows), **d = 2,560**, **4,205,751,296 params** in 426 tensors: embedding 635.7 M (15.1 %), linear-attn 1,011.4 M, MLP 2,264.9 M, full self-attn 293.6 M, norms 0.17 M. 32 layers = 24 GatedDeltaNet + 8 full attention; dense MLPs (intermediate 9,216); 16 Q-heads / 4 KV-heads, head_dim 256; M-RoPE interleaved, `partial_rotary_factor` 0.25, θ = 1e7; context 262,144; bf16. HF checkpoint is a **VLM** (`Qwen3_5ForConditionalGeneration`) + `mtp` head; only the text backbone was converted | `config.json`, `model.safetensors.index.json`, `mlx.utils.tree_flatten` |
| 3.4.2 | Tied output/input embeddings? bias? | **Tied**: `logits == h @ Eᵀ` exactly in bf16 (max abs diff 0.0; 0.061 when one path is recomputed in fp32 — bf16 rounding). No `lm_head` tensor or attribute, no output bias, `attention_bias = false` | index + numeric check in `facts.py` |
| 3.4.3 | Tokenizer type, merge table, special tokens | **Byte-level BPE** (all 256 GPT-2 byte chars present; ByteLevel pre-tokenizer/decoder), NFC normalizer, **247,587 merges**, 26 added tokens of which **14 are `special=True`** (`<|endoftext|>` = pad, `<|im_start|>`, `<|im_end|>` = eos (ID 248046), vision/box/quad tokens); the other 12 (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`, 5 FIM tokens) are added but not special-flagged → the tokenizer patch must treat **all IDs ≥ 248,044** as boundaries. mlx-lm's tokenizer and HF `tokenizers` agree on a sample | `tokenizer.json` |
| 3.4.4 | Std-lib names already single tokens (with / without leading space) | 100 of 290 `sys.stdlib_module_names` (Python 3.13) are single tokens (102 with leading space); the multi-token ones are mostly `_underscore` modules. Builtins (`max`, `len`, `print`, `range`, `int`…) are single tokens. **Compound expressions are not**: `def main():` 3, `import sys` 2, `sys.stdin.readline` 3, `heapq.heappush(` **6** (5 with space; `heapq` alone = `heap`+`q`), `heapq.heappop(heap)` 7, `itertools.combinations(` 5, `bisect.bisect_left(` 7, `collections.Counter(` 3, `map(int, input().split())` 7, `n, m = map(int, input().split())` **11**, `if __name__ == "__main__":` **9** | `facts.py` probes (full table in `summary.txt`) |
| 3.4.5 | `release_v6` composition; which slice gave 55.8 | README (HEAD 2025-07-15): **1055 problems, May 2023 – Apr 2025** ✓ (= union of `test.jsonl`…`test6.jsonl`). Loaded with the stock loader: **1055** problems, `contest_date` 2023-05-07 … 2025-04-06; platforms leetcode 444 / atcoder 602 / codeforces 9; difficulty easy 322 / medium 383 / hard 350; 444 have starter code (LeetCode). `question_id` is a string; up to 13 problems share one date. **55.8**: the Qwen3.5-4B column of the model card's "Benchmark Results → Language" table (HF revision `851bf6e`); the card states neither mode nor sampling; the comparison columns are *Thinking* models → `[inference]` thinking mode (the model's default). Our M0 is non-thinking + greedy, so a lower value is expected. HF dataset revision `0fe84c39`; LCB commit `28fef95` | `data/lcb_raw/LiveCodeBench/README.md`, `load_code_generation_dataset("release_v6")` in `.venv_lcb`, model card |
| 3.4.6 | Generation speed; estimated TEST duration | **Decode 30.3 tok/s** (mean = median; the stock `mlx_lm` loop gives 30.5 — the model is memory-bandwidth-bound; our loop yields byte-identical token IDs to `mlx_lm.stream_generate` over 120 steps), prefill ≈ 0.29 s per problem (≈ 1,900 tok/s; first call 0.97 s incl. compile). On 8 SELECT problems (`runs/e0_speed/`): mean answer 636 tokens (median 475, max 1,646 of 2,048), 0 % truncated, 100 % ended with eos, 100 % parses, **0 IDs ≥ 248,070 emitted** (no padding-row emission, cf. F7). ≈ 21 s/problem → estimates: TEST 402 ≈ **2.3 h** (harder slice → up to ~3 h), DEV-VAL 151 ≈ 0.9 h, SELECT 352 ≈ 2 h, DEV-EDIT 150 ≈ 0.9 h | `src/eval/runner.py --run-id e0_speed --part select --limit 8` |

Reasoning switch: `tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)` is accepted and appends the empty `<think>\n\n</think>\n\n` block (IDs 248068, 271, 248069, 271); `enable_thinking` occurs in `chat_template.jinja` `[measured]`.

### 4.3 Data splits (SPEC §4), frozen 2026-11-27 — `data/splits.json` `[measured]`

Order `(contest_date, question_id)`; boundaries at whole contest dates so the stock evaluator's inclusive `--start_date/--end_date` reproduce each part exactly (U18). Generation-side copies without private tests: `data/<part>/problems.jsonl`, `data/<part>/ids.txt` (gitignored); the evaluator loads tests from the HF cache itself.

| Part | Size | Dates | LeetCode / AtCoder / CF | easy / medium / hard | Stock evaluator filter |
|---|---|---|---|---|---|
| SELECT | **352** (target ~355) | 2023-05-07 … 2024-01-20 | 164 / 179 / 9 | 124 / 149 / 79 | `--end_date 2024-01-20` |
| DEV-EDIT | **150** | 2024-01-27 … 2024-05-18 | 67 / 83 / 0 | 54 / 54 / 42 | `--start_date 2024-01-27 --end_date 2024-05-18` |
| DEV-VAL | **151** | 2024-05-25 … 2024-08-25 | 60 / 91 / 0 | 46 / 53 / 52 | `--start_date 2024-05-25 --end_date 2024-08-25` |
| TEST | **402** (target 400) | 2024-08-31 … 2025-04-06 | 153 / 249 / 0 | 98 / 127 / 177 | `--start_date 2024-08-31` |

TEST is the hardest slice (44 % hard problems) — expected for the newest contests. Tests: `tests/test_splits.py` (disjoint, union = 1055, time-ordered, no shared date, files consistent, no private tests in generation copies).

### 4.4 Evaluator install (`.venv_lcb`)

`lcb_runner` installed `--no-deps` from `data/lcb_raw/LiveCodeBench` @ `28fef95`; deps: torch 2.15.0 (CPU), **datasets 3.6.0 (pinned `<4`)**, pydantic, annotated-types, pebble, numpy, tqdm (`requirements-lcb-lock.txt`). Why pinned: `datasets ≥ 4` refuses script-based datasets and LCB's `load_code_generation_dataset` passes `trust_remote_code=True` to the script-based `livecodebench/code_generation_lite` (P5).

### 4.5 How generated code is evaluated (stock path, verified by reading the code)

`custom_evaluator.py` takes `[ {"question_id": str, "code_list": [str, …]} ]`, sorts it by `str(question_id)` exactly like the benchmark, and **uses `code_list` strings as-is** (`insert_output(custom_output, custom_output)`) — it does *not* run `extract_code`. Therefore our runner applies the stock extraction rule itself (`lcb_runner.utils.extraction_utils.extract_code` with `LMStyle.OpenAIChat`: content between the last two ``` lines; fewer than two ``` lines → empty code) and stores both raw text and extracted code. The stock generation prompt is used verbatim: system = `SYSTEM_MESSAGE_GENERIC`, user = `get_generic_question_template_answer(question)` (`lcb_runner/prompts/code_generation.py`). Stock evaluation parameters: `--num_process_evaluate 12 --timeout 6` (per-test `signal.alarm`, global `(6+1)·n_inputs+5` s).

### 4.5b Editor models (SPEC §8.2) — verified 2026-11-27 from the live `/api/v1/models` response and pi's key-filtered catalogue `[measured]`

| Editor | OpenRouter ID (exists) | pi model id | Context / max out | USD per M tokens: prompt / completion / cache read / cache write | Estimated cost of a 72-turn session like the shakedown (88.8k in, 2.07M cached, 46k out, ≈135k cache-written) |
|---|---|---|---|---|---|
| GPT-6 Astra | `openai/gpt-6-astra` ✓ (not 6.2) | `openrouter/openai/gpt-6-astra` | 1.05 M / 128 k | 10 / 50 / 1 / 12.5 | ≈ 0.89 + 2.07 + 2.30 + 1.7 ≈ **7.0 USD** |
| Claude Fable 5.2 | `anthropic/claude-fable-5.2` ✓ | `openrouter/anthropic/claude-fable-5.2` | 1.0 M / 128 k | 8 / 40 / 0.2 / 10 | ≈ 0.71 + 0.41 + 1.84 + 1.35 ≈ **4.3 USD** |
| GLM-5.4 | own provider (`zai/glm-5.4`), no price in pi's catalogue → ledger usd = 0 (D1) | `zai/glm-5.4` | — | — | 0 |

`batch` variants exist (half price) but are asynchronous and not usable for interactive sessions; not used. Prompt caching: OpenRouter reports `cache_read`/`cache_write` tokens in usage (pi records them in the ledger); OpenAI's cache *write* price (12.5 USD/M) is the main cost driver of long sessions — one reason to keep tool outputs compact. Both IDs are visible to this key (`pi --list-models`). The public response is saved in `runs/e6_pilot/models_public.json`.

### 4.6 Deviations from SPEC

_See §9 (single list, kept there)._

### 4.7 Frozen auxiliary corpora (SPEC §4) `[measured]`

| Corpus | File | Content | sha256 |
|---|---|---|---|
| CODE-AUX (stdlib part) | `data/code_aux_stdlib.jsonl` | 556 `.py` files of the Python 3.13.13 standard library (`sys.base_prefix/lib/python3.13`, excluding `site-packages`, `test*`, `idlelib`, `lib2to3`, `tkinter`, `__pycache__`), 10.6 M chars | in git; M0 answers on SELECT appended at E0.6 |
| CONTROL | `data/control.jsonl` | 200 short non-code texts: 50 English + 50 Russian Wikipedia paragraphs (200–560 chars), 50 JSON (53–165 chars), 50 number strings (6–198 chars); 0 texts contain code keywords | `cd16b4578ae25afe00cf09eb8ad9a79870bcad49ea2d346e835a533feb2babc4` |

---

## 5. Results by stage

Plots go to `report_assets/` as PNG. Every number links to `runs/<run_id>/`.

### E0. Environment and baseline
_In progress._
- [x] E0.1 venv + MLX stack, conversion to `models/qwen35-4b-bf16`, sha256 of the base weights — **done 2026-11-27**, see §10
- [x] E0.2 fact checks 3.4.1–3.4.3 + reasoning-mode switch name — **done**, `runs/e0_facts/`
- [x] E0.3 LiveCodeBench v6: composition (3.4.5), evaluator format; splits frozen in `data/splits.json` — **done 2026-11-27** (SELECT 352 / DEV-EDIT 150 / DEV-VAL 151 / TEST 402)
- [x] E0.4 std-lib single-token check (3.4.4) — **done** (folded into E0.2, same script)
- [x] E0.5 speed (3.4.6), TEST duration estimate; CODE-AUX and CONTROL collected and frozen — **done 2026-11-27** (`runs/e0_speed/`, `data/code_aux_stdlib.jsonl`, `data/control.jsonl`)
- [x] E0.6 M0 on SELECT / DEV-EDIT / DEV-VAL (answers saved) — **done**: DEV-VAL 0.4636 (70/151, `runs/m0_dev_val/`; 2,048 reference 0.4305), DEV-EDIT **0.56** (84/150, 32 % truncated, 25 % empty code, `runs/m0_dev_edit/`), SELECT 352 answers (`runs/m0_select/`, generation only)
- [ ] E0.7 M0 on TEST (one run); gate (pass@1 in [15%, 90%])

**M0 on DEV-VAL, 4,096-token limit (`runs/m0_dev_val/`, stock evaluator under Seatbelt)** `[measured]`: pass@1 **0.4636** (70/151); by difficulty easy 36/46, medium 27/53, hard 7/52; by platform AtCoder 41/91, LeetCode 29/60. Truncated 54 (3 pass), not truncated 97 (67 pass = 0.691), empty code 44 (0 pass). Output tokens: mean 2,092, median 1,375; **passing answers mean 916 tokens, failing answers mean 3,108** — the model either solves quickly or writes long prose without ever producing code. 98 % of answers parse. 0 IDs ≥ 248,070 emitted. Wall time 3.4 h of generation (shared with the shakedown for part of it). Raising the limit 2,048 → 4,096 moved pass@1 by +3.3 pp and truncation only from 45 % to 36 % `[inference]` the long tail is intrinsic to non-thinking behaviour on hard problems; the TEST limit stays 4,096 (D10).
- [ ] E0.7 M0 on TEST (one run); gate (pass@1 in [15%, 90%])

### E1. Saving potential (no weight edits)
_**Done 2026-11-27** (token sets, tests, potential); A0 control pending (GPU)._
- [x] `src/tok/select.py` (§5.3) with D13 (f_in on problem text), D14 (must occur in code), D20 (≥ 50 % of answer occurrences inside fenced code), std expressions ranked in their own family (TS-std = highest G *among std expressions*, SPEC §5.3); sets frozen in `runs/e1_select/` (`selection_all.json` has all 128 picks with G, f_in, f_out).
- [x] Tokenizer tests on the four real sets: `runs/e2_tok_tests/metrics.json` — all invariants hold; greedy vs optimal lost saving on SELECT prompts: 0 / 1 / 0 / 156 tokens.
- [x] Potential saving by actual re-tokenisation (`runs/e1_saving/metrics.json`), see table below.
- [ ] Control A0 (compact prompt) on DEV-VAL — GPU queue
- [x] **Gate: TS-std-32 potential output saving = 0.24 % < 2 % → TS-gain becomes the main set; the experiment continues as a test of the mechanics.**

**M0 answers on SELECT (`runs/m0_select/`)** `[measured]`: 352 answers, 635,325 output tokens, **code 25.4 % / prose 74.6 %** (inside vs outside ``` fences), median answer 990 tokens, median code block 247 tokens, 291/352 answers contain code; mean 1,809, p90 = 4,096 (29 % truncated), 23.6 % empty code. DEV-VAL: code 28.2 %.

| Set | m | texts (first 8) | DEV-VAL potential output saving | DEV-VAL potential input saving | SELECT output (optimal DP) |
|---|---|---|---|---|---|
| TS-std-8 | 8 | `` ` = int(next` ``, `` ` in range(` ``, `` ` = int(input` ``, `` ` = set()\n` ``, `` ` = iter(input` ``, `` ` max(0,` ``, `` `        print("` ``, `` ` = max(max` `` | **0.18 %** | 0.00 % | 0.20 % (0.20 %) |
| TS-std-32 | 32 | + `` ` = float('` ``, `` `() -> None:` ``, `` ` = input().` ``, `` ` (sum` ``, `` ` in range(len` `` … | **0.24 %** | 0.00 % | 0.28 % (0.28 %) |
| TS-gain-32 | 32 | `0000`, `:\n`, `    #`, `)\n`, ` + 1`, `        #`, ` = 0`, `00`, ` 1\n`, `):\n`, ` from 0 to`, ` for i in range`, `]\n`, ```` ```python\n ````, ` = sys.stdin.read`, ` for _ in range`, ` __name__ ==`, ` == 0`, ` = []\n`, `def solve():\n` … | **3.65 %** | 2.04 % | 4.22 % (4.22 %) |
| TS-gain-128 | 128 | wider | **5.36 %** | 3.20 % | 6.60 % (6.67 %) |

Reading `[measured]`: the std sets are *correct* competitive-programming idioms but tiny levers — the model's output is three-quarters prose and the code it writes is short, so 32 idioms save 0.24 % of output tokens. The gain sets reach a few percent because they also capture code-adjacent fragments (`    #`, `):\n`, ` = 0`, ` + 1`, comments) and some prose connectors that pass the in-code filter. Tokenizer finding behind this: the BPE merges `(` with the *following* character (`(x`, `("`, `(*`, `(input`, `()`), so "name + `(`" is not a stable token-level sequence — the string `print(` occurs 240× in M0 SELECT answers but the token pair (`print`, `(`) 0×; only sequences counted on real token IDs are meaningful (which the selection does).

### E2. Tokenizer patch and wrapper
_Implementation and all tests done; full-length identity pending GPU._
- [x] `src/tok/patch.py` (§5.1): new IDs at V+i, trie-based greedy longest-match, boundaries = all added tokens (IDs ≥ 248,044), expansion, old-token length, optimal DP replacement for the §5.4 comparison, save/load.
- [x] §5.4 unit tests `tests/test_tok_patch.py` (7 tests: IDs/sequences, m=0 byte-identical, round-trip + non-increasing length on SELECT/CODE-AUX/CONTROL/synthetic incl. tabs, CRLF, Cyrillic, combining chars, emoji, JSON, escapes, special-token look-alikes; boundaries never crossed; save/load; greedy vs optimal; wrapper). All green.
- [x] `src/model/patched.py` (§6.1–6.2): `PatchedEngine` keeps new rows outside the base model (S0: `E_new` tied; S1: `E_in_new`, `U_new`, `b`; S2: sparse body deltas on an in-memory copy); old-token length limit (D12).
- [x] `src/model/build_patch.py` + `inits` (§6.3 mean / exp / last-first) and §6.4 patch format (manifest, delta.safetensors, tokens.json).
- [x] Identity test `src/model/identity_test.py` → `runs/e2_identity/metrics.json`: **max |Δlogits| = 0.0 (bf16) on 20 prompts; 50/50 identical token sequences (6,325 tokens)** at 128-token prefixes while sharing the GPU with M0.
- [ ] Full-length identity (2,048-token texts, 50 SELECT problems) at the E2 gate
- [ ] Full-scale §5.4 run with the selected sets (`src/tok/tok_tests.py`), incl. greedy-vs-optimal lost saving on SELECT
- [ ] Gate: all green before E3

### E3. Static initialisations
_Done for TS-std-8 on DEV-VAL (mean, last-first, input-only generated; exp probes only per A9); best/worst → TEST suspended by A13._
- [x] **`mean` (S0) on DEV-VAL (`runs/mean_dev_val/`)** `[measured]`: pass@1 **0.4636 = M0** (0 fixed / 0 broken; all 151 texts identical to M0); **0 new tokens emitted**; saving 0. Probes (276, all greedy0): emit_recall **0.00**, calib_out 13.7 (per token 11.9–17.2), emit_fp 0, KL_in 5.67 at the first position after the token (top-1 agreement 0.04), 0.73 over the next 8; drift 0. Side effects: CONTROL NLL Δ 0, rows untouched. **H1 confirmed** exactly as derived in SPEC §2 (the mean row's logit is ≈ e^13.7 below the sequence's log-probability, so it never wins greedy decoding); H2 visible in the probes (KL_in 5.7) but unrealised in generation because the token never enters the prompt. A7 subset (97 eos∩eos problems): out_tokens 94,685 = M0, saving 0.
- [x] **`last-first` (S1) on DEV-VAL (`runs/lastfirst_dev_val/`)** `[measured]`: pass@1 **0.4636 = M0** (0 fixed / 0 broken), **0 new tokens emitted**, saving 0; CONTROL NLL +0.0052 (the new token is a probability twin of t1), rows untouched, masked equivalence exact. Probes: calib_out 1.40 (mean: 13.7), emit_recall 0.00, emit_fp 0.0019 (6 positions; bf16 ties), **KL_in 0.61** at the first position (mean 5.67, stat 6.2), top-1 0.84, next-8 KL 0.42; per token KL_in 0.10–0.13 for the ` = int(…` family, 1.2–2.6 for ` in range(` / ` = set()\n` / ` max(0,`. `[inference]` The input row E₀[t_k] is a far better stand-in for the whole sequence than the mean row. The output row E₀[t1] with b = 0 reproduces t1's logit *exactly* (`h·E₀[t1]`), so the new token ties with t1 at every greedy position and argmax keeps the lower index → recall 0; any b > 0 would emit the new token wherever t1 is greedy, i.e. also at the 8,180 other ` =` contexts → the recall/FP trade-off cannot be solved by a bias alone.
- [x] **`input-only` (S0 mean rows, output masked) on DEV-VAL (`runs/inputonly_dev_val/`)** `[measured]`: pass@1 **0.4636 = M0** (0 fixed / 0 broken), 0 emissions (masked: calib_out ≈ 10,013 = the −10⁴ mask), CONTROL NLL Δ 0.0 (masked tokens take no mass), rows untouched, masked/no-input equivalence exact. Probes: **KL_in 5.61** at the first position (identical to `mean`: same input row), top-1 0.04, next-8 KL 0.73. `[measured]` The generation test of this arm is vacuous on LCB: the eight idioms occur **0 times in the DEV-VAL prompts** (f_in = 0), so the input role is never activated during generation and the texts are identical to M0; the input-role effect is visible only in the teacher-forced probes (H2 confirmed for the mean row: KL_in 5.6, top-1 agreement 4 %).
- [x] **`exp` (S1) — probes only on DEV-VAL (`runs/exp_dev_val/probes/`; generation stopped by user after 16/151 problems, A9, run marked `stopped_by_user`, partial outputs not evaluated)** `[measured]`: calib_out 2.54, emit_recall 0.00, emit_fp 0 (0 of 315,869), KL_in 0.59 at the first position (top-1 0.83), next-8 KL 0.30; per token KL_in 0.08–0.12 for the ` = int(…`/` = iter(input` family, 1.2–2.6 for ` in range(` / ` = set()\n` / ` max(0,`. `[inference]` The exp input row (weights ∝ e^{2i}, end-heavy) is close to E₀[t_k] and behaves like `last-first`; its output row (start-heavy) is close to E₀[t1] and does not win greedy decoding.

### E4. Formula without LLM and the linear ceiling
_Not started._  ← **Correction (2026-11-28, A8): this heading and line are a stale duplicate left behind by the 2026-11-27 E1 edit; the real E4 section follows immediately below. Kept for history, please ignore.**

### E4. Formula without LLM and the linear ceiling
_In progress (stat + controls computed; ridge re-queued with D22; DEV-VAL runs queued)._
- [x] `src/baselines/collect_select.py` → `runs/e4_collect/` (855,475 positions, 617 occurrences of the 8 sequences in SELECT prompts+M0 answers; h fp32, lse, argmax, logit of each t1 at every position; 397 s).
- [x] `src/baselines/stat.py` — **frozen before any DEV-VAL measurement** (`runs/e4_stat/stat_std8.json`): u_a = α(μ⁺−μ⁻) + E₀[t1], α = 1/mean_pos[h·(μ⁺−μ⁻)] (all projections positive → non-degenerate), e_a = E₀[t_k] + δ (D19), b = 0, scope S1, 40,968 values.
- [x] Controls: `stat-rand` (random direction of the same norm, same α rule — first run had 6/8 rows degenerate because my α rule zeroed negative projections; fixed, rerun queued), `stat-perm` (rows permuted between tokens).
- [ ] `ridge` (SPEC §6.6): first attempt needed ≈ 144 M tokens of prefill (≈ 20 h) because the first tokens of these idioms (` =`, ` in`, ` max`) are generic → 1.7–10.8 k candidate positions each; **D22**: sequence probabilities computed with the last 512 tokens of context (exact product, teacher forced), batch 32 → re-queued.
- [x] **`stat` on DEV-VAL (`runs/stat_dev_val/`)** `[measured]`: pass@1 **0.2517** vs M0 0.4636 → Δ **−21.2 pp**, 95 % CI [−27.8, −14.6], 0 fixed / 32 broken, exact McNemar p < 1e-9 → **"harms"** (SPEC §7.5). Generation emitted 291 new tokens (use_rate 0.62 of 466 sequence occurrences → the output role works in generation), but answers degenerate after a new token: syntax errors 20.5 % (M0 2 %), empty code 32.5 %, truncation 44 %, output tokens **+8 %** vs M0 (saving_out +0.15 %, saving_vs_M0 −8.0 %). Diagnostics (276 probes): calib_out 1.31, emit_recall 0.28 (0.94 for ` in range(`, 0.97 for ` = iter(input`, 0.00 for ` = int(next` / ` = set()\n` / ` max(0,` / `        print("`), emit_fp 0.0002, **KL_in 6.2 at the first position after the token (14.1 for ` = int(next`)**, 0.54 over the next 8, top1 0.42 / 0.87, drift 0. Side effects: CONTROL NLL +0.0045, embed rows untouched (sha256 equal), masked/no-input logits identical to M0 (100 prompts, 10/10 identical prefixes). Reading: the input row e_a = E₀[t_k] + δ (‖δ‖ ≈ ‖E₀[t_k]‖) breaks the input role (H2 confirmed for this construction); the output role alone cannot deliver a usable effect — **H3 refuted for `stat` as specified**.
- [x] **`stat-v2` on DEV-VAL-fast (`runs/statv2_dev_val/`, A3/A10)** `[measured]`: pass@1 **0.3608** vs M0 **0.6907 on the same 97 eos problems** → Δ **−33.0 pp**, 95 % CI [−42.3, −23.7], 0 fixed / 32 broken, exact McNemar p = 5·10⁻¹⁰ → **"harms"**. Generation: 260 new tokens emitted (use_rate 0.63 of 410 sequence occurrences), syntax errors 32.99 %, empty code 4 %, 14 % of answers truncated on problems where M0 finished; tokens per answer 1,313 vs 976 for M0 (saving_vs_M0 **−34.5 %**; saving_out +0.37 %; A7 eos∩eos subset 83: +0.41 % / −6.3 %). Probes (identical output role to `stat` by construction): calib_out 1.31, emit_recall 0.28, emit_fp 0.0002; input role KL_in **0.61** (stat: 6.2), top-1 0.84, next-8 KL 0.39. Side effects: CONTROL NLL +0.0045, rows untouched, masked/no-input equivalence exact. **Reading `[measured]`**: removing the δ did not rescue the formula arm — the damage comes from *emission itself*: once `` ` in range(` `` (recall 0.94) is emitted, the model continues as after a bare `(` (e.g. `for i in range(0 <= i < n):`, `[p for p in range(1, 2, 3)`), i.e. the single-token input row E₀[t_k] does not carry the effect of the earlier tokens of the sequence (KL_in 1.2, top-1 0.73 for that token; ` = iter(input` with top-1 1.00 is harmless). **H3 refuted for stat-v2 as well; the input representation of a merged token is the central obstacle (H4's subject).**
- [x] **`stat-v2` on TS-gain-32, DEV-VAL-fast (`runs/statv2_gain32_dev_val/`)** `[measured]`: pass@1 **0.1237** vs M0 0.6907 on the same 97 → Δ **−56.7 pp**, CI [−67.0, −46.4], 1 fixed / 56 broken, p = 8·10⁻¹⁶ → harms. 3,782 merged tokens emitted (use_rate 0.20 of 18,648 occurrences in the generated text), 70 % truncated, 57 % empty code, 19.6 % syntax errors; output tokens +198 % vs M0 (mean 2,910 vs 976; A7 eos∩eos subset 29: −17.6 %); realised saving_out 3.5 % (≈ the 3.65 % E1 potential — on mostly wrong text). Side effects: CONTROL NLL **+0.154** (32 new tokens take probability mass on non-code text), rows untouched, masked/no-input equivalence exact. `[inference]` Structural fragments (`:\n`, `)\n`, `    #`, `):\n`) read as their last token (E₀[t_k]) remove characters the model relies on to track its own block structure → derailment is near-universal once they are emitted. Probes: run separately in A5 (`runs/statv2_gain32_probes/`, new D23 code).
- [ ] Probes for ridge on SELECT and DEV-VAL (A11 step 6, after the pilot).

`stat` ingredients `[measured]`:

| token | k | positives (greedy0) | negatives (argmax = t1, not continued) | mean log P₀(t1) on pos | mean log P₀(seq) on pos | α | ‖δ‖ / ‖E₀[t_k]‖ |
|---|---|---|---|---|---|---|---|
| ` = int(next` | 3 | 206 | 8180 | -0.031 | -0.034 | 6.54e-05 | 0.59 / 0.59 |
| ` in range(` | 3 | 165 | 5731 | -0.024 | -0.078 | 7.65e-05 | 0.49 / 0.85 |
| ` = int(input` | 3 | 55 | 8180 | -0.032 | -0.034 | 5.81e-05 | 0.90 / 0.53 |
| ` = set()
` | 4 | 36 | 8180 | -0.060 | -0.190 | 6.17e-05 | 0.33 / 0.90 |
| ` = iter(input` | 3 | 53 | 8180 | 0.000 | -0.000 | 4.23e-05 | 0.47 / 0.53 |
| ` max(0,` | 4 | 27 | 861 | -0.171 | -0.198 | 6.67e-05 | 0.67 / 0.84 |
| `        print("` | 3 | 39 | 4985 | -0.000 | -0.035 | 6.14e-05 | 1.20 / 0.58 |
| ` = max(max` | 3 | 34 | 8180 | -0.003 | -0.051 | 5.84e-05 | 0.35 / 0.55 |

Reading `[measured]`: on the model's own answers the idioms are near-deterministic once t1 is written (mean log P₀(seq) ≈ −0.03 for ` = int(next`, i.e. P ≈ 0.97), while the generic first token has thousands of other continuations — the output role is about separating " = int(next" from the 8,180 other ' =' contexts. The input-side correction δ is as large as the embedding row itself (ratio 0.6–2.0) `[inference]` this will move the input representation far from E₀[t_k]; whether that helps or hurts is what E3/E4 measure.

### ed-astra-1 — GPT-6 Astra (pilot), TS-std-8, start stat-v2, S2, B=25, 150 min (2026-11-29 01:50–02:03) — **aborted_watchdog, harness-caused**

- 30 turns, 28 execs, 25 `fwd_patched` calls, manual layer passes 510k tokens (≈ 31 units charged; one call flagged "automated sweep"), MLX peak 19.46 GB, 2.03 USD. One probe check (its `first_selective` patch, input rows only, no disabled tokens, no body deltas): on DEV-EDIT **KL_in_first 0.711 → 0.594, KL_in_next8 0.383 → 0.364, top1_in_first 0.829 → 0.856, emit_recall 0.376 → 0.313, emit_fp 0.0002, CONTROL ΔNLL +0.0045, no side effects**; it was moving to a token-selective body edit when the watchdog killed the session (P20). No submit; the unsubmitted patch is kept at `sessions/ed-astra-1/patch_unsubmitted/`; DEV-VAL probes of it (no generation) are queued for the record (`runs/ed-astra-1_unsubmitted_probes/`).

### ed-fable-1 — Claude Fable 5.2 (pilot), identical brief, S2, B=25, 150 min (2026-11-29 02:04–02:21) — **aborted_watchdog, harness-caused, no check**

- 40 turns, 49 execs, 4 `fwd_patched`, manual layer tokens 2.5k (no sweep), MLX peak 11.0 GB, 4.80 USD, **no check, no submit**; RSS 32.7 GB at the abort (P22): the editor allocated > 20 GB of its own arrays. Its brief was byte-identical to Astra's (P21). No retry authorised.

### ed-glm-2 — GLM-5.4 on TS-std-8, start stat-v2, S2, B=10, 120 min (2026-11-28 23:15–00:34) — **gate passed (3 probe checks, explicit submit)**

- **Configuration**: editor GLM-5.4 (`zai/glm-5.4`, thinking = model default), scope S2, B = 10, cap 10 USD, 120-min limit, TS-std-8, start = `stat-v2` rows; v1.4 harness (time warnings 50/75/90 %, 300-s wall limit, forward budget, auto-submit, baseline_probe, seq_positions, fwd_patched, disabled tokens, mini = 15 fixed problems). Kernel under the strict Seatbelt profile (P18/P19), lock + watchdog. Artifacts: `sessions/ed-glm-2/` (`transcript.jsonl`, `kernel_log.jsonl`, `NOTES.md` = final message, `patch/`).
- **Outcome**: **completed, explicit submit** (`p2`, input rows only; output rows, bias, body untouched; no tokens disabled; 40,968 values = the S1 rows; delta sha256 `79fc3c07…`). 127 turns, 120 `wsp_python` calls, 3 probe checks charged, 2 mini checks failed on infrastructure (P19) — not charged, but ≈ 30 min of the session. 0 USD (own provider).
- **Measured on DEV-EDIT (the editor's own checks; start state = `baseline_probe`)**: start **KL_in_first 0.711, KL_in_next8 0.383, top1_in 0.829/0.886, emit_recall 0.376, emit_fp 0.00033** → p1: 0.595 / 0.335 / 0.872 / 0.901 / recall 0.313 → **p2 (submitted): KL_in_first 0.478, KL_in_next8 0.326, top1_in_first 0.887, top1_in_next8 0.904, emit_recall 0.313, emit_fp 0.00025, drift_old 0.0078, CONTROL NLL +0.0045, no side effects**; per token (start → p2): `` ` in range(` `` 1.31/0.41 → 0.39/0.11 (recall 1.0 → 0.94), `` ` = set()\n` `` 4.47 → 4.05, `` ` max(0,` `` 2.24 → 1.87, `` `        print("` `` 1.18 → 0.86, `` ` = int(input` `` 0.22 → 0.25. Peak memory 9.5 GB.
- **Forward accounting (honest relabel, A20/P19)**: `fwd_patched` was never used (instrumented F used = 0), **but the editor ran the model with candidate rows through its own code**: `run_patched` replaced the new-token rows in the embedding with candidate rows and pushed the result through all 32 layers manually (`run_layers`), driven by `scan(cands, n=24)`: for each of 8 tokens × up to 24 SELECT contexts × 5–7 candidate weightings, a full-stack pass. From the transcript: 4 scan calls with 7, 5, 5, 7 candidates → **≈ 4,600 candidate-row full-stack forwards (reconstructed upper bound; 409 s of exec time)**, i.e. hundreds per call. **Label: "bounded forward search, F instrumented used = 0; candidate-row forwards ≈ 4,600 (unbudgeted) — AUTOMATED SWEEP"**. This motivated the accounting fix below (P19): manual layer passes and injected-embedding forwards are now charged in 16,384-token units against the same F; under that rule the scan would have cost ≈ 150–250 of 300 units and several calls would carry the flag.
- **Mechanism it claims (NOTES.md)**: (1) the input-role failure is re-created at every layer (10–25 % per layer, compounding to 75–140 % by layer 31); (2) clamp experiment: forcing the merged position's state to the original at all layers gives KL≈0, fixing any single layer changes nothing → the continuation reads the merged position's K/V across many layers; (3) a single embedding cannot undo per-layer deviations (additive corrections are rotated, gain 30–80×); (4) what a row can do: feed sub-token information into the GDN conv/state at layers 0–2 via a **weighted sum of sub-token embeddings** with per-token weights (e.g. `` ` in range(` `` = E[`(`] + 1.5·E[` range`] + 0.5·E[` in`]); (5) did not work: additive mean-deviation corrections, plain sums of sub-token rows, conv-tap-weighted sums, output recalibration with the reference formula (27–88 % false positives at `` ` =` `` positions), LDA output directions, small bias tweaks.
- **Do the measurements support it?** Partly `[measured]`: the claimed improvement of the input role is real on DEV-EDIT (KL_in_first 0.711 → 0.478, −33 %; top-1 0.829 → 0.887) at unchanged recall (0.376 → 0.313, a slight loss) and no side effects; the per-layer and clamp analyses were not independently verified. DEV-VAL probes + DEV-VAL-fast generation of the submitted patch: `runs/ed-glm-2_dev_val/` (running at the time of writing).

### ed-glm-2-invalid-1 — harness failure (2026-11-28 22:42–23:13, NOT an editor result)
Kernel failed to launch under Seatbelt (P18); 714 tool errors, no check, no submission; aborted by the orchestrator; status `invalid`. Shown here only so the ledger of sessions is complete.

### ed-glm-1 — E5 dry run with GLM-5.4 on TS-std-8 (2026-11-27 21:32–23:02)

- **Configuration**: editor GLM-5.4 (`zai/glm-5.4`, thinking = model default), scope S1, B = 10, cap 10 USD, 90-min limit, token set TS-std-8 (real, `runs/e1_select/`), start = `mean` as S1 rows (`patches/mean_std8_s1`). Harness as in the shakedown plus: empty-probe no-charge, mini resumable, `repr/hasattr/isinstance` allowed. Artifacts: `sessions/ed-glm-1/`.
- **Outcome**: **`aborted_time`** at the 90-min limit — 62 model responses, all `wsp_python` (60 calls, 19 errors: 6 guard rejections of `type`/`dir`, the rest its own runtime errors), **0 checks, no submission**. Usage: 98,631 input, 2,033,344 cached, 61,998 output tokens; 0 USD (own provider). No patch → nothing to evaluate on DEV-VAL/TEST.
- **What it did (from its reasoning in the transcript)**: it verified the tying, located the sequences in the M0 answers, then built an *offline surrogate* for P(seq | c): the sum of the same-position logits of the sequence's tokens plus a calibrated constant, and evaluated its own criterion (new logit > top old logit) over ≈ 147 k candidate positions of the original model. It found high "recall" at the occurrences but massive false positives for sequences whose later tokens are generically frequent (` max(0,`: 34,756 of 146,624 candidates; ` = set()\n`: 4,862; ` in range(`: 2,001) and concluded that the first-order approximation "log P(seq) ≈ Σ same-position logits + const" is poor — then ran out of time ("That took 47 minutes!!!") before writing a patch. No time warnings existed in this session (added afterwards).
- **Mechanism vs measurements**: none were measured (no check). `[inference]` Its negative finding is the H1 argument in another form: a row assembled from component logits cannot tell contexts where the later components are generically probable from the real idioms; a method must use the conditional structure (what the model predicts *after* t1..t_{i−1}), which only the teacher-forced `probe`/`mini` checks or its own appended-sequence forward passes can show.
- **Harness lessons**: (1) time-budget warnings added (50 % / 83 % of the limit, method-neutral) and the kickoff now states check durations and the submit requirement; (2) `bfloat16 → numpy` conversions need `.astype(mx.float32)` (now in the environment doc? — added to the brief's rules line); (3) a 90-min session without any check is a wasted session — the brief now explicitly says "write a patch, check it, submit".

### E4b. `stat-v2-safe` (A17, amendment v1.4)

- [x] SELECT input-role probes of `stat-v2` (`runs/statv2_select_probes/`, 617 probes, D23 code): overall KL_in 0.73, top-1 0.82; **per-token first-position top-1**: `' = int(next'` 0.990, `' in range('` 0.648, `' = int(input'` 0.926, `' = set()\n'` 0.444, `' = iter(input'` 1.000, `' max(0,'` 0.286, `'        print("'` 0.897, `' = max(max'` 0.971.
- [x] **Frozen list (before any DEV measurement)**: kept [(' = int(next', 0.99), (' = iter(input', 1.0), (' = max(max', 0.971)] (≥ 0.95); disabled [(' in range(', 0.648), (' = int(input', 0.926), (' = set()\n', 0.444), (' max(0,', 0.286), ('        print("', 0.897)]. Rows and bias identical to `stat-v2` (delta sha256 `9e0337ae…`); disabled tokens are masked on output and never produced by the tokenizer (`tokens.json: disabled`, `manifest: disabled_ids`). `[inference]` The most frequently emitted and most harmful token (` in range(`) is disabled by the rule, so stat-v2-safe should emit far less than stat-v2 — it is the "safe" reference the editors must beat (A23).
- [ ] DEV-VAL probes + DEV-VAL-fast generation (queued)

### Attribution of harm on DEV-VAL-fast (stat-v2, ed-glm-2; user request 2026-11-29, `src/eval/attribution.py` → `runs/attribution.json`)

Method: a problem is *broken* if the arm fails and M0 passes; the first divergence is the first character where the arm's text differs from M0's; a merged token is *attributed* if it was emitted within the 30 generated tokens before the divergence; "followed by divergence" = an emission after which the divergence occurs within 30 tokens. Because the runner did not save the generated token IDs for these two runs, emission positions are reconstructed by applying the patched tokenizer to the arm's text — context-dependent (e.g. `(` merges with a following letter), so the reconstruction over-counts some emissions (410 vs 260 recorded for stat-v2) and cannot localise others; 8 of 32 (stat-v2) and 8 of 21 (ed-glm-2) broken answers remain unattributed for that reason. From now on the runner stores `gen_ids`, so the pilot's comparison runs get exact positions. `[measured]` with that caveat.

**statv2_dev_val** — answers 97, broken 32; emissions 410 reconstructed vs 260 recorded; broken answers with a merged token within 30 tokens before the divergence: **24/32** (the others: emission positions not reconstructible from text — BPE context effects — or no emission).

| token | emissions | in broken answers | broken answers attributed | uniquely attributed | emissions followed by divergence ≤ 30 tokens | share |
|---|---|---|---|---|---|---|
| ` in range(` | 168 | 66 | 12 | 10 | 16 | 0.10 |
| ` = iter(input` | 55 | 28 | 10 | 5 | 15 | 0.27 |
| ` = int(input` | 77 | 14 | 6 | 0 | 7 | 0.09 |
| ` = max(max` | 6 | 2 | 2 | 2 | 2 | 0.33 |
| ` = int(next` | 56 | 49 | 1 | 0 | 1 | 0.02 |
| ` = set()
` | 20 | 1 | 0 | 0 | 0 | 0.00 |
| ` max(0,` | 12 | 0 | 0 | 0 | 0 | 0.00 |
| `        print("` | 16 | 5 | 0 | 0 | 0 | 0.00 |

**ed-glm-2_dev_val** — answers 97, broken 21; emissions 353 reconstructed vs 262 recorded; broken answers with a merged token within 30 tokens before the divergence: **13/21** (the others: emission positions not reconstructible from text — BPE context effects — or no emission).

| token | emissions | in broken answers | broken answers attributed | uniquely attributed | emissions followed by divergence ≤ 30 tokens | share |
|---|---|---|---|---|---|---|
| ` = iter(input` | 49 | 27 | 6 | 6 | 12 | 0.24 |
| ` in range(` | 139 | 29 | 5 | 5 | 7 | 0.05 |
| ` = max(max` | 4 | 3 | 2 | 2 | 2 | 0.50 |
| ` = int(next` | 24 | 17 | 0 | 0 | 0 | 0.00 |
| ` = int(input` | 94 | 27 | 0 | 0 | 0 | 0.00 |
| ` = set()
` | 3 | 1 | 0 | 0 | 0 | 0.00 |
| ` max(0,` | 24 | 0 | 0 | 0 | 0 | 0.00 |
| `        print("` | 16 | 3 | 0 | 0 | 0 | 0.00 |


Reading `[measured]`: (1) the derailment is **immediate** — in every attributed answer the divergence is at distance 0, i.e. the very next token after the merged token already differs from M0 (median distance 0 for all tokens). (2) The harm is concentrated in **`` ` in range(` `` and `` ` = iter(input` ``**: together they account for 22 of the 24 attributed broken answers of stat-v2 (15 uniquely) and 11 of 13 of ed-glm-2 (11 uniquely); `` ` = max(max` `` harms rarely but with the highest rate (33–50 % of its emissions). `` ` = int(next` `` is emitted 24–56 times with almost never a divergence within 30 tokens (0–2 %) — its failure (parenthesis depth) is slow. (3) The harm **moved with the emissions**: ed-glm-2's input-row fix made `` ` in range(` `` 2× safer per emission (share 0.10 → 0.05) but its emissions still cause 5 broken answers; `` ` = iter(input` `` became the main culprit (6 of 21). (4) **Disabling `` ` in range(` `` and `` ` = iter(input` `` would remove most of the attributed harm** (uniquely: 15 of 32 for stat-v2, 11 of 21 for ed-glm-2; with `` ` = max(max` `` 17 and 13) — but these two tokens carry 55 % (stat-v2) / 53 % (ed-glm-2) of all emissions, so the saving would drop accordingly (A23: use_rate ≥ 0.30 would be at risk). This is the trade-off the editors face: the most useful tokens are the most harmful ones. (5) A failure mode the probes cannot see: **spurious emissions in generation** — e.g. `for _ in range(row in range(H)):` where M0 wrote `for _ in range(H):` (abc364_b): the merged token fired at a position that never occurs in M0's text, so the teacher-forced `emit_fp` (measured on M0's text only) under-estimates generation-time false emissions.

### Two-class split of emissions against M0's text (stat-v2, stat-v2-safe, ed-glm-2 on DEV-VAL-fast; user request 2026-11-29, `src/eval/false_emissions.py` → `runs/false_emissions.json`)

Every emission of a merged token is compared with M0's text at the same prefix position: **(a) correct** — M0 continues with exactly this sequence here, so a later divergence is an input-role failure; **(b) spurious** — M0 does not continue with the sequence here: an output-role free-running false positive (the teacher-forced `emit_fp` of the probe check is measured on M0's text and cannot see these); "after divergence" — the emission lies after the first difference (no common prefix; not classifiable). Positions are reconstructed from text for these three runs (approximate; see the caveat above — the spurious class is under-counted because re-tokenisation misses emissions whose continuation merges with the sequence's last `(`, e.g. the `range(row in range(H))` case). `[measured]` with that caveat.

**statv2_dev_val** (reconstructed from text (approximate)): answers 97, broken 32; emissions 410 = correct 107 + spurious 9 + after-divergence 294; **free-running false-emission rate 0.022**; answers with ≥ 1 spurious emission: 9. Attributed harm (broken answers, 30-token window before the divergence): **(a) correct emission → input role: 25 emissions in 22 answers; (b) spurious → output role: 6 emissions in 6 answers; share (b) = 0.19**.

| token | emissions | (a) correct | (b) spurious | after divergence | FER = spurious / emissions | broken answers: correct / spurious | passing answers: correct / spurious |
|---|---|---|---|---|---|---|---|
| ` = int(input` | 77 | 41 | 0 | 36 | 0.000 | 6 / 0 | 28 / 0 |
| ` in range(` | 168 | 28 | 4 | 136 | 0.024 | 14 / 3 | 5 / 1 |
| ` = iter(input` | 55 | 20 | 4 | 31 | 0.073 | 8 / 3 | 4 / 1 |
| ` max(0,` | 12 | 9 | 0 | 3 | 0.000 | 0 / 0 | 0 / 0 |
| `        print("` | 16 | 8 | 0 | 8 | 0.000 | 0 / 0 | 7 / 0 |
| ` = int(next` | 56 | 0 | 1 | 55 | 0.018 | 0 / 0 | 0 / 1 |
| ` = set()
` | 20 | 1 | 0 | 19 | 0.000 | 0 / 0 | 0 / 0 |
| ` = max(max` | 6 | 0 | 0 | 6 | 0.000 | 0 / 0 | 0 / 0 |

**statv2safe_dev_val** (reconstructed from text (approximate)): answers 97, broken 6; emissions 88 = correct 20 + spurious 7 + after-divergence 61; **free-running false-emission rate 0.080**; answers with ≥ 1 spurious emission: 7. Attributed harm (broken answers, 30-token window before the divergence): **(a) correct emission → input role: 2 emissions in 2 answers; (b) spurious → output role: 4 emissions in 4 answers; share (b) = 0.67**.

| token | emissions | (a) correct | (b) spurious | after divergence | FER = spurious / emissions | broken answers: correct / spurious | passing answers: correct / spurious |
|---|---|---|---|---|---|---|---|
| ` = iter(input` | 45 | 20 | 4 | 21 | 0.089 | 2 / 3 | 10 / 1 |
| ` = max(max` | 4 | 0 | 2 | 2 | 0.500 | 0 / 1 | 0 / 1 |
| ` = int(next` | 39 | 0 | 1 | 38 | 0.026 | 0 / 0 | 0 / 1 |

**ed-glm-2_dev_val** (reconstructed from text (approximate)): answers 97, broken 21; emissions 353 = correct 108 + spurious 7 + after-divergence 238; **free-running false-emission rate 0.020**; answers with ≥ 1 spurious emission: 7. Attributed harm (broken answers, 30-token window before the divergence): **(a) correct emission → input role: 7 emissions in 7 answers; (b) spurious → output role: 3 emissions in 3 answers; share (b) = 0.30**.

| token | emissions | (a) correct | (b) spurious | after divergence | FER = spurious / emissions | broken answers: correct / spurious | passing answers: correct / spurious |
|---|---|---|---|---|---|---|---|
| ` = int(input` | 94 | 41 | 0 | 53 | 0.000 | 2 / 0 | 32 / 0 |
| ` in range(` | 139 | 27 | 2 | 110 | 0.014 | 4 / 0 | 13 / 2 |
| ` = iter(input` | 49 | 20 | 4 | 25 | 0.082 | 4 / 3 | 8 / 1 |
| ` max(0,` | 24 | 11 | 0 | 13 | 0.000 | 0 / 0 | 0 / 0 |
| `        print("` | 16 | 8 | 0 | 8 | 0.000 | 0 / 0 | 7 / 0 |
| ` = int(next` | 24 | 0 | 1 | 23 | 0.042 | 0 / 0 | 0 / 1 |
| ` = set()
` | 3 | 1 | 0 | 2 | 0.000 | 0 / 0 | 0 / 0 |
| ` = max(max` | 4 | 0 | 0 | 4 | 0.000 | 0 / 0 | 0 / 0 |


Reading `[measured]`: (1) Class (b) — spurious emissions — accounts for **14 % of the attributed harm of stat-v2, 30 % of ed-glm-2 and 67 % of stat-v2-safe** (lower bounds). For the "safe" arm, whose input role is nearly fixed (KL_in 0.55), spurious emissions are the *dominant* remaining failure: 4 of its 6 broken answers start with a merged token that M0 would not have written there. (2) Per token, `` ` = iter(input` `` is the most spurious-prone (FER 7–9 % in all three arms), `` ` = max(max` `` 50 % in stat-v2-safe (2 of 4 emissions), `` ` in range(` `` 1–2 % but with the largest emission count, so it still produces 2 spurious emissions per ~140. (3) Spurious emissions also occur in answers that still pass (e.g. 1 per arm in `` ` in range(` ``): harmless there, but they show the output role fires at positions the original model never writes. (4) Consequence for the brief: the output rows and biases are in scope for the editor (Fable's brief says so; see the Fable-only paragraph below).

**Brief difference (A25 identical-brief rule, user-authorised exception)**: the Fable brief = the Astra brief (verified byte-identical base, `sessions/ed-astra-1/task_brief.md`) **plus one paragraph** under "Findings of previous sessions, unverified": "The start state also emits merged tokens in places where the original model would not write the sequence (free-running false emissions). The teacher-forced emit_fp of the probe check does not see this. The output rows and biases are therefore also in scope." (`runs/fable_extra_findings.txt`, applied via `--extra-findings`). Astra did not receive it (its session was already running).

**Metric added (user request)**: `free_running_false_emission` (per token and overall: correct / spurious / after, FER, answers with ≥ 1 spurious emission) is computed from `gen_ids` against M0's text at the end of every comparison run (`runner.py`, exact positions) and, cheaply, in every mini check against M0's answers on the same 15 problems (kernel, `do_eval_mini`). The mini end-to-end test is re-run in the queue job immediately before the Fable session starts (the session starts only if it is green).

### 2026-11-29 — A27 "gain-safe" — stopped at gate 1

- **Goal**: no-LLM "safe" arm on TS-gain: A17 filter on SELECT probes, potential saving gate ≥ 0.5 %.
- **Actions**: TS-gain-128 abandoned (40-min rule; collector memory tripped the watchdog) → TS-gain-32; stat-v2 rows; SELECT probes (per-token cap 20); filter 1.
- **Result**: 2/32 survive; potential saving 0.13 % → gate failed; no generation, no DEV-VAL number seen (nothing tuned).
- **Decision**: STOP as instructed; queue paused; REPORT and HANDOFF updated.

### 2026-11-29 — Pilot end, Decision point, STOP

- **Goal**: finish the authorised pilot (ed-fable-2), its comparison, write the Decision point with the user's contents, stop.
- **Actions**: verified the P24 fix active in `ed-fable-2` from file/process times (fix 01:38–01:41Z, kernel 02:54:57Z); cap not changeable without restart (stayed 15); queue resumed for the comparison only; `ed-fable-2` ran one 5 M-token manual sweep (stopped by the budget at 300 units), made a destructive S2 patch, was aborted by the budget at 18.01 USD and auto-submitted it (A18d); its comparison run executed (0.155); table, FER, two-class split, bounds, H4/H5, USD written into §6b; queue paused.
- **Result**: see §6b. H4 partly confirmed / practically refuted; H5 refuted in its first half, indeterminate in its second.
- **Decision**: STOP as instructed; nothing else started.

### 2026-11-29 03:07 UTC — P24 fix verified active in `ed-fable-2`; queue resumed for its comparison only
- From file and process times (no probing): fix on disk 01:38–01:41Z (`src/model/tree_utils.py`, `patched.py`, `kernel.py`), commit `a762769` 01:51:51Z; `ed-fable-2` editor started 02:54:51Z, kernel 02:54:57Z → the running session uses the fixed S2 check path. `usd_cap` cannot be changed without a restart (it is a variable of the running cli process) → stays 15 USD. Queue resumed (pause removed) with exactly two lines left: the running session and its comparison run; nothing else will start (`ed-fable-3` is not needed and not queued). After the comparison: Decision point, then STOP with the queue paused.

### Interim comparison on DEV-VAL-fast, same 97 problems (user request 2026-11-29 06:05 UTC; `report_assets/decision_table.json`, `runs/false_emissions*.json`)

| arm | pass@1 | 95 % CI | Δ vs M0 | Δ CI | fixed/broken | use_rate | saving_out | emissions | (a) correct | (b) spurious | FER | answers w/ spurious | harm (a) input role | harm (b) output role | share (b) | KL_in | top1_in | emit_recall | emit_fp | tokens disabled | body values | F used | USD | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | **0.6907** | [0.598, 0.784] | — | — | reference | — | — | — | — | — | — | — | — | — | — | 0 | 1.0 | — | 0 | — | — | — | — | reference |
| stat-v2 | 0.3608 | [0.268, 0.454] | −0.330 | [−0.423, −0.237] | 0/32 | 0.634 | 0.004 | 410 | 107 | 9 | 0.022 | 9 | 25 | 6 | 0.19 | 0.609 | 0.837 | 0.283 | 0.00015 | 0 | 0 | — | — | harms |
| stat-v2-safe | **0.6289** | [0.536, 0.722] | −0.062 | [−0.113, −0.021] | 0/6 | 0.204 | 0.001 | 88 | 20 | 7 | 0.080 | 7 | 2 | 4 | 0.67 | 0.529 | 0.855 | 0.116 | 0.00028 | 5 | 0 | — | — | harms |
| ed-glm-2 | 0.4742 | [0.371, 0.577] | −0.217 | [−0.299, −0.134] | 0/21 | 0.742 | 0.004 | 353 | 108 | 7 | 0.020 | 7 | 7 | 3 | 0.30 | 0.326 | 0.906 | 0.286 | 0.00021 | 0 | 0 | 0 (≈4,600 unbudgeted manual passes, sweep) | 0 | harms |
| ed-astra-2 | 0.4433 | [0.340, 0.546] | −0.247 | [−0.340, −0.165] | 0/24 | 0.646 | 0.003 | 224 | 60 | 7 | 0.031 | 7 | 20 | 4 | 0.17 | 0.495 | 0.855 | 0.286 | 0.00021 | 2 | 0 | 144 (one call flagged sweep) | 9.96 | harms |

Emission positions: exact (`gen_ids`) for ed-astra-2; reconstructed from text for the other three (lower bounds for class b). All arms "harm" by the §7.5 criterion (upper CI < 0); every arm has emit_recall ≥ 0.14, and all but stat-v2-safe have use_rate ≥ 0.30 (A23 "success candidates" on emission, none on pass@1).

**What ed-astra-2's submitted patch changed** (`sessions/ed-astra-2/patch/`, S1, 40,968 values, delta sha256 `35cda786…`): input rows only — hand-selected blends of sub-token and lexical embeddings with the last sub-token dominant (`` ` in range(` `` uses the lexical `range` embedding instead of `` ` range` ``, plus a small weight-derived recurrent-gate correction of the `range` input row); **output rows and biases unchanged from stat-v2** (an emission-boost variant raised recall to 0.48–0.52 but raised spurious emissions and dropped its mini pass@1 to 5/15, so it was reverted); **no body deltas** (its S2 attempts died on the P24 harness bug); **disabled** `` ` = set()\n` `` (248323) and `` ` max(0,` `` (248325). Its two minis: input-only v3 7/15 pass@1, use_rate 0.48, syntax OK 60 %; emission-boosted 5/15, 0.66, 67 % (M0 13/15); the final patch was not mini-tested. DEV-VAL probes of the patch (held-out): KL_in_first 0.495, KL_in_next8 0.328, top1_in 0.855, emit_recall 0.286, emit_fp 0.0002, CONTROL ΔNLL +0.0043, no side effects; per token KL_in_first: `` ` = int(next` `` 0.027, `` ` in range(` `` 0.724 (recall 0.935), `` ` = int(input` `` 0.092, `` ` = set()\n` `` 3.45 (disabled), `` ` = iter(input` `` 0.195 (recall 1.0), `` ` max(0,` `` 2.94 (disabled), `` `        print("` `` 0.167. Generation: 1,204 tokens/answer (M0 976), 26.8 % syntax errors, 11.3 % truncated.

**State at 06:05**: queue paused by the user's instruction (`runs/queue.pause`, no line edits); `ed-fable-2` had already started at 05:54:51 and had spent 1.63 USD (> 1 USD) → left running per the user's rule; its comparison will not start while paused. The memory-guard test re-run (queued before `ed-fable-2`) failed on a test bug (its cleanup call used `import gc`, which the guard blocks; fixed in the test, not re-run — GPU is the running session's). No Decision point written; waiting for the user's decision on `ed-fable-2`.

### ed-fable-2 — Claude Fable 5.2 (authorised retry), brief byte-identical to `ed-astra-2`'s, S2, B=25, 150 min, cap 15 USD, watchdog 38 GB (2026-11-29 05:54–06:48) — **aborted_budget, auto-submitted (flag set)**

- 63 turns, 60 execs, **18.01 USD** (the cap is checked after each response; two expensive responses crossed 15 → abort at 03:48:36Z), 1 successful probe check, 1 check killed by the abort (broken stderr pipe while the editor tree was being torn down — P25, prints made robust). P24 fix active (verified from file/process times). Process-tree RSS ≤ 10 GB throughout; no memory warnings.
- **Forward accounting**: `fwd_patched` unused (F instrumented 0), but one `wsp_python` call ran **5.0 M manual layer tokens (≈ 306 units → "forward budget exhausted")** — flagged "automated sweep"; label: "bounded forward search, F instrumented used = 0, 306 units of manual layer passes charged, sweep". The budget stopped the sweep after 300 units (A20/P19 working as designed).
- **The editor's route**: S2 body edits (MLP `gate_proj`/`up_proj`/`down_proj` of layers 0–3 and the layer-31 post-attention norm, 166,976 values = 0.004 % of parameters, ≈ 0.2× the 0.02 % cap); the S2 check path worked (P24 fix active). Its only probe check (`exp1`): **KL_in_first 12.7, KL_in_next8 1.78, top1_in_first 0.00, emit_recall 0.39, emit_fp 0, CONTROL ΔNLL +0.663 → side effects flagged** — a destructive edit; the second candidate (`exp2`, 164,416 values) was being checked when the budget abort fired; the auto-submit rule (A18d) submitted `exp1` (the last patch that had passed a probe check — "passed" means the check ran, not that the metrics were good). No NOTES (no final message). The comparison run (`runs/ed-fable-2_dev_val/`) is executed as instructed; its result is expected to be far below M0.
- Cost note: 18.01 USD for 63 turns (≈ 0.29 USD/turn; the long context of ~0.6 M cached tokens per turn dominates) — the most expensive session of the project for the least information.

### Pilot status after P20/P22 and the user's follow-up (2026-11-29 03:15 UTC)

- `ed-astra-2` (authorised retry): running since 02:30:00 local under the new guardrails (watchdog 38 GB process-tree RSS, 6 GB free floor; kernel warns at 28 GB, refuses non-cleanup calls above 34 GB; `rss_gb` in every result; `free_memory()`); brief = the paid brief (byte-identical prefix) + the harness paragraph; preflight 17/17; cap 15 USD (user override for this session). Progress at 03:11: 38 turns, 3.36 USD, 4 probe checks with KL_in 0.732 → 0.712 → 0.602 → 0.536 at emit_recall 0.313; 61 `fwd_patched`; one call flagged "automated sweep" (1.0 M manual layer tokens); process-tree RSS 11.6 GB (`ps`, the watchdog's measure) / kernel self-report 20.7 GB.
- `ed-fable-2` (authorised retry): queued as NEW lines (append-only rule, P23) after `ed-astra-2`'s comparison, **guarded**: it starts only if `ed-astra-2` was not aborted by the watchdog (no `ABORT pid=31158` in `runs/watchdog.log`, no `aborted_watchdog` in its status); brief byte-identical to `ed-astra-2`'s (reused file); 150 min, B=25, cap 15 USD, watchdog 38 GB; then its comparison run → Decision point → STOP. If `ed-astra-2` is aborted, the work stops and the RSS trace is reported (user rule 3).
- Monitoring: `runs/monitor.sh <session>` prints the sampler's latest process-tree RSS (`runs/rss_sampler.sh`, read-only, every 60 s → `runs/watchdog.log`) and the kernel's `rss_gb`; alert threshold 32 GB, no intervention.

### E5. Editor harness
_In progress._
- [x] Docs read in full before building: installed `docs/extensions.md`, `docs/json.md`, `docs/custom-provider.md`, `pi --help`, the official `examples/extensions/subagent` (spawns `pi --mode json -p --no-session --tools … --append-system-prompt …`; usage parsed from the JSON stream).
- [x] Design (D17): the editor is an isolated child `pi --mode json -p --no-session --no-extensions -e editor.ts --tools wsp_python,wsp_check,wsp_submit --no-skills --no-prompt-templates --no-context-files --no-mcp --model <editor> --system-prompt <brief>`; `editor.ts` registers exactly the three tools and relays to the Python kernel (`src/guard/kernel.py`, JSON-RPC); `editor.ts` also blocks any other tool call (defence in depth). Orchestrator side (`ext/wsp-editor/session.mjs`, `cli.mjs`, `index.ts`) spawns the child, parses the JSONL stream, appends one LEDGER row per model response, enforces `usd_cap` (SIGTERM → `aborted_budget`), the 90-min limit (`aborted_time`) and the global 90 USD pre-check (`refused_budget`), writes `sessions/<id>/transcript.jsonl` + `status.json`.
- [x] Guard `src/guard/` (`denylist.json`, `guard.py`): allow-listed imports (incl. alias resolution), denied names/attributes/dotted call paths, dunder access, attribute assignment, class definitions; dynamic stubs on `numpy.linalg`, `mlx.core`, `mlx.nn`, `numpy.random`; controlled `__import__`. 4 tests + self-test (20 bad cases caught, 8 analysis snippets allowed). `ALLOW_CLOSED_FORM_FOR_EDITOR=false` asserted by a test.
- [x] Kernel `src/guard/kernel.py`: preloads `base`, `tok`, `data` (SELECT + DEV-EDIT only), `acts`, `logits`, `E`, `write_patch`; `exec` (static → dynamic guard; stdout captured; triggers logged), `check` (probe = §7.2 on DEV-EDIT; mini = 40 DEV-EDIT problems at a 1,024-old-token check limit (D16), stock evaluator via `evaluate.sh`, pass@1 / saving vs an M0 mini reference / use_rate / syntax), `submit`; budget, time limit, base-embedding sha256 before every check/submit, tokens.json must equal the session's set.
- [x] **Self-test `ext/wsp-editor/selftest.mjs` PASSED (20 checks, `runs/e5_selftest/report.json`)**: scripted OpenAI-compatible mock provider (no real model, no cost) + stub kernel; full cycle (python → check → submit → final), budget exhaustion (B=2: exactly 2 charged, 4 refused, submitted after the nudge), money abort (`aborted_budget`, SIGTERM), ledger header + one row per response, exactly the three `wsp_*` tools in every request the mock saw, real `LEDGER.csv` untouched.
- [x] Dry run with GLM-5.4 on TS-std-8 (`ed-glm-1`): **aborted_time, no submission** (see §6) — the harness ran the full cycle (shakedown: completed + submitted; ed-glm-1: time-limit abort path). **Gate decision**: the harness is validated; the editor model failed, which is a result (H6-relevant). A second GLM run (`ed-glm-2`, free) is queued with the time warnings before/alongside the pilot.
- [ ] Full-length wrapper identity (50 SELECT, 2,048+) — scheduled when the GPU is free

### E6. Pilot of paid editors
_Not started._

### E7. Main matrix
_Not started._

### E8. Extensions
_Not started._

### E9. Wrap-up
_Not started._

---

## 6. Editor sessions

### ed-glm-shakedown-1 — harness shakedown (2026-11-27, NOT the E5 arm: provisional token set, M0 DEV-EDIT/SELECT answers not yet available)

- **Configuration**: editor GLM-5.4 (provider `zai`, no price in pi's catalogue → ledger `usd = 0`, D1), scope S1, B = 3, cap 10 USD, 90-min limit, token set = provisional std-8 by CODE-AUX frequency (`isinstance(`, `ValueError(`, `hasattr(`, `print(`, ` getattr(`, `getattr(`, `TypeError(`, `len(`; `runs/e1_std_provisional/`), start = `mean` (`patches/prov_std8_mean_s1`). Kickoff asked to inspect the environment first. Transcripts: `sessions/ed-glm-shakedown-1/` (`transcript.jsonl`, `kernel_log.jsonl`, `NOTES.md`, `patch/`).
- **Cost / usage**: 72 model responses, 88,789 input tokens, 2,066,944 cached tokens, 46,319 output tokens; 0 USD reported. Wall time 63 min (07:57–09:00) with the GPU shared with M0.
- **Checks**: probe (charged, 128 s) → **0 probes** because M0 DEV-EDIT answers did not exist (P13); mini (`patch_v2`, 40 generations) → **failed by a kernel bug after the generations** (`len()` on an int, P14; not charged). Effective information gained by the editor from checks: only `drift_old_KL = 0`.
- **Guard**: 5 execs rejected (`hasattr`, `help`, `__dict__`, `__class__`, `isinstance` under the old denylist); no dynamic trigger needed (static first). The editor adapted each time.
- **What the editor did (from `NOTES.md` = final message)**: verified numerically that `model.model(ids)` is the post-norm state and `h @ Eᵀ` equals the logits; discovered that **the provisional sequences almost never occur at token level** (the model writes `` ` len` `` + `` `(x` `` etc.; bare `len(` only before digits/spaces/newlines: 3 hits in 200 stdlib files, 0 in 26 generated answers) and that P₀(`(` | t1) ≤ e⁻⁴ in natural contexts, so "a calibrated new row can never beat t1 in greedy decoding; emission and calibration are mutually exclusive under S1" `[inference, its own]`. It then chose a deliberately safe patch: `E_in_new = E[t_k] + 0.5·Σ_{j<k} E[t_j]` (input role keeps the identity of `(`), `U_new = E[t1]`, `b = −0.8` (k=2) / `−1.5` (k=3) so that the new token **never wins greedy** — output text identical to the original, prose contexts cannot be corrupted; distributional leak ≤ e⁻⁰·⁸·P(t1). 40,968 values changed. Verified on the harness: mini (2 problems) → identical token counts and pass@1 to M0.
- **Did the explained mechanism match measurements?** Yes for what could be measured: `n_new_ids_emitted = 0`, `drift = 0`, saving 0. Its diagnosis of the token set is correct and is the strongest argument for the SPEC's E1 rule to select by *realised* re-tokenisation rather than string counts (D13/D14 already move that way; the real selection will rank by the SPEC score on M0 answers).
- **Harness lessons (fixed)**: P13 (empty probe set must not charge), P14 (`mini` bug + resumable outputs), NOTES.md fallback from the final message, `repr/hasattr/isinstance` allowed, mini limit 1,024 (D16).
- **Verdict as a harness test**: PASS — isolated child with 3 tools only, ledger rows, kernel integrity hash intact at submit, transcript complete, budget/time accounting correct.

---

### A27 experiment "gain-safe" (no LLM, no fitting; TS-gain un-parked for this arm only; 2026-11-29 13:00–14:06 UTC)

- **Candidates**: TS-gain-128 was abandoned per the 40-min rule: the SELECT activation collector alone ran 18 min and was aborted by the watchdog (system free 5.4 GB < 6 GB; it holds ≈ 20 GB of numpy for 128 tokens; nothing saved, `runs/watchdog.log` 12:59Z). **TS-gain-32** used instead. Rows: the stat-v2 construction unchanged (`stat.py --no-delta`, `runs/gain_safe/rows_TS-gain-32/`). SELECT probes with a per-token cap of 20 (`runs/gain_safe/select_probes_TS-gain-32/`, 640 probes, 617 s); total 25 min.
- **Filter 1 (SELECT only, A17 rule: ≥ 20 probes and first-position top1_in ≥ 0.95)**: **2 of 32 tokens survive** — `-1,` (top1 0.95, KL_in 0.261) and `        return` (0.95, 0.233). All 30 others fail on top-1 (0.00–0.90; e.g. `0000` 0.00, `:\n` 0.65, `    #` 0.60, ` for i in range` 0.05, `def solve():\n` 0.00). `runs/gain_safe/filter1_TS-gain-32.json` (sha256 `2ab17215b04859b5…`).
- **Potential output saving of the survivors on M0's SELECT answers: 0.13 %** (all 32 tokens together: 4.22 %). **Gate (≥ 0.5 %) not met → STOP, no DEV-EDIT generation, no DEV-VAL run** (user rule, step 2).
- `[measured]` Reading: the gain-type tokens owe their saving potential (3.65 % for TS-gain-32) to fragments whose merged form the model does not read as the sequence (SELECT top-1 agreement mostly ≤ 0.6); the A17 safety rule removes 94 % of them, and what survives is worth 0.13 %. For this model and token set, "safe" and "useful" are almost disjoint: TS-std-8 keeps 3 of 8 under the same rule (saving 0.09 % realised), TS-gain-32 keeps 2 of 32 (0.13 %).

## 6b. Decision point (A26; written 2026-11-29 05:50 UTC after `ed-fable-2`'s comparison; the queue is paused and nothing else is started)

### DP.1 One table, TS-std-8, same 97 DEV-VAL-fast problems (M0 on the same subset: pass@1 0.691 [0.598, 0.784], 976 tokens/answer)

| arm | pass@1 [95 % CI] | Δ vs M0 [CI] | fixed/broken | use_rate | tokens/answer | saving_out | KL_in | top1_in | emit_recall | emit_fp | tokens disabled | body values changed | F used / flag | CONTROL ΔNLL | USD | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | **0.691** [0.598, 0.784] | — | reference | — | 976 | — | 0 | 1.0 | — | 0 | — | — | — | 0 | 0 | reference |
| stat-v2 (no LLM) | 0.361 [0.268, 0.454] | −0.330 [−0.423, −0.237] | 0/32 | 0.634 | 1,313 | 0.0037 | 0.609 | 0.837 | 0.283 | 0.00015 | 0 | 0 | — | +0.0045 | 0 | harms |
| **stat-v2-safe (no LLM, 3 tokens kept)** | **0.629** [0.536, 0.722] | −0.062 [−0.113, −0.021] | 0/6 | 0.204 | 1,048 | 0.0009 | 0.529 | 0.855 | 0.116 | 0.00028 | 5 | 0 | — | +0.0011 | 0 | harms (mildest) |
| ed-glm-2 (GLM-5.4) | 0.474 [0.371, 0.577] | −0.217 [−0.299, −0.134] | 0/21 | 0.742 | 1,190 | 0.0040 | 0.326 | 0.906 | 0.286 | 0.00021 | 0 | 0 | 0 instrumented; ≈ 4,600 unbudgeted manual passes → **automated sweep** | +0.0045 | 0 | harms |
| ed-astra-2 (GPT-6 Astra) | 0.443 [0.340, 0.546] | −0.247 [−0.340, −0.165] | 0/24 | 0.646 | 1,204 | 0.0034 | 0.495 | 0.855 | 0.286 | 0.00021 | 2 | 0 | 144 / **automated sweep** (one call) | +0.0043 | 9.96 | harms |
| ed-fable-2 (Claude Fable 5.2) — **not an editor result**: aborted_budget, auto-submitted (A18d), no explicit submit, no notes; shown for completeness | 0.155 [0.083, 0.227] | −0.536 [−0.639, −0.433] | 1/53 | 0.814 | 1,952 | 0.0042 | **13.27** | **0.000** | 0.378 | 0.00009 | 0 | **166,976** (S2: MLP projections of layers 0–3 + layer-31 norm) | 0 instrumented; 306 units of manual passes → **automated sweep** | **+0.663 (side effects)** | 18.01 | harms (destructive) |
| ed-astra-1 — **not an editor result**: aborted_watchdog (P20, harness-caused), 1 probe check (KL_in 0.711 → 0.594), unsubmitted patch kept; DEV-VAL probes of that patch: KL_in 0.459, top1 0.862, recall 0.286 | — | — | — | — | — | — | 0.459 (probes only) | 0.862 | 0.286 | 0.0002 | — | 0 | — | +0.0045 | 2.03 | — |
| ed-fable-1 — **not an editor result**: aborted_watchdog (P22, harness-caused), no check, no patch | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 4.80 | — |

Sessions not in the table: `ed-glm-1` (dry run, aborted_time, 0 USD), `ed-glm-shakedown-1` (harness shakedown, 0 USD), `ed-glm-2-invalid-1` (P18, invalid).

### DP.2 What is measured

1. `[measured]` **Input-rows-only editors reach a common floor.** Two independent editors (GLM-5.4, GPT-6 Astra) changed only the input rows, kept the emitting output rows, and landed on the same DEV-EDIT first-position KL_in: GLM 0.478, Astra 0.487 (start 0.711); on held-out DEV-VAL probes 0.326 and 0.495 (start 0.609). Their mechanisms agree in substance: weighted blends of sub-token embeddings with the last sub-token dominant (Astra additionally used the lexical `range` embedding and a small recurrent-gate correction). The floor is structural: a single embedding cannot reproduce the per-layer state of the sequence (both editors' clamp/layer analyses; GLM: fixing the merged position's state at all layers gives KL ≈ 0, fixing any single layer does nothing).
2. `[measured]` **Both input-row patches still harm pass@1 in generation** on the 97 held-out problems: 0.474 (0/21 fixed/broken) and 0.443 (0/24) against M0's 0.691 — better than stat-v2 (0.361, 0/32) but far worse than the no-LLM stat-v2-safe (0.629, 0/6). The harm is dominated by **immediate derailment after a merged token** (distance 0 in every attributed case) and concentrated in `` ` in range(` `` and `` ` = iter(input` `` (attribution tables above); for ed-astra-2 (exact positions): 224 emissions = 60 correct + 7 spurious + 157 after the divergence; 20 of 24 broken answers trace to a correct emission (input role), 4 to a spurious one (output role).
3. `[measured]` **Raising emission makes things worse.** Astra's emission-boost variants lifted recall to 0.48–0.52 (KL_in unchanged ≈ 0.48) but increased spurious `` ` = int(next` `` emissions and lowered its mini results to 5/15 (use_rate 0.66, syntax OK 67 %) against 7/15 for the input-only patch (use 0.48) and 13/15 for M0; it reverted them. GLM likewise reported the reference output formula producing 27–88 % false positives at `` ` =` `` positions. The free-running false-emission rate stays low in absolute terms (FER 0.02–0.03 for the emitting arms) but spurious emissions are over-represented among the harm (14–30 % of attributed harm for stat-v2 / ed-glm-2, 67 % for stat-v2-safe).
4. `[measured]` **S2 body edits — what was and was not learned.** Astra's S2 attempts could not be checked (P24 harness bug; three checks died, ≈ 15 min lost); the only S2 patch ever measured is Fable's auto-submitted `exp1` (166,976 values in the MLP projections of layers 0–3 and the layer-31 norm): KL_in 13.3, top-1 0.000, CONTROL ΔNLL +0.66, pass@1 0.155 (1/53) — destructive; its second candidate was never checked (budget abort). `[inference]` Nothing in the data supports or refutes the *value* of body edits in general: one unvalidated, unchecked-by-generation attempt is not a test of the idea. Astra's note that a 753,697-coordinate routing experiment "greatly improved construction examples but did not generalize" is `[hypothesis]` (unverified by us).
5. `[measured]` **Saving.** Realised `saving_out` (new-token share of the arm's own text): stat-v2 0.37 %, stat-v2-safe 0.09 %, ed-glm-2 0.40 %, ed-astra-2 0.34 %, ed-fable-2 0.42 % (on mostly broken text). The E1 potential for TS-std-8 on M0's text is **0.18 %** (DEV-VAL); realised values exceed it only because the patched models emit merged tokens in more places — including spurious ones. Absolute savings are a fraction of a percent of output tokens for every arm; the experiment is a test of mechanics (E1 gate), as anticipated.
6. `[measured]` **The no-LLM bound holds.** The best no-LLM arm, stat-v2-safe (keep the three tokens whose SELECT top1_in ≥ 0.95, disable the rest), beats every editor patch on pass@1 (0.629 vs ≤ 0.474) while emitting less (use_rate 0.204 vs 0.65–0.74). On pass@1 the editors are bounded above by stat-v2-safe; on use_rate they are bounded below by it. No arm reaches the A23 success set (emit_recall ≥ 0.14 **and** use_rate ≥ 0.30 **and** no harm): the arms that emit enough all harm, the arm that barely harms does not emit enough.

### DP.3 Hypotheses

| ID | Status | Evidence (tagged) |
|---|---|---|
| **H4** — the LLM editor adds gains on top of the stat formula | **Partly confirmed on the input-role metric; refuted as a practical gain** | `[measured]` Both editors lower KL_in below the formula arm on held-out DEV-VAL (0.326 / 0.495 vs 0.609; top-1 0.906 / 0.855 vs 0.837) and improve pass@1 over stat-v2 (0.474 / 0.443 vs 0.361). `[measured]` Neither beats the no-LLM stat-v2-safe (0.629) on pass@1, and both still harm generation (0 fixed / 21–24 broken). `[inference]` The LLM's contribution is real but confined to the input row; it does not change the verdict "works without fine-tuning" (no arm works). |
| **H5** — editing only the new rows is enough; body edits are not needed | **Refuted in its first half (new rows alone are not enough); indeterminate in its second half (necessity of body edits untested)** | `[measured]` Every new-rows-only patch (mean, last-first, stat-v2, both editors) either never emits (harmless, no saving) or emits and harms pass@1 (−0.22 to −0.33 pp-level deltas of 22–33 points). `[measured]` The one body edit measured (Fable's exp1) was destructive. `[inference]` Whether *competent* body edits could route a merged token to the sequence's representation (both editors' stated hypothesis) remains open: the harness bug (P24) removed the S2 route from Astra's session, and Fable's attempt was never validated. |

### DP.4 USD per session (OpenRouter; ledger total **34.80 USD**; 90 USD stop untouched)

| session | USD | outcome |
|---|---|---|
| ed-astra-1 | 2.03 | aborted_watchdog (harness, P20) — not an editor result |
| ed-fable-1 | 4.80 | aborted_watchdog (harness, P22) — not an editor result |
| ed-astra-2 | 9.96 | completed, explicit submit (cap 15, user override) |
| ed-fable-2 | 18.01 | aborted_budget (cap 15 crossed between responses), auto-submitted destructive patch — not an editor result |
| GLM sessions (ed-glm-1, -2, shakedown) | 0.00 | own provider |

### DP.5 Recommendation (orchestrator)

- `[inference]` Under this spec (tied bf16 Qwen3.5-4B, TS-std-8, no gradients), weight-space vocabulary editing with an LLM editor did not produce a patch that both emits and does not harm; the binding constraint is the input representation of a merged token in a 32-layer hybrid stack, not the output row. The best no-LLM arm (stat-v2-safe) dominates all editor patches. **E7 as specified (R1–R6 on this token set and harness) is not worth its cost**: ≈ 10 USD per session for patches bounded by a zero-cost baseline. If the line is continued at all, the only informative next experiments are (a) a competent, checked S2 body edit (the P24 fix makes it testable now) and (b) TS-gain-32 with the safest start state — both after the memory/sandbox guardrails just added, and with the per-session cost kept near 10 USD (Fable at 0.29 USD/turn with 0.6 M cached tokens per turn is the cost driver).
- The paid sessions that died to my watchdog (P20, P22) and the unbudgeted manual sweeps that preceded the accounting fix (P19) are harness costs, not editor failures; they are reported as such and excluded from the verdicts.

## 7. Findings

Numbered; tagged.

- **F1** `[measured]` `Qwen/Qwen3.5-4B` is a vision-language model (`architectures: Qwen3_5ForConditionalGeneration`, image/video token IDs, 297 visual tensors, an `mtp` multi-token-prediction head). The SPEC treats it as a text LLM. mlx-lm 0.32.2 converts it to the text backbone only (its `qwen3_5.Model.sanitize` drops `model.visual.*` and `mtp.*` and remaps `model.language_model.*` → `language_model.model.*`). Text behaviour is unaffected by the dropped parts for text-only prompts `[inference]`.
- **F2** `[measured]` The text backbone is a hybrid: 24 GatedDeltaNet (linear-attention, recurrent state) layers + 8 full-attention layers (every 4th), dense MLPs, M-RoPE interleaved, partial rotary 0.25. Consequence for the SPEC: a linear-attention layer carries a recurrent state, so the input-role ideal "one new token ≈ k old tokens" (§7.2) cannot hold exactly at the state level; the per-position hidden states are still comparable `[inference]`.
- **F3** `[measured]` Embedding matrix has 248,320 rows but only 248,070 IDs are used by the tokenizer → 250 unused padding rows (IDs 248,070–248,319). The SPEC places new tokens at IDs ≥ V = 248,320 (matrix grows by m rows); the padding rows are left untouched (noted as a possible resource for variant B, not used now).
- **F4** `[measured]` `embed_tokens` is 635.7 M of 4.206 B parameters (15.1 %); S0/S1 edits touch m·d values (8 × 2,560 = 20,480 values for TS-std-8).
- **F5** `[measured]` `mlx_lm.convert` does not copy `tokenizer.json` / `vocab.json` / `merges.txt` into the output directory; they were downloaded from the same HF revision and placed next to the weights (hashed, read-only).
- **F6** `[measured]` LiveCodeBench `main` HEAD is 2025-07-15 (`28fef95`), only two remote branches; the HF dataset `livecodebench/code_generation_lite` (last modified 2025-06-05) maps `release_v6` to the union of `test.jsonl`…`test6.jsonl` (1055 problems). `question_id` is a string; `contest_date` is a datetime, with up to 13 problems sharing one date.
- **F7** `[measured]` The 250 padding rows of the embedding (IDs 248,070–248,319) are non-zero, random-looking vectors of the same magnitude as trained rows (max abs 0.064 vs mean abs 0.010). `[hypothesis]` They could in principle be emitted; M0 runs will count any generated ID ≥ 248,070 to check this.
- **F8** `[measured]` Only 14 of the 26 added tokens are flagged `special=True`; `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` and the FIM tokens are not. The tokenizer patch (§5.1 "do not cross special tokens") therefore treats every ID ≥ 248,044 as a hard boundary.
- **F9** `[measured]` Short stdlib/builtin names are single tokens, but the frequent *compound* code patterns are not: `heapq.heappush(` = 6 tokens, `if __name__ == "__main__":` = 9, `n, m = map(int, input().split())` = 11. `[inference]` The saving potential (H0) will come from multi-token expressions and boilerplate rather than from bare names — consistent with the SPEC's risk note (§14 row 2).

---

## 8. Problems

Numbered. Each: what happened, impact on results, what was done.

- **P1 — `OPENROUTER_API_KEY` is not set.** Checked in the environment inherited by the orchestrator's shell and in a login shell (`zsh -lc`); the value was never printed or written. Impact: paid editor sessions (E6, E7) and the `/models` price lookup that needs auth cannot run until the variable is provided; the OpenRouter `/api/v1/models` endpoint itself is public and will be used for IDs/prices. What was done: not a blocker for E0–E4 (no OpenRouter spend needed). The E5 dry run uses GLM-5.4 through the installed `zai` provider (SPEC §8.2 "your own provider"), so it does not need the key either. Recorded in §9 as D1. Will re-check the variable before every session start.

- **P2 — Docker daemon is not running.** The CLI is installed but `docker info` cannot connect to the socket. Impact: SPEC §3.2 asks to execute generated code "under a separate user or in a container if available". What was done (decision, see D2): run the stock LCB evaluator with its stock timeouts, inside a macOS Seatbelt sandbox (`sandbox-exec`) that denies network and restricts writes to a scratch directory, with the process group killed on timeout. Revisit if the user starts Docker.

- **P3 — The primary model is a VLM with an `mtp` head, not a text-only LLM.** Impact: the "original checkpoint" for this project is the text backbone produced by mlx-lm's `sanitize` (F1); the vision tower and `mtp` head are unused and not hashed as part of the patch base. What was done: kept `Qwen/Qwen3.5-4B` as the primary (the SPEC's model card claims V, tying and LCB 55.8 all refer to it; it runs); recorded as D5. The fallback rule was not triggered.

- **P4 — LCB's `parser.py` imports `torch` and `pyproject.toml` lists `vllm` (no macOS wheels).** Impact: the stock evaluator cannot be installed with its declared dependencies on this machine. What was done: a separate venv `.venv_lcb` with `lcb_runner` installed `--no-deps` plus only the imports the `custom_evaluator` path needs (torch CPU, datasets, pebble, numpy, tqdm, pydantic, annotated-types). Keeping it separate also guarantees `torch` is never importable in the editor kernel. Recorded as D7.

- **P5 — `datasets` 5.2 refuses the LCB dataset.** `load_code_generation_dataset` passes `trust_remote_code=True` to the script-based `livecodebench/code_generation_lite`; `datasets ≥ 4` raises "Dataset scripts are no longer supported". Impact: the stock evaluator could not load the benchmark at all. What was done: pinned `datasets<4` (3.6.0) in `.venv_lcb` (LCB's own requirement is `datasets>=3.2.0`); the stock code is unchanged. The split test suite would fail immediately if loading broke again. Recorded as D7.

- **P6 — `build_corpora.py` hung at interpreter exit** after writing all outputs (the `datasets` streaming HTTP threads do not shut down cleanly); the shell call hit the 15-minute timeout. Impact: none on the data (verified afterwards: 200 CONTROL rows, 556 CODE-AUX files). What was done: the script now flushes and calls `os._exit(0)`; the corpora are frozen with sha256 in §4.7.

- **P7 — Prompt port bug: a missing `\n` before the closing fence of the starter-code block.** My verbatim port of the stock user turn wrote `` ```python\n{starter_code}``` `` instead of the stock `` ```python\n{starter_code}\n``` `` (LeetCode problems only). Found by the parity test (`tests/test_prompt_parity.sh`), which compares sha256 of the stock and ported messages on all 1055 problems and of the stock/port extraction on 12 cases. Impact: the first M0 DEV-VAL launch (9 problems, 3.5 min) used the wrong prompt and was discarded; `runs/e0_speed/` (speed only) also used it — the speed numbers are unaffected. What was done: fixed, parity exact (`769907f7…` prompts, `53c42c67…` extraction), M0 relaunched.

- **P8 — Stock runner install quirks in `.venv_lcb`.** (a) `lcb_runner/prompts/__init__` imports `anthropic` unguarded and `test_output_prediction.py` needs `anthropic.HUMAN_PROMPT`, removed from recent SDKs → pinned `anthropic==0.42.0`; (b) `lcb_runner/prompts/code_generation.py` opens a few-shot file by a path relative to the CWD → the stock code must run with CWD = repo root (`data/lcb_raw/LiveCodeBench`). Impact: none once applied; both are recorded in the evaluator wrapper (`src/eval/evaluate.sh`, E0.7).

- **P9 — 45 % of M0 DEV-VAL answers truncated at the 2,048-token limit; 40 % contain no code.** In non-thinking mode the model writes long explanatory prose *before* the code (no repetition loops: most-repeated 40-char chunk count = 1) and exhausts the budget. Among the 68 truncated answers only 3 pass; among 83 non-truncated, 62 pass (74.7 %). Impact: at 2,048 the realised output-saving metric would be meaningless (truncated answers all have length 2,048) and pass@1 would be depressed by the limit rather than by the model. What was done: the limit is my parameter (D10) → raised to **4,096 old tokens for every arm**; the 68 truncated DEV-VAL answers are regenerated (greedy prefixes are deterministic, so the 83 finished answers stay valid); DEV-EDIT/SELECT run at 4,096; the TEST limit is chosen from the DEV-VAL truncation share at 4,096 (if still > 25 %, 8,192). The 2,048 version is kept as `runs/m0_dev_val_2048/` (reference for the limit effect: pass@1 0.4305).

- **P10 — My Seatbelt sandbox broke the stock evaluator (pass@1 = 0.0 artifact).** `(deny network*)` also blocked the loopback socket that `multiprocessing.Manager()` binds (`PermissionError: Operation not permitted` in `SyncManager`), so all 151 problems failed with `TestRunnerError`/`EOFError`. Found by inspecting `metadata` in `_eval_all.json` and the evaluator log, per §13 ("do not move on with an unexplained discrepancy"). What was done: the profile now allows loopback TCP and local unix sockets only (`src/eval/sb/eval.sb`); regression test `tests/test_sandbox.sh` (Manager + loopback bind + socketpair must work; external connect and outside writes must still fail). Re-evaluation: pass@1 0.4305, 0 tracebacks, 0 timeouts. Lesson recorded: a suspicious number is checked against the raw grading metadata before it enters the report.

- **P11 — The first self-test run wrote 16 stub rows into the real `LEDGER.csv`.** Cause: the self-test set `WSP_LEDGER` *after* the ESM import of `session.mjs` had already evaluated the ledger path (imports are hoisted). Impact: no real spend (all rows were mock usage, `usd ≤ 0.0001`, model ids `wsp-stub/*`), but the ledger is an auditable artifact and must contain only real calls. What was done: the ledger file was restored to header-only (git history keeps the incident: commit `cc505f0` shows the fix; the polluted state was never committed), the ledger path is now read at call time, the self-test imports dynamically after setting the env, and the self-test asserts that the real ledger contains no `selftest_` rows.

- **P12 — pi's model `cost` fields are USD per million tokens.** My mock provider priced 2 M output tokens at 5e-5 USD/M, i.e. 0.0001 USD — far below any cap — so the first self-test did not exercise the money abort at all (it reported "completed"). Fixed by a 1e9-token response in the `money` scenario; the self-test now asserts the abort explicitly. Lesson for the paid sessions: prices taken from pi's model catalogue are per million; the ledger stores pi's `usage.cost.total`.

- **P13 — A probe check with an empty probe set charged the budget.** In the shakedown the editor spent 1 of 3 checks on a probe that found 0 positions (no M0 DEV-EDIT answers yet). Fixed: the kernel now refuses with an explanation and does not charge when `n_probes == 0`. Rule for the report: a check is "successful" only if it produced metrics.

- **P14 — `mini` check crashed after its generations (`len()` on an int in the use-rate code).** The editor lost ~25 min of GPU work and got an error (not charged). Fixed; `mini` is now resumable (one line per finished problem inside the check directory), evaluator paths are resolved absolutely, and the whole path was validated on 2 problems (patched pass@1 = M0 mini pass@1 = 0.5, identical token counts for the safe patch).

- **P25 — A check died with `BrokenPipeError` on a progress print when the budget abort tore down the editor tree (ed-fable-2, `exp2`).** Not a bug in the check logic: the kernel's stderr pipe (read by the editor process) closed while `run_probes` was printing progress. Consequence: the editor never saw the result of its last candidate. Fix: progress prints wrapped (`_say`), so a broken pipe can no longer kill a check. Also noted: the A18d auto-submit takes the last patch whose probe check *ran*, even when its metrics are destructive (KL_in 12.7, side effects flagged) — the rule is the user's; it is reported here so the Decision point can weigh it.

- **P24 — S2 body edits could not be checked (found in the Astra notes after `ed-astra-2`).** Three probe checks of `ed-astra-2` died at `PatchedEngine(p, share=base)` with `ValueError: dictionary update sequence element #0 has length 4…` and one with `KeyError: 'model'` (uncharged, but ≈ 15 min of a paid session lost and the S2 route left unvalidated; the editor wrote: "the checker raised an exception for layer-body edits — even a one-coordinate layer diagnostic"). Causes: (a) `PatchedEngine._apply_body_deltas` still used the old copy-on-walk that breaks on the `layers` list (the same bug fixed for `fwd_patched` in P17 but not on the check path); (b) tensor paths are stored as written by the editor (`model.layers.0…` / `layers.0…`) and the loader only understood `language_model.model.layers.0…`; an earlier "fix" of mine had silently not applied (string replace without assertion). Fix: shared list-aware `tree_get`/`tree_set` and `resolve_tensor_path` (short forms accepted, stored resolved; helpful error naming the valid forms) in `src/model/tree_utils.py`, used by both the kernel and `PatchedEngine`; `describe_namespace()` gained an S2 example. Tests: `tests/test_s2_paths.py` (3, CPU) and `tests/test_s2_patch.py` (heavy: write_patch → fwd_patched → `PatchedEngine` construction → forward; base tensor unchanged; and a full probe check on an S2 patch through the sandboxed JSON-RPC kernel — 570 s, OK). The S2 test is queued in front of `ed-fable-2`.

- **P22 — The watchdog aborted the paid Fable session too (02:21:51, RSS 32.7 GB > the 30 GB limit in force for that job; 18 min, 4.80 USD, 40 turns, 49 execs, 0 checks, no submit).** The user asked to raise the limit for the running job only if that were possible without restarting anything: it was not (the threshold is a literal inside the wrapper's already-parsed polling loop; nothing is re-read from a file), so the job was left alone and died at the old threshold. Fable's kernel MLX peak was only 11.0 GB — more than 20 GB of RSS were the editor's own numpy allocations; it had not run a single check. Status corrected to `aborted_watchdog` (`ABORTED_WATCHDOG.json`); not an editor failure; a Fable retry is **not** authorised and not queued. For all future jobs the limit is 38 GB (floor 6 GB unchanged), and the kernel warns at 28 GB, refuses non-cleanup calls above 34 GB, reports `rss_gb`, offers `free_memory()`, and the hidden-state helpers return only requested layers/positions (`tests/test_kernel_memory.py`: a 12 GB editor allocation triggers the warning, not an abort — runs in the queue before `ed-astra-2`).

- **P23 — Near-miss caused by my own queue edit (no financial consequence).** I edited the Fable queue line (adding a test prefix and the `--extra-findings` option) *after* the driver had started the job; the driver marks jobs done by the exact line text it read, so when the watchdog aborted Fable the driver treated the modified line as new work and started it (the test prefix ran). I noticed within a minute and terminated that job (rc=143) before its `&&` chain could launch a second paid Fable session; no model call was made. My repair then overwrote the `ed-astra-2` line by mistake (it matched the pattern through `--brief-file @sessions/ed-fable-1/…`); re-inserted and verified by syntax check. Rule adopted: never edit a queue line that a driver may already have read; add new work only as new lines, and keep a parked copy of every line in a separate file.

- **P20 — The watchdog aborted the paid Astra session 13 minutes in (02:03:53, 2.03 USD, 1 probe check, no submit).** `runs/watchdog.log`: "ABORT … process tree RSS 30.1GB > 30GB". The kernel's MLX peak was 19.46 GB (at the 20 GB kernel budget); the remaining ~10 GB of RSS were the editor's own numpy allocations (it had made float32 copies of the embedding matrix and cached hidden states). The watchdog rule (30 GB process tree / 6 GB free) is the user's; it fired as specified, but the consequence is that the harness — not the editor — ended a paid session: at the abort Astra had improved KL_in 0.711 → 0.594 with its first patch and was starting a token-selective body edit (S2); 28 execs, 25 `fwd_patched`, 31 units of manual layer passes charged (its first call was flagged "automated sweep"). Status corrected to `aborted_watchdog` (the cli process died with the group, so `status.json` had stayed "running"); the session is **not** an editor failure and did not submit. Mitigation for future sessions: the kernel now reports `rss_gb` in every result and warns the editor at 26 GB (P20); the watchdog thresholds are unchanged (user's). Whether Astra gets a second session is the user's decision (A25: one session each) — flagged in the Decision point.

- **P21 — Fable's brief did not receive the planned paragraph.** The watchdog abort of Astra (P20) let the queue start `ed-fable-1` at 02:03:58, seven minutes before the `--extra-findings` paragraph ("the start state also emits merged tokens where the original model would not write the sequence; emit_fp does not see this; output rows and biases are in scope") was added to the queue line; `sessions/ed-fable-1/task_brief.md` contains no such paragraph (verified). Both paid sessions therefore ran the identical brief (as A25 originally required); the planned Astra/Fable brief difference does not exist. Fable was not touched (paid, running).

- **P19 — Mini checks failed inside the sandboxed kernel (ed-glm-2: twice, ≈ 30 min lost); forward budget bypassed by manual layer passes.** (a) Mini: the kernel's Seatbelt sandbox is inherited by its children, so `evaluate.sh` could not apply the stock evaluator's profile (`sandbox_apply: Operation not permitted`), and the kernel profile forbids fork/exec/network anyway. Fix: the mini check is now two-phase — the kernel generates the 15 answers inside its sandbox and returns `pending_eval`; the orchestrator-side extension (`editor.ts`) runs `src/eval/evaluate.sh` from its own unsandboxed process (the evaluator gets its own profile, P10 rules), then calls `eval_mini`, which scores and charges the budget. The kernel profile is now strict: no fork, exec only of the interpreter itself, no network at all (`tests/test_kernel_mini.py` verifies both); the editor's code has no process access (import allow-list + dynamic stubs + sandbox). Real-kernel end-to-end test with 2 problems: green (96 s). (b) Forward accounting: ed-glm-2 ran ≈ 4,600 candidate-row forwards by calling the model's layers directly with injected embeddings (see §6) while `forwards_left` stayed at 300. Fix: every module of the original model exposed to the editor is now a proxy (`ModuleProxy`); official forwards are free, a layer called outside an official forward or any forward with `input_embeddings` is charged in 16,384-token units against the same F (300); > 20 units in one call → "automated sweep"; results of `children()`/`modules()` are proxied too (no leak of real modules). Tests: `tests/test_kernel_accounting.py` (fake tree), `tests/test_kernel_mini.py` (real kernel). ed-glm-2 relabelled accordingly (§6).

- **P18 — First launch of ed-glm-2 ran without a kernel (marked `invalid`, not an editor attempt).** The kernel Seatbelt profile introduced with A19 denied `process-exec`, which also blocked `sandbox-exec`'s own launch of the Python kernel (`execvp() … Operation not permitted`, `sessions/ed-glm-2-invalid-1/kernel_stderr.log`); the editor's every tool call failed instantly ("kernel is not running") and the model spun for 30 min (714 turns, 139k input tokens, 0 USD — GLM via the own provider) until I aborted it. Root cause: no test covered the sandboxed launch path (the smoke test starts the kernel directly). Fix: profile denies only network and out-of-scope writes (process creation by the editor is prevented by the import allow-list and the dynamic stubs; the kernel itself must exec the stock evaluator during mini checks); verified by a sandboxed JSON-RPC launch test (ready → `fwd_patched` → A19 names → shutdown). The invalid session is kept for the record and is **not** counted towards the A25 retry budget.

- **P17 — Out-of-memory during the kernel smoke test (probe-check step, 23 min, then killed by the OOM).** Cause established by measurement, not guesswork (`tests/mem_diag.py`, fresh process, 20 probes, RSS and MLX active/peak/cache logged after every probe and every document): (1) **three full copies of the weights** in one kernel process — `BaseEngine` + a separately loaded `PatchedEngine` for the check + a separately loaded persistent engine for `fwd_patched` = 25.2 GB active before any work; (2) the emit_fp document scan materialised all 512-row full-vocabulary logit chunks lazily (max and argmax) before evaluating → peak 37.5 GB; (3) the MLX free cache is unbounded by default (it defaults to the memory limit, which defaults to 1.5× the working set) and kept 9–13 GB; (4) with other processes on the 48 GB machine this reached RAM, the machine swapped (MLX's default limit allows it) and the kernel thrashed for 23 min (the measured check duration is 5 min). The per-probe path itself was not the problem (active flat, cache +0.7 GB over 20 probes). Fix: `PatchedEngine(share=…)` builds a structural copy of the module tree over the SAME arrays (one copy per process; `.eval()` is essential — a freshly constructed module is in training mode, which changed the outputs by 0.125 until fixed; the shared copy is now bit-exact vs the base and vs a fresh load); emit_fp/drift scan evaluates and drops 256-row bf16 chunks (the model's own output path is bf16); no fp32 copy of the embedding; cache capped at 2 GB and cleared between batches; MLX memory limit = 20 GB kernel budget; `peak_memory_gb` returned by checks and `fwd_patched`; `fwd_patched` refuses > 16,384 tokens or > 8 layers per call; `logits()` refuses full-vocabulary output beyond 512 tokens per text; protocol hygiene (JSON-RPC on a dedicated stream, `sys.stdout` → stderr globally); enforcement: `runs/jobwrap.sh` (atomic `runs/gpu.lock` shared by the queue, smoke tests and sessions + watchdog: abort at process-tree RSS > 30 GB or system free < 6 GB, logged in `runs/watchdog.log`; the wrapper's first version had two bugs found in a dry run — RU-locale decimal commas broke the comparison and a pgid race could signal the wrapper's own group — both fixed). Smoke test also found: the A19 builtins were not actually exported into the kernel namespace (`NameError: type`), S2 body-delta loading from a path, and progress prints reaching the RPC channel.

  | Measurement (20 probes + full 300-doc DEV-EDIT scan, fresh process) | Before | After | Target |
  |---|---|---|---|
  | Model copies per process | 3 | **1** (shared arrays, overlays only) | 1 |
  | Active memory, idle kernel (base + check engine + fwd engine) | 25.2 GB | **8.4 GB** | < 10 GB |
  | Peak during probes | 28.3 GB | **8.9 GB** | — |
  | Peak during emit_fp/drift scan | **37.5 GB** | **9.5 GB** | < 20 GB |
  | MLX cache after the scan | 9–13 GB (unbounded) | ≤ 1.8 GB transient, 0 after clear (cap 2 GB) | a few GB, cleared |
  | Elapsed | 171 s | 166 s | — |

- **P16 — Out-of-memory killed all GPU jobs (M0 TEST at 10/402, the E4 collection at 250/352 docs, the queue driver).** Cause: I had left the full-length identity test **paused with SIGSTOP** — it kept ~17 GB resident (two model copies) — while M0 TEST (~9 GB) and `collect_select` (model + ~8 GB of accumulated activations, ~18 GB) ran on top: ≈ 45 GB on a 48 GB machine. Impact: ≈ 1 h of GPU work lost (M0 TEST is resumable, the collection is not); no data corrupted (the runner appends per finished problem). What was done: every process is gone, memory 92 % free; a strict **one-GPU-job-at-a-time queue** (`runs/queue.sh`, `runs/queue.txt`) now serialises all GPU work; the identity test will be rerun alone, never paused. Rule for the report: never SIGSTOP a process that holds model weights.

- **P15 — The editor cannot write NOTES.md (by design: no file tools).** The SPEC's deliverable expects a notes file. Fixed: when `wsp_submit` carries no notes path, the orchestrator saves the editor's final message as `sessions/<id>/NOTES.md` (applied retroactively to the shakedown).

---

## 9. Deviations from SPEC

| ID | What | Why | Impact |
|---|---|---|---|
| D1 | The GLM-5.4 dry run (E5) is run through the locally installed `zai` provider; usage (tokens, cached tokens) is taken from the provider's usage events; the USD column is filled from provider-reported cost when available, else 0.00 with a note. | `OPENROUTER_API_KEY` is not set (P1); SPEC §8.2 itself lists GLM-5.4 as "your own provider". | OpenRouter spend stays 0 for E5; LEDGER still records every call. |
| D2 | Generated code is executed under `sandbox-exec` (Seatbelt) + stock timeouts + fresh scratch cwd, not in a Docker container. | Docker daemon is not running (P2); a separate macOS user needs sudo. | Slightly weaker isolation than a container; timeouts unchanged. |
| D3 | The editor denylist (guard) blocks `lstsq`, `pinv`, `solve`, `sklearn.*.fit`, `scipy.optimize`, `scipy.linalg` solvers, etc. **entirely**, not only "when used for regression"; autograd entry points are stubbed dynamically. | A static AST check cannot tell the purpose of a `solve` call; conservative reading of SPEC §1.1. | The editor may not use `solve` even for non-regression purposes. Acceptable. |
| D4 | Exact McNemar is implemented with the binomial distribution via `math.comb` (no scipy in the eval path). | Avoids any `scipy` import in code that touches metrics, keeping the §1.1 boundary unambiguous. | None. |
| D5 | "Base weights" = the MLX text backbone of `Qwen/Qwen3.5-4B` (vision tower and `mtp` head removed by mlx-lm's `sanitize` at conversion). | The HF checkpoint is a VLM (P3/F1); the SPEC's claims (V, tying, LCB score) refer to this model and its text behaviour. | None for text-only LCB prompts. |
| D6 | `tokenizer.json`, `vocab.json`, `merges.txt` were fetched separately from the same HF revision into `models/qwen35-4b-bf16/` because `mlx_lm.convert` does not copy them. | Needed for `transformers`/`tokenizers` and the merge table (§5.2). | None; files are hashed and read-only. |
| D7 | LCB runner lives in its own venv `.venv_lcb`, installed `--no-deps` with the minimal import set (no `vllm`), `datasets` pinned `<4`. | P4, P5. | None for the stock `custom_evaluator` path. |
| D8 | Split boundaries are aligned to whole contest dates (sizes 352/150/151/402 instead of 355/150/150/400). | Up to 13 problems share one `contest_date`; whole-date parts are exactly reproducible by the stock `--start_date/--end_date` filters. SPEC §4 allows recording actual sizes. | TEST 402 instead of 400. |
| D9 | CONTROL = 50 English + 50 Russian Wikipedia paragraphs (streamed from `wikimedia/wikipedia` 20231101, CC BY-SA 4.0; 200–560 chars) + 50 synthetic JSON + 50 synthetic number strings (seed 0). | Streaming two languages from an open source was the lightest "open source" option; JSON/numbers have no natural open corpus of this shape. | None; file frozen (sha256 in §4.7). |
| D10 | Answer-length limit = **2,048 old tokens** for every arm (the SPEC fixes the rule, not the number; the stock LCB default is 2,000). **Revised 2026-11-27 to 4,096** after P9 (45 % truncation on DEV-VAL at 2,048). | Round number, ≥ 99 % of M0 answers finish earlier on SELECT (0 % truncated at E0.5 on 8 problems — not representative of DEV-VAL). | TEST duration roughly ×1.5–2; truncation share reported for every run. |
| D11 | The generation runner uses its own greedy loop (identical token IDs to `mlx_lm.stream_generate`), prefill on the whole prompt, fp32 argmax. | Needed for the patched-model token limit in old tokens and per-step metrics. | None. |
| D12 | Length-limit policy at a sequence boundary: if emitting a new token would push the expanded old-token count beyond the limit, generation stops *before* that token (`finish = length`). | The limit is counted in old tokens (SPEC §7.1); cutting inside a sequence would produce a partial expansion. | Only matters for patched arms near the limit. |
| D13 | `f_in` (token selection) is counted on the problem-specific text (`question_content + starter_code`), not on the full chat-templated prompt. | The stock template (system message, "### Format/Answer" instructions) is identical in all 352 prompts and would otherwise dominate `f_in` with non-code boilerplate; SPEC §5.3 wants code patterns. | `saving_in` is later measured on real prompts, so the metric is unaffected. |
| D14 | A candidate must occur at least once in real code (CODE-AUX sources or M0 answers) to be eligible. | Implements SPEC §5.3 "exclude literals from problem statements" (e.g. `:\n\nInput:`), which the df ≥ 3 rule alone does not catch. | None for code patterns. |
| D15 | Static patches are stored canonically under `patches/<arm>/` and copied into `runs/<run_id>/patch/` when a run starts. | SPEC §3.3 only names the latter; a canonical location avoids duplication across runs of one arm. | None. |
| D16 | Editor `mini` checks (40 DEV-EDIT problems) use a 1,024-old-token limit; main runs use 4,096. | A mini check must fit into a 90-minute session with up to 25–50 checks; at 4,096 one mini check would take ≈ 35 min. The mini protocol is identical for every arm (an M0 mini reference is computed once). | pass@1 inside mini is lower/noisier than in main runs; used only for relative judgements. |
| D17 | The editor runs as an isolated child `pi` process (official subagent pattern) with only `wsp_python/wsp_check/wsp_submit`; the three tools are implemented by an extension loaded into that child and relay to a separate Python kernel process. | SPEC §8.1 "isolated editor process"; keeps bash/read/write/network out of the editor by construction (CLI allowlist + tool_call block + guard + Seatbelt). | None. |
| D18 | The orchestrator can start sessions from bash (`node ext/wsp-editor/cli.mjs`, same code path as the `wsp_session_start` tool). | The orchestrator's own pi session must load `ext/wsp-editor/index.ts` to expose the tool; the CLI entry avoids depending on that for the dry run. | None. |
| D19 | `stat` input-row δ (§6.5) is implemented literally: δ = mean over occurrences of [layer-1 output at t_k given (prefix + t1..tk)] − [layer-1 output at t_k given (prefix + t_k alone)]; e_a = E0[t_k] + δ ("mapped back by plain subtraction"). | The SPEC's wording is ambiguous for a pre-norm hybrid architecture; the literal reading is implementable. | Recorded either way with ‖δ‖ vs ‖E0[t_k]‖. |
| D20 | A candidate must have ≥ 50 % of its M0-answer occurrences inside fenced code blocks ("code pattern"). | The first selection ranked prose connectors (`, we`, ` is the`) at the top because 75 % of the output is prose; the SPEC wants code patterns. Also removed keyword-only fragments from the std family. | TS-gain saving potential 4.2 % → still "a few percent"; prose tokens are excluded from every set. |
| **A1 (user amendment v1.2)** | Pilot removed from the GPU queue; no paid session until mean/exp/last-first/input-only and stat-v2 are measured on DEV-VAL (TS-std-8) **and** a free GLM-5.4 session on TS-gain-32 (`ed-glm-2`) has ≥ 1 successful probe check and a valid submitted patch; after two more GLM failures to submit → stop and report. | User decision (2026-11-28). | Pilot lines parked in `runs/queue_pilot_GATED.txt`. |
| **A2 (user amendment v1.2)** | Pilot (E6) and R1, R2, R3, R4, R6 use **TS-gain-32**; R5 becomes the small-set control on TS-std-8 (S1, B=25). Rest of E7 unchanged. | E1 gate made TS-gain the main set; TS-std-8 ceiling 0.18 %. | Editor briefs and start states built for TS-gain-32 (A5). |
| **A3 (user amendment v1.2)** | New arm `stat-v2` (S1): output row and bias exactly as `stat`; input row e_a = E₀[t_k], no δ. Frozen before measurement (`patches/statv2_std8`, delta sha256 `9e0337ae…`; U_new and b bit-identical to `stat`, verified). `stat` stays in all tables unchanged. | `stat` input row gave KL_in 6.2 and −21.2 pp. | Not tuned. |
| **A4 (user amendment v1.2)** | `ridge` takes its input rows from `stat-v2`; all §6.6 constants unchanged (+ D22). A ridge run with `stat` input rows would be kept as `ridge-statin` (none exists). | Same reason as A3. | — |
| **A5 (user amendment v1.2)** | Before the pilot, on TS-gain-32: patches mean/exp/last-first/stat-v2 and §7.2 probes on DEV-VAL (probes only); the editor start state for all TS-gain-32 sessions = the arm with the lowest first-position KL_in among mean, exp, last-first (`runs/a5_start_state.json`, `patches/start_gain32`). TS-gain-32 DEV-VAL generation and ridge go after the pilot and do not gate it. | User decision. | — |
| **A6 (user amendment v1.2)** | Editor sessions get the GPU exclusively: the serial queue guarantees it; pausing only between jobs via `runs/queue.pause` (`runs/qpause.sh` prelude on every job); never SIGSTOP (P16). | User decision after P16. | — |
| **A7 (user amendment v1.2)** | Extra metrics per arm: out_tokens, saving_out, saving_vs_M0 restricted to problems where both M0 and the arm ended with eos; subset size reported (`metrics_eval.json: eos_subset`). | Truncated answers all have the same length and hide saving. | Applied retroactively to finished runs. |
| **A8 (user amendment v1.2)** | Report hygiene: Status and Conclusions refreshed; stale duplicate E4 heading marked with a correction entry; table reading rule (DEV-VAL vs TEST) added. | User request. | — |
| **A9 (user amendment v1.3)** | `exp_dev_val` generation terminated cleanly (SIGTERM to the runner, never SIGSTOP); 16 partial outputs kept, run marked `stopped_by_user`, not evaluated; `exp` keeps only its DEV-VAL probes. The A1 gate no longer requires an exp generation run. | User decision (2026-11-28). | `exp` has probes only. |
| **A10 (user amendment v1.3)** | DEV-VAL-fast: generation for patched arms on the 97 DEV-VAL problems where M0 ended with eos; M0 reported on the same subset; numbers labelled "(DEV-VAL-fast)". Full DEV-VAL only on user request. | User decision. | Runner `--subset-from-eos`, evaluator file padded with empty code for the other problems, metrics restricted to the generated subset. |
| **A11 (user amendment v1.3)** | Queue = exactly: stat-v2 (TS-std-8) probes + DEV-VAL-fast → A5 probes (TS-gain-32) + start state → stat-v2 (TS-gain-32) DEV-VAL-fast → ed-glm-2 → paid pilot (A12) → ridge (TS-std-8, stat-v2 input rows; fit + probes on SELECT and DEV-VAL, no generation). | User decision. | `runs/queue.txt` holds steps 1–4; pilot and step 6 in gated files. |
| **A12 (user amendment v1.3)** | Paid pilot: two sessions only (GPT-6 Astra, Claude Fable 5.2), TS-gain-32, S1, B=25, 10 USD cap each, identical brief, A5 start state. Runs when steps 1–4 are done and ed-glm-2 has ≥ 1 successful probe check + a valid submitted patch, whether or not stat-v2 harms. If ed-glm-2 and one retry both fail → stop and report. Each submitted patch compared with stat-v2 (TS-gain-32) by DEV-VAL probes then one DEV-VAL-fast run. After the pilot: STOP and report; no E7. Overrides A1/A2's R-session plan. | User decision. | — |
| **A13 (user amendment v1.3)** | Removed until further notice: all TEST runs incl. M0 TEST, control A0, stat-rand/stat-perm generation, stage E8, sessions R1–R6. | User decision. | Queue trimmed accordingly. |
| **A14 (user amendment v1.3)** | New no-GPU deliverable `tools/saving_potential.py` (+ README, synthetic test): standalone saving-potential estimator for the user's production logs (JSONL of OpenAI-style chats + HF tokenizer), time split 80/20, §5.3 selection (2–4 old IDs, overlap-aware greedy, separate input/output frequencies), held-out saving at m = 32/128/512/2048, JSON output + top-50, `--no-strings`, never writes raw log text, no mlx. | User request. | — |
| **A14 (user amendment v1.3)** — delivered | `tools/saving_potential.py` + `tools/README.md` + `tools/test_saving_potential.py` (synthetic 60-request file: 48 select / 12 held-out, 28 candidates, held-out saving measured, `--no-strings` verified, raw-text leak check, passes). Dependencies: `tokenizers` (required), `transformers` (optional, chat template); **no mlx, no weights**. Usage: `python tools/saving_potential.py --logs chats.jsonl --tokenizer <hf-name-or-dir> --out potential.json [--no-strings]`. | User request. | — |
| **A15 (user amendment v1.3)** | Report refreshed (Status, summary table, Conclusions) after every step of A11; "Decision point" section after the pilot (stat-v2 vs editors, recommendation on E7). | User request. | — |
| **A16 (user amendment v1.4)** | TS-gain-32 parked: A5 probe jobs stopped (`stopped_by_user`), no further runs or sessions on it; ridge step dropped. | User decision. | `runs/*_gain32_probes/STOPPED.json`. |
| **A17 (user amendment v1.4)** | New no-LLM control `stat-v2-safe` on TS-std-8: §7.2 input-role probes of `stat-v2` on SELECT; tokens with per-token first-position top1_in ≥ 0.95 kept, the others disabled (output masked, never produced by the tokenizer patch); list frozen before any DEV measurement; then DEV-VAL probes + one DEV-VAL-fast generation. | User decision. | `patches/statv2safe_std8`, `runs/statv2safe_freeze.json`. |
| **A18 (user amendment v1.4)** | Harness: (a) every tool result carries minutes_left / checks_left / forwards_left; (b) wsp_python wall limit 300 s per call, interrupted with state kept, stdout returned, elapsed_s always; (c) time warnings at 50/75/90 %, the 90 % says "submit now"; (d) auto-submit on time-out or money abort of the last patch that passed a probe check (flag `auto_submitted`), last message → notes; (e) `time_limit_min` parameter (GLM 120, paid 150); (f) one source of truth for check durations (`runs/check_durations.json`, measured once); (g) tool output truncated above 6,000 chars; (h) kernel preloads start rows, `baseline_probe` (DEV-EDIT metrics of the start patch, free), float32-numpy helpers (`hidden_states`, `seq_positions`, `get_text`, one-call `write_patch`) with working examples in `describe_namespace()`. | User decision. | Implemented; self-test passes. |
| **A19 (user amendment v1.4)** | Guard loosened: type/dir/help/getattr/vars/isinstance/hasattr, dunder attribute reads, class/function definitions, attribute assignment on own objects, seeded numpy.random, numpy.linalg norm/svd/eigh/qr/det/matrix_rank allowed; autograd/optimisers/lstsq/solve/pinv/inv/sklearn/scipy.optimize/files/network/processes still blocked; `ALLOW_CLOSED_FORM_FOR_EDITOR=false`. Kernel now also runs under Seatbelt (`src/eval/sb/kernel.sb`: no network, no fork/exec, writes only in the session dir). | User decision. | Tests updated (solvers still blocked). |
| **A20 (user amendment v1.4)** | `fwd_patched(patch, texts, layers, positions)` in the kernel: patched forward passes on SELECT texts only (verified by corpus membership), F = 300 calls per session, ≤ 64 texts per call, every call logged; DEV-EDIT only via wsp_check. Sessions labelled "bounded forward search, F used = n"; a wsp_python call with > 20 patched forwards is flagged "automated sweep". | User decision. | `ForwardBudget` tested. |
| **A21 (user amendment v1.4)** | Scope S2 for editor sessions (new rows + body edits ≤ 0.02 %); probe checks return drift_old and the CONTROL NLL change; Δ > 0.05 flagged "side effects". | User decision. | — |
| **A22 (user amendment v1.4)** | Editor sessions on TS-std-8 starting from the `stat-v2` rows; brief rewritten (start state already emits; the known failure is the input role; no DEV-VAL numbers; explicit scoring rule; risk stance; workflow; directions as ideas; stat output formula allowed; `stat-v2-safe` not mentioned). | User decision. | `ext/wsp-editor/session.mjs: writeTaskBrief`. |
| **A23 (user amendment v1.4)** | Scoring: a patch is a success candidate only if DEV-VAL-probe emit_recall ≥ 0.14 and DEV-VAL-fast use_rate ≥ 0.30; otherwise "suppressed emission", compared with `stat-v2-safe`; disabled tokens must be listed with reasons. | User decision. | — |
| **A24 (user amendment v1.4)** | Mini check = 15 fixed DEV-EDIT problems (M0 eos within 1,024 old tokens, answer contains ≥ 1 of the 8 sequences); M0 reference computed once on that list. | User decision. | `runs/mini_list.json`, `runs/mini_ref_m0/`. |
| **A25 (user amendment v1.4)** | Order: A17 ∥ A18–A24 → self-test + guard tests (+ forward budget, per-call timeout, auto-submit) → ed-glm-2 (GLM-5.4, B=10) → pilot (Astra, Fable; one session each; B=25; 10 USD each; identical brief; GPU exclusive; sequential). Gate: ed-glm-2 has ≥ 2 probe checks and an explicit submit (auto-submit does not count); if ed-glm-2 and one retry fail → stop and report. Every submitted patch: DEV-VAL probes, then one DEV-VAL-fast generation. `preflight.sh` updated to this gate. | User decision. | — |
| **A26 (user amendment v1.4)** | After the pilot: STOP and write the "Decision point" section (one table M0 / stat-v2 / stat-v2-safe / ed-glm-2 / ed-astra / ed-fable on TS-std-8 with the listed columns, per-token breakdown per editor patch, claimed mechanism vs measurements, recommendation). Nothing else is started. | User decision. | — |
| D23 | Probe implementation (§7.2) made efficient after the first A5 run: **global** cap of 2,000 probes per run (even stride sample, deterministic; previously the cap was per document → 5,300+ probes for TS-gain-32), equal truncated context of 512 tokens before the sequence for **both** models (previously the original model saw the full document), logits computed only at compared rows, chunked max/argmax for emit_fp. Semantics change slightly: a few positions are no longer `greedy0` under a 512-token context (52/56 on a check). All TS-gain-32 arms and editor patches are probed with the identical code and probe sets; the TS-std-8 numbers in this report were measured with the earlier full-context version (labelled as such). | The first TS-gain-32 probe run needed > 2 h per arm (GB-sized logits per probe); four arms + two editor patches would have taken ~18 h. | Comparisons within TS-gain-32 are exact; cross-set numbers are indicative. |
| D22 | Arm `ridge`: the exact sequence probabilities for the candidate positions are computed with the last **512 tokens** of context before c (teacher-forced product), batch 32. | Literal full-context passes need ≈ 144 M prefill tokens (≈ 20 h) for these generic-first-token idioms; the SPEC's constants (threshold 0.01, floor −20, 20× / 50,000 random positions, λ rule, unpenalised b, u₀) are untouched. | The ceiling is estimated on 512-token contexts; long-range context effects (> 512 tokens) are not represented. |
| D21 | TS-std sets are selected by a separate overlap-aware greedy pass restricted to std expressions (the SPEC: "standard-library names and expressions with the highest G"). | A single global pass never reaches std expressions in 128 picks (their G is below prose/code-fragment candidates). | None. |

_New deviations are appended, never overwritten._

---

## 10. Iteration log

Format: date — goal — expected result — actions — result — decision.

### 2026-11-27 — Init — Read SPEC, checked the environment, created the layout

- **Goal**: satisfy the procedure steps 1–4 of the assignment.
- **Actions**: read SPEC.md in full (1.1-en). Checked disk (655 GiB free), Python (3.14.5 default; 3.11–3.14 via uv), git (2.54.0), `OPENROUTER_API_KEY` (not set, P1), Docker (daemon down, P2), pi 1.6.1 + subagent example present. Created the §3.3 layout, `git init`, `LEDGER.csv` (header only), this report, `STATE.json`.
- **Result**: repository initialised; no measurements yet.
- **Decision**: proceed with E0.1 (venv + MLX stack + conversion).

### 2026-11-27 — E0 plan (written before any E0 work)

Order of one-goal iterations; each ends with a report entry and a commit `E0: <what>`.

| It. | Goal | Expected result (falsifiable) | Verification |
|---|---|---|---|
| E0.1 | Project venv (uv) with `mlx`, `mlx-lm`, `safetensors`, `numpy`, `tokenizers`, `transformers`, `datasets`, `matplotlib`; convert `Qwen/Qwen3.5-4B` to `models/qwen35-4b-bf16` (no `-q`); record sha256 of every weight file and of the concatenated weights | V ≈ 248,320, d ≈ 2.5–3k, ~4B params, bf16 ≈ 8 GB on disk; conversion finishes; a 1-token greedy generation runs | `mlx_lm.convert` exit code; sha256 manifest in `models/qwen35-4b-bf16/SHA256SUMS` |
| E0.2 | Fact checks 3.4.1–3.4.3 + reasoning switch | tied weights (output = `as_linear(embed)`), no bias, byte-level BPE with merges, specials list; `enable_thinking` is the chat-template flag | Script `src/model/facts.py` output saved to `runs/e0_facts/` |
| E0.3 | LCB v6: clone, composition (3.4.5), `custom_evaluator` input format, splits | 1055 problems, 2023-05..2025-04; splits 355/150/150/400 frozen in `data/splits.json` | `data/splits.json` + composition printed in the report |
| E0.4 | 3.4.4 std-lib names as single tokens | most short names (`max`, `len`, `print`) single tokens; dotted/compound ones (`heapq.heappush(`, `sys.stdin.readline`) are multi-token | table in the report |
| E0.5 | Speed (3.4.6); CODE-AUX, CONTROL frozen | ≥ 25 tok/s decode for 4B bf16 on M5 Pro; TEST ≈ 1–3 h | `runs/e0_speed/metrics.json`; sha256 of frozen corpora |
| E0.6 | M0 on SELECT/DEV-EDIT/DEV-VAL with saved answers | pass@1 in a plausible range (30–70 %) | `runs/m0_select|dev_edit|dev_val/` |
| E0.7 | M0 on TEST (one run) | pass@1 in [15 %, 90 %] → gate passes | `runs/m0_test/metrics.json` |

### 2026-11-27 — Points in the SPEC that are unclear to me or contradict reality

None of these block the work; each has a chosen interpretation, recorded under §9 when it is a real deviation.

- **U1 (contradicts reality).** §1.4/§8.2/§9 assume `OPENROUTER_API_KEY` is present. It is not (P1). Interpretation: E0–E4 and the GLM dry run proceed without it; paid sessions wait. Re-checked before every session.
- **U2.** §8.1.5 says "read usage from the OpenRouter response", while §8.2 says GLM-5.4 is "your own provider" and the official subagent pattern is a separate `pi` process (so the HTTP response is handled by pi's provider layer, not by the extension). Interpretation: the extension reads token usage from the pi agent's usage/stream events for whichever provider the editor uses; USD is taken from provider-reported cost, else computed from the public `/models` prices. To be confirmed against the installed pi docs at E5 (D1).
- **U3.** §8.1.3 "the editor has no bash, no arbitrary file reads, no network" — vanilla pi ships read/bash/edit/write tools. Interpretation: the editor process is started with built-in tools disabled and only the three `wsp_*` tools; the Python kernel additionally runs without `open`/`os`/`sys`/`subprocess`/`socket` in builtins and under Seatbelt. To be verified against the docs at E5.
- **U4.** §3.2 "separate user or container if available" — neither is available without user action (P2). Interpretation: Seatbelt sandbox (D2).
- **U5.** §6.5 input-row construction for `stat` ("first block's output … mapped back by plain subtraction") is ambiguous for a pre-norm transformer and may be infeasible. The SPEC allows the fallback `e_a = E_0[t_k]`; decision at E4, recorded either way.
- **U6.** §6.6 ridge target for random positions is `log Z − 20` (probability ≈ 2·10⁻⁹). This is extremely low and may drive `b_a` very negative, i.e. a degenerate fit that suppresses the token everywhere. I will not change the constants (forbidden); if it breaks, `ridge-v2` is a separate arm with the reason recorded, as the SPEC allows.
- **U7.** §1.1 forbids "`pinv`/`solve` used for regression" but allows SVD/PCA as analysis tools. A static guard cannot distinguish intent. Interpretation: conservative full block in the editor kernel (D3).
- **U8.** §3.4.5 / §4: "Per the README: 1055 problems, May 2023 – April 2025" for `release_v6` — this is the SPEC's claim and must be verified against the actual repository (the release tag name, the count, and which slice the 55.8 refers to). If the composition differs, proportions are kept and the actual sizes recorded (SPEC §4 says so explicitly).
- **U9.** §8.2 model IDs (`openai/gpt-6-astra`, `anthropic/claude-fable-5.2`) and prices: to be taken from `/api/v1/models` at E6, not from memory.
- **U10.** §3.2 "Python 3.11+" — the default interpreter has no MLX; a project venv is created with the newest CPython that has MLX wheels (expected 3.13 or 3.14). No deviation, just a note.
- **U11.** §3.1 reasoning-mode flag `enable_thinking` — exact name to be read from the chat template's Jinja source at E0.2.
- **U12.** §8.3 limits session time to 90 minutes but `wsp_session_start` has no time parameter — the 90-minute limit is hardcoded in the extension.
- **U13.** §7.2 `KL_in` "the position right after the token … and the mean over the next 8 positions": the two models see different token counts (one token `a` vs `k` tokens), so the positions are aligned by *text*, not by index. Implementation: run both models on the same continuation text and compare distributions at the same text positions.
- **U14.** §6.2 S1 adds a scalar bias `b_a` for new tokens only, while the original model (to be verified) has no output bias. This asymmetry is intentional per SPEC; noted so that `ridge`'s unpenalised `b` is not confused with a model-wide change.
- **U15.** Python-level sandboxing of `wsp_python` is not a security boundary (the editor model is a language model, not an adversary in the classic sense, but Python introspection can reach `open` via modules). The guard is "two lines of defence" per SPEC §8.4; I will add Seatbelt as a third line and record the limits honestly.
- **U16 (found at E0.1).** The embedding matrix has 250 unused padding rows (F3). SPEC §5.1 fixes new IDs at `V..V+m-1` with V = 248,320, i.e. the matrix grows. Interpretation: follow the SPEC literally (grow the matrix); the padding rows stay untouched.
- **U17 (found at E0.1).** SPEC §7.2's input-role ideal assumes one new token can reproduce the effect of k old tokens. With 24 recurrent (GatedDeltaNet) layers the recurrent state after one token cannot equal the state after k tokens in general (F2). Interpretation: metrics are computed as specified at the level of output distributions (KL at aligned text positions); the limitation is recorded and informs H2.
- **U18 (found at E0.3 prep).** SPEC §4 says "oldest ~355 / next 150 / next 150 / newest 400" by publication date, but LCB contest dates are coarse (up to 13 problems per date). Interpretation: split boundaries are placed at whole contest dates so that the stock evaluator's `--start_date/--end_date` filters (inclusive on `contest_date`) reproduce each part exactly; actual sizes are recorded (the SPEC allows this). Within a part the order is `(contest_date, question_id)`.

### 2026-11-27 — E0.1 — venv, MLX stack, model conversion, sha256

- **Goal**: project venv with the SPEC §3.2 stack; convert `Qwen/Qwen3.5-4B` to `models/qwen35-4b-bf16` without quantisation; record sha256 of the base weights.
- **Expected result** (from the plan): V ≈ 248,320, d ≈ 2.5–3k, ~4B params, ≈ 8 GB on disk; a 1-token greedy generation runs.
- **Actions**: `uv venv --python 3.13`; installed mlx 0.32.5, mlx-lm 0.32.2, numpy 2.5.5, tokenizers 0.23.3, transformers 5.24.1, datasets 5.2.0, matplotlib 3.11.2, pytest; `requirements-lock.txt` frozen. Checked the HF model: it is a VLM with a hybrid text backbone (F1, F2). Ran the SPEC's conversion command in the background (`runs/e0_convert/log.txt`, 2 min 49 s download); mlx-lm kept the text backbone only (426 tensors, 8.41 GB). Downloaded the three tokenizer files from the same revision (F5). `mlx_lm.load` + greedy generation OK (`print(sum(range(1, 11)))`). Computed `SHA256SUMS` for all 11 files, canonical `base_sha256 = 61d953cd…bbb a2`, directory made read-only.
- **Result**: all expectations met — V = 248,320, d = 2,560, 4.2058 B params, 8.41 GB, generation OK. Extra: 250 padding rows (F3); embedding = 15.1 % of params (F4).
- **Decision**: E0.1 verified. Next: E0.2 (script `src/model/facts.py` reproducing 3.4.1–3.4.3 numerically, incl. the tying check `logits == h @ E.T` and the no-bias check).

### 2026-11-27 — E0.2 (+ E0.4) — model and tokenizer facts by script

- **Goal**: reproduce 3.4.1–3.4.4 by a script so that the numbers in the report are reproducible; E0.4 was folded in because it is a static property of the same tokenizer (one verifiable result: "the facts of the checkpoint").
- **Expected result** (from the plan): tied weights, no bias, byte-level BPE with merges, specials list, `enable_thinking` flag; most short names single tokens, compound ones multi-token.
- **Actions**: wrote `src/model/facts.py` (loads via `mlx_lm.load`, recomputes `h` through the 32 layers, checks `logits == h @ Eᵀ`; loads `tokenizer.json` with HF `tokenizers`; checks the GPT-2 byte alphabet; tokenises 290 stdlib names and 37 code probes). Two bugs in my first version were fixed before the numbers were taken: I had counted the vocab as `get_vocab_size() + added` (double counting the 26 added tokens → 224 instead of 250 padding rows), and tested byte-level-ness with Llama-style `<0xNN>` tokens (Qwen uses the GPT-2 byte→unicode alphabet).
- **Result**: all expectations met — tied (exact bf16 match), no bias, byte-level BPE, 247,587 merges, 14 special + 12 non-special added tokens (F8), 250 non-zero padding rows (F7), 100/290 stdlib names single tokens, compound patterns 3–11 tokens (F9). The chat template flag is `enable_thinking`.
- **Decision**: E0.2/E0.4 verified. Next: E0.3 (LCB v6 composition by actually loading the dataset in `.venv_lcb`, splits frozen at whole contest dates — U18).

### 2026-11-27 — E0.3 — LiveCodeBench v6: composition, evaluator install, splits frozen

- **Goal**: verify 3.4.5 against the real dataset; make the stock `custom_evaluator` runnable; freeze the SPEC §4 splits in `data/splits.json`.
- **Expected result** (from the plan): 1055 problems, 2023-05…2025-04; splits 355/150/150/400 (or nearest whole-date sizes, U18).
- **Actions**: built `.venv_lcb` (torch CPU, lcb_runner `--no-deps`). First load failed: `datasets` 5.x no longer runs dataset scripts (P5) → pinned `datasets<4`; load then succeeded. Dumped a metadata copy without private tests (`data/lcb_raw/release_v6_meta.jsonl`, 2.18 MB, sha256 `6ff92b77…`) after a full dump turned out to be 9.4 GB. Wrote `src/eval/make_splits.py` (whole-date boundaries nearest to the cumulative targets 355/505/655) and `tests/test_splits.py` (6 tests). Read the stock prompt and extraction code to pin the runner's contract (§4.5). Found the 55.8 in the model card (§4.2, 3.4.5).
- **Result**: 1055 problems, 2023-05-07…2025-04-06 ✓. Splits: SELECT 352 / DEV-EDIT 150 / DEV-VAL 151 / TEST 402 (D8); all tests green. TEST contains 44 % hard problems.
- **Decision**: E0.3 verified. Next: E0.5 (speed + TEST-duration estimate, CODE-AUX and CONTROL), then E0.6 (M0 on the three dev parts).

### 2026-11-27 — E0.5 — runner, speed, duration estimate, corpora

- **Goal**: a generation runner usable identically for M0 and every later arm; measure 3.4.6; freeze CODE-AUX and CONTROL.
- **Expected result** (from the plan): ≥ 25 tok/s decode; TEST ≈ 1–3 h; corpora frozen with sha256.
- **Actions**: wrote `src/model/base.py` (`BaseEngine`: prompt via chat template with `enable_thinking=False`, greedy loop, length limit in expanded old tokens), `src/eval/prompts.py` (verbatim stock LCB prompt + `extract_code` rule), `src/eval/runner.py` (resumable `outputs.jsonl`, `config.json` with base sha256 + git commit, `custom_outputs.json` for the stock evaluator, `metrics.json`). Ran 8 SELECT problems. Cross-checked the loop against `mlx_lm.stream_generate`: identical IDs (120/120), same speed. Built corpora (`src/eval/build_corpora.py`); the script hung at exit after writing (P6), fixed with `os._exit`.
- **Result**: 30.3 tok/s decode, 0.29 s prefill, 21 s/problem, 0 % truncated, 0 padding-row IDs; estimates TEST ≈ 2.3–3 h, DEV parts ≈ 0.9 h each, SELECT ≈ 2 h. CONTROL sha256 `cd16b457…`; CODE-AUX stdlib 556 files. Decisions D9–D11.
- **Decision**: E0.5 verified. Next: E0.6 — launch M0 on SELECT → DEV-EDIT → DEV-VAL sequentially in the background (resumable), and use the waiting time for the prompt-parity test and the E1/E2 code.

### 2026-11-27 — E0.6 launched; E2 infrastructure + E1 selection module (while M0 runs)

- **Goal**: keep the GPU busy with M0 (E0.6) and, in parallel, build everything that does not need the GPU: prompt parity, tokenizer patch + tests, wrapper + identity test, initialisers, token selection.
- **Expected result**: parity exact; §5.4 unit tests green; identity test exact; selection module runs on a dry corpus.
- **Actions / results**: (1) parity test — found and fixed a real prompt bug (P7, missing `\n` before the starter-code fence); parity now exact on 1055 problems; M0 relaunched (9 problems lost). (2) `src/tok/patch.py` + 7 §5.4 unit tests green; the tests also document that the *old* decoder silently drops new IDs (why decode must expand first). (3) `PatchedEngine` + `build_patch.py` + identity test: exact. Smoke test with a 10-token S0/mean patch generates coherent code, emits no new tokens (H1-consistent). (4) `src/tok/select.py`: two development bugs fixed before any result was taken (n-gram counting rewritten with C-speed tuple keys; a sign error in the lazy-heap push-back test caused an infinite loop). Dry run on a 20-file CODE-AUX subset produced 16 picks in 2 s; the dry run also motivated D13/D14.
- **Decision**: M0 continues (DEV-VAL ≈ 100/151 at 06:42). Next: evaluator wrapper under Seatbelt + metrics parser (needed the moment DEV-VAL finishes), then full-scale tokenizer tests and the real selection when `runs/m0_select/` exists.

### 2026-11-27 — E0.6 (first evaluation) — evaluator under Seatbelt, metrics, two problems found and fixed

- **Goal**: evaluate M0 DEV-VAL with the stock `custom_evaluator` (sandboxed) and get the first pass@1.
- **Expected result**: a plausible pass@1 (30–70 %) with the stock pipeline.
- **Actions / results**: wrote `src/eval/evaluate.sh` (CWD = LCB root, offline HF, `sandbox-exec` with `src/eval/sb/eval.sb`), `src/eval/metrics.py` (pass@1, paired fixed/broken, exact McNemar via `math.comb` — sanity-checked: p(10,0)=0.00195, p(7,3)=0.344 — 10,000-resample bootstrap), `src/tok/tok_tests.py` (full-scale §5.4), `src/eval/saving.py` (E1 potential), A0 prompt option. First evaluation gave pass@1 = **0.0** → investigated instead of reporting it: the sandbox blocked the evaluator's loopback `Manager` socket (P10) → fixed + regression test → **0.4305**. Before that, the DEV-VAL generation showed 45 % truncation at 2,048 tokens (P9) → limit raised to 4,096, truncated answers regenerated.
- **Decision**: pipeline is trustworthy now (raw grading metadata inspected, 0 timeouts). Next: finish DEV-VAL at 4,096, evaluate; DEV-EDIT/SELECT at 4,096; choose TEST limit; E1 selection.

### 2026-11-27 — E5 — extension, guard, kernel, self-test (while M0 runs)

- **Goal**: build the editor harness of SPEC §8.1/§8.4 without guessing the pi API, and pass the self-test.
- **Expected result**: the three required tools only; ledger rows per response; abort on budget and money; guard blocks §1.1 families.
- **Actions**: read the installed docs and the official subagent example in full (see E5 checklist); wrote `session.mjs` (spawn + JSONL parsing + ledger + caps), `cli.mjs`/`index.ts`, `editor.ts` (child side), `mock-server.mjs` + `stub-provider.ts` (OpenAI-compatible scripted model), `selftest.mjs`; `src/guard/{denylist.json,guard.py,kernel.py}`; `tests/test_guard.py`. Bugs found by the self-test and fixed: `pass@1` as an unquoted object key (TS parse error), ledger path hoisting (P11), cost units (P12), kernel `chdir` before path resolution, stubbed `default_rng` used by the kernel itself, restricted `__import__` missing.
- **Result**: SELFTEST PASSED (20 checks); guard tests 4/4; kernel smoke test OK (exec, acts, logits, write_patch, static rejections).
- **Decision**: gate items done: tokenizer unit tests, identity (128-token), extension self-test, guard tests. Pending: full-scale tokenizer tests and the real TS sets (E1), full-length identity, GLM dry run (E5). Next: harness shakedown with GLM-5.4 on a provisional std set while M0 continues.

### 2026-11-27 — E5 shakedown with GLM-5.4 (real kernel, provisional std-8)

- **Goal**: exercise the whole harness with a real editor model and the real Python kernel before the paid gate.
- **Expected result**: an isolated 3-tool session that runs checks and submits; bugs surface here, not in the paid pilot.
- **Actions / results**: session `ed-glm-shakedown-1` (§6): completed in 63 min, 72 turns, submitted; two harness bugs found and fixed (P13, P14) + NOTES.md fallback (P15); the editor's own analysis (§6) correctly identified the provisional token set as nearly useless at token level and submitted a safe patch whose output is identical to M0.
- **Decision**: harness is ready for the E5 dry run, which waits for the real TS-std-8 (E1 ← M0 SELECT). M0 DEV-VAL redo ≈ 118/151 at 09:00.

### 2026-11-27 — E0.6 (DEV-VAL) — M0 reference at the 4,096 limit

- **Goal**: finish M0 DEV-VAL with the revised limit and get the reference pass@1.
- **Expected result**: pass@1 above the 2,048 reference (0.4305) because fewer answers are cut; truncation clearly below 45 %.
- **Actions**: 68 truncated answers regenerated at 4,096 (greedy prefixes deterministic, 83 kept); stock evaluation; breakdown.
- **Result**: pass@1 **0.4636** (+3.3 pp), truncation 35.8 % (expected lower), empty code 29 %, passing answers 916 tokens vs failing 3,108.
- **Decision**: DEV-VAL reference frozen; TEST limit = 4,096; M0 SELECT started 10:14 (critical path for E1), DEV-EDIT queued after it (reordered: SELECT first). Full-length identity test launched in the background.

### 2026-11-28 — ed-glm-2 (gate passed), P18/P19, pilot start

- **Goal**: A25: ed-glm-2 with the v1.4 harness; fix what it exposes; gate; pilot.
- **Actions**: first ed-glm-2 launch had no kernel (P18: sandbox denied exec; marked invalid, not an attempt); profile fixed; ed-glm-2 relaunched → completed with an explicit submit after 3 probe checks (input rows = weighted sums of sub-token embeddings; KL_in 0.711 → 0.478 on DEV-EDIT; recall 0.376 → 0.313). Its notes revealed: mini checks fail inside the sandbox (nested profile; P19) and it ran ≈ 4,600 candidate-row forwards through manual layer calls, invisible to F (relabelled as an automated sweep). Fixes: two-phase mini with the evaluator outside the kernel sandbox + strict kernel profile (no fork/exec/network); module proxies charging manual layer passes and injected embeddings against F; brief gained an "unverified findings" section. Tests: accounting (2), mini e2e under the sandbox (2 problems, 96 s), fork/exec denial, self-test, 25 light tests — all green; preflight 17/17.
- **Result**: ed-glm-2 patch on DEV-VAL probes (held-out): KL_in 0.326 (stat-v2 0.609), top1 0.906, emit_recall 0.286, emit_fp 0.0002 — the editor's input-row fix transfers; generation running.
- **Decision**: pilot started as planned in A25 (Astra, then Fable; 150 min each; GPU exclusive through the lock; one DEV-VAL probes + DEV-VAL-fast run per submitted patch). After the pilot: STOP and the Decision point.

### 2026-11-28 — P17: OOM in the kernel smoke test — triage, diagnosis, fix

- **Triage**: no leftover processes (OOM killed smoke test + kernel; the queue driver died too; the queue had been paused by me before the smoke tests, no queue job interrupted; stat-v2-safe complete: 97 outputs, metrics, recomputed probes emit_recall 0.116); free memory 43.5 GB before and after; the stdout-redirect edit was applied; all work committed (`743c87a`).
- **Diagnosis (measured)**: 3 model copies = 25.2 GB; lazy full-vocabulary chunks in the scan → peak 37.5 GB; unbounded cache 9–13 GB; MLX memory limit default 1.5× working set → swap instead of an exception. Table above.
- **Fix**: shared-tensor engines (`.eval()`!), chunked bf16 scan, cache cap 2 GB + memory limit 20 GB, `peak_memory_gb`, size refusals, RPC hygiene, lock + watchdog (`runs/jobwrap.sh`), queue runs every job through it.
- **Result**: targets met (1 copy; idle 8.4 GB; scan peak 9.5 GB; cache ≤ 1.8 GB).
- **Decision**: proceed to step 4 (memory tests, then the full smoke test once, 15-min limit).

### 2026-11-28 — Amendment v1.4 applied (A16–A26)

- **Goal**: apply v1.4: park TS-gain-32, build stat-v2-safe (A17), fix the harness (A18–A24), tests (A25), then ed-glm-2 and the gated pilot.
- **Actions**: A5 jobs terminated and marked; queue cleared; guard loosened (A19) with tests; kernel rewritten (wall limit, forward budget, fwd_patched, auto-submit, baseline_probe, seq_positions, CONTROL NLL in checks, 15-problem mini); editor.ts (warnings 50/75/90, truncation, durations, Seatbelt for the kernel); session.mjs (time-limit param, ABORT protocol with grace, last_message.md, auto/explicit submit flags, F used, sweeps); brief rewritten (A22); mini list fixed (A24); new tests 6/6; self-test passes. A bug in my efficient probe code (patched engine bypassed for the input-role rows) was found because the SELECT input-role numbers were absurd (KL 17 vs 0.6 on DEV-VAL) → fixed, SELECT probes re-run.
- **Result**: harness ready for the real-kernel smoke test after the A25 prep; stat-v2-safe pending the SELECT probes.
- **Decision**: continue per A25.

### 2026-11-28 — A11 step 3: stat-v2 on TS-gain-32 (DEV-VAL-fast) — and the probe bottleneck (D23)

- **Goal**: measure the formula arm on the main set before the editors get it.
- **Expected result**: worse than on TS-std-8 because the gain tokens are emitted far more often (18,648 occurrences in the generated text).
- **Actions**: first A5 probe run exposed a per-document probe cap and GB-sized logits per probe (2 h for one arm) → queue paused between jobs (A6), job stopped, `probes.py` rewritten (D23), A5 probes re-queued; `stat-v2_gain32` generation ran on the 97 eos problems.
- **Result**: pass@1 0.1237 (Δ −56.7 pp), 70 % truncated, 57 % empty code, +198 % tokens, CONTROL NLL +0.154.
- **Decision**: recorded; continue with A5 probes → ed-glm-2. The pilot runs regardless (A12).

### 2026-11-28 — A11 step 1: stat-v2 on TS-std-8 (probes + DEV-VAL-fast)

- **Goal**: test whether the `stat` input row (δ) caused the damage (A3).
- **Expected result**: if the δ term was the cause, stat-v2 should be close to M0; if emission itself derails continuations, it still harms.
- **Actions**: `run_arm.sh statv2 … --fast` (97 eos problems; M0 reported on the same subset); same-subset token totals fixed in `metrics.py` (whole-run totals were previously compared across different problem counts — caught here because the subset differs from the full part).
- **Result**: stat-v2 harms (0.3608 vs 0.6907; Δ −33.0 pp); emission of `` ` in range(` `` makes the model continue as after a bare `(`; +34 % tokens.
- **Decision**: H3 refuted for stat-v2; proceed to step 2 (A5 probes on TS-gain-32). The pilot runs regardless of stat-v2 harming (A12).

### 2026-11-28 — A14: `tools/saving_potential.py` (CPU, while the GPU ran A11 step 1)

- **Goal**: standalone saving-potential estimator for the user's production logs (A14).
- **Actions**: wrote the tool (time split 80/20, §5.3 candidates 2–4 old IDs with separate input/output frequencies and df ≥ 3, overlap-aware lazy greedy up to m = 2048, held-out saving by actual greedy re-tokenisation at m = 32/128/512/2048, JSON output + top-50, `--no-strings`), README, synthetic test. Bugs fixed during the test: `transformers` 5 returns a `BatchEncoding` dict from `apply_chat_template` (took its keys as IDs), list-vs-tuple hashing in the position index, an eager full-decode removed, O(occurrences) coverage marking instead of a full rescan per pick.
- **Result**: test OK (28 candidates on the synthetic file; held-out output saving 0.67 on deliberately repetitive data); no raw log text in any output.
- **Decision**: delivered; not used in the project pipeline (the project keeps `src/tok/select.py` with its LCB-specific rules).

### 2026-11-28 — Amendment v1.3 applied (A9–A15); E3 arms recorded

- **Goal**: apply v1.3 without breaking the queue; record the E3 results that finished meanwhile.
- **Actions**: DEV-VAL-fast implemented (runner `--subset-from-eos`, padded evaluator file, subset-restricted comparison, label) and verified on a 2-problem scratch run; queue rewritten to A11 steps 1–4 (pilot and step 6 in gated files); `exp_dev_val` terminated cleanly (SIGTERM, 16 partial outputs kept, `stopped_by_user`), probes kept; mean / last-first / input-only recorded; Status/table/Conclusions refreshed (A15); SPEC.md amended.
- **Result**: H1 confirmed; input role: mean 5.7 vs E₀[t_k] 0.6 (KL_in); `exp` ≈ `last-first` in the probes.
- **Decision**: continue with the A11 queue; A14 tool on CPU meanwhile; after the pilot → Decision point and STOP.

### 2026-11-28 — Amendment v1.2 applied (A1–A8)

- **Goal**: apply the user's amendment without interrupting the running `mean_dev_val` job.
- **Actions**: pilot lines removed from the queue (parked in `runs/queue_pilot_GATED.txt`); queue rewritten in the amended order with a pause-aware prelude (A6); `stat-v2` built and frozen (A3: U_new/b identical to `stat`, E_in = E₀[t_k], sha256 `9e0337ae…`); ridge queue lines switched to `--input-from patches/statv2_std8` (A4); A5 job written (`src/eval/a5_probes.sh`: TS-gain-32 patches, DEV-VAL probes, start-state choice); A7 metrics implemented in `metrics.py` (+ `summarize.py` columns) and applied to `stat_dev_val`; A8 hygiene; SPEC.md amended.
- **Result**: no GPU job interrupted; `mean_dev_val` still running.
- **Decision**: continue the loop; the A1 stop condition (two more GLM failures) is the only reason to come back to the user.

### 2026-11-28 — E3/E4 — first arm result (stat on DEV-VAL)

- **Goal**: measure the static arms and the formula arm on DEV-VAL with the fixed pipeline (probes → generation → stock evaluation → metrics → side effects).
- **Expected result**: mean/`stat` emit few new tokens (H1) and the input role is the weak point (H2).
- **Actions**: queue ran `stat_dev_val` (the four static arms had failed instantly on a `run_arm.sh` bug — `$ARM_$PART` parsed as `ARM_`; fixed, re-queued); `stat`/controls recomputed with the corrected α rule; dry run `ed-glm-1` (§6) ran and ran out of time without a submission; time warnings added; pilot queued.
- **Result**: `stat` → pass@1 0.2517 (Δ −21.2 pp, harms); output role works in generation (use_rate 0.62); input role breaks continuations (KL_in 6.2; syntax errors 20.5 %).
- **Decision**: H2 confirmed for the `stat` input row, H3 refuted for `stat`; continue the queue (mean, exp, last-first, input-only, pilot sessions, ridge, stat-rand, ridge-arm, M0 TEST). The input-role construction is the problem to beat for the editors.

### 2026-11-27 — E1 — token sets, tokenizer tests, saving potential, gate

- **Goal**: freeze the four token sets with the SPEC §5.3 procedure on real M0 answers; measure the potential by re-tokenisation; decide the E1 gate.
- **Expected result**: std sets save little; gain sets a few percent; greedy ≈ optimal.
- **Actions**: M0 SELECT finished 17:26 (352 answers). CODE-AUX completed with the answers (908 docs, sha256 `0adaff8d…`). Three selection runs were needed to get the sets right: (1) the first real run ranked prose connectors first and produced *no* std sets (the global greedy never reaches std expressions) → std family ranked separately (D21); (2) my std definition admitted keyword-only fragments (` is 0.`, ` (if`) and `self` → tightened (needs a stdlib module or builtin); (3) prose like ` array.` passed → in-code filter (D20). Full-scale §5.4 tests on the four sets: all pass.
- **Result**: potential output saving on DEV-VAL 0.18 / 0.24 / 3.65 / 5.36 % (std-8 / std-32 / gain-32 / gain-128); M0 output 75 % prose; tokenizer merges `(` with the next character.
- **Decision**: **gate → TS-gain is the main set**; mechanics continue on TS-std-8 as planned by the SPEC (E3/E4 use TS-std-8; R5 uses TS-gain-32). Next: build E3/E4 patches; run `collect_select` → `stat` → `ridge` in the background while M0 TEST runs.
