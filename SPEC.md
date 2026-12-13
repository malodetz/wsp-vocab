# SPEC v2 — Vocabulary editing by weight-space programming, measured in target forwards (NFE)

Version 2.0, 2026-11-29. Replaces SPEC v1.4 (archived in `docs/v1/SPEC_v1.md`, results in `docs/v1/REPORT_v1.md`).
Audience: the pi orchestrator agent running on WSL2 (RTX 4070 Ti 12 GB VRAM, 32 GB RAM) and any human picking up the repo.
Language of all artefacts: English.

---

## 0. How to use this document

- Read §1 (constraints) and §2 (what v1 established) before touching anything. §3–§4 explain why v2 changes the objective.
- Work phase by phase (§8). Every phase has an entry condition, deliverables, an acceptance test and a stop rule. Do not start a phase whose entry condition is not met.
- Record everything in `REPORT.md` (new file, v2 numbering; v1 report stays frozen in `docs/v1/`). Tag every claim `[measured]`, `[inference]` or `[hypothesis]`. Never delete a report entry; append corrections.
- Paid editor sessions (OpenRouter) need an explicit user authorisation per session (§10). Everything else in this spec is pre-authorised.
- The kickoff and resume prompts for pi are in §13.

---

## 1. Goal and hard constraints

Goal: reduce the number of **target-model forward passes** needed to produce the same answers (same or better pass@1 on code generation) by changing the vocabulary — merged tokens for frequent multi-token spans — **without any training**: only direct, hand-designed or formula-derived edits of the weights.

Hard constraints (unchanged from v1 unless marked):

1. **No fine-tuning, no gradients, no optimisers.** Weights are edited directly. The no-train guard (`src/guard/`) blocks autograd, optimisers and solver calls inside editor sessions; `ALLOW_CLOSED_FORM_FOR_EDITOR=false` stays.
2. Closed-form solvers (lstsq / ridge) exist only as an **orchestrator-run reference arm**, labelled `fitting = closed form`, and never count towards the verdict "works without fine-tuning".
3. Statistics-based constructions (means, differences of means, norms, mixtures of existing rows) computed by the orchestrator are allowed and are the main no-LLM arms (v1 `stat`, `stat-v2`, `stat-v2-safe`).
4. The **editor** is an LLM agent (pi subagent through the `ext/wsp-editor` extension) that writes weight values with code it writes itself; it has three tools only (`wsp_python`, `wsp_check`, `wsp_submit`), runs in a sandbox and sees no held-out data.
5. **New in v2 — fixed vocabulary size by default.** New tokens replace existing rows (§6.2) so that every weight matrix keeps its shape. Adding rows (v1 mode) remains a comparison arm.
6. **New in v2 — the metric is NFE with speculative decoding on** (§5). Token saving alone is no longer a success criterion.
7. Held-out discipline: TEST is never seen by any agent (this includes `runs/m0_test/` and every `runs/*_test/`, kept only for the final orchestrator-run comparison); DEV-VAL is seen only by the orchestrator; editors see SELECT and DEV-EDIT only. Nothing is tuned after a DEV-VAL number is seen (freeze lists + sha256 before measuring).

---

## 2. What v1 established (Qwen3.5-4B, MLX on a MacBook, greedy, non-thinking)

All numbers `[measured]` in v1; details and run paths in `docs/v1/REPORT_v1.md` and `report_assets/summary_table.md`.

| Arm | What | pass@1 | Δ vs M0 | realised output saving |
|---|---|---|---|---|
| M0 | original model, DEV-VAL (151 problems) | 0.4636 | — | — |
| M0 | DEV-VAL-fast (97 problems where M0 stops before the 4,096 limit) | 0.691 | — | — |
| mean / last-first / input-only | trivial rows (TS-std-8) | = M0 | 0 | 0 (never emitted) |
| stat | formula rows from activations | 0.252 (DEV-VAL) | −21.2 pp | 0.15 % |
| stat-v2 | output row from activations, input row E₀[t_k] | 0.361 (fast) | −33.0 pp | 0.37 % |
| **stat-v2-safe** | stat-v2, 3 of 8 tokens kept by a SELECT top-1 rule | **0.629 (fast)** | **−6.2 pp** | 0.1 % |
| stat-v2, TS-gain-32 | 32 high-gain tokens | 0.124 (fast) | −56.7 pp | 3.5 %; CONTROL ΔNLL +0.154 |
| ed-glm-2 | GLM-5.4 editor, input rows = sub-token blends | 0.474 (fast) | −21.6 pp | 0.4 % |
| ed-astra-2 | GPT-6 Astra editor, 9.96 USD | 0.443 (fast) | −24.7 pp | 0.3 % |
| ed-fable-2 | Claude Fable 5.2, destructive S2 body edit, auto-submitted after budget abort, 18.01 USD | 0.155 (fast) | −53.6 pp | — (not an editor result) |
| gain-safe (A27) | TS-gain-32 filtered by top-1 rule | stopped at gate: 2/32 kept, potential 0.13 % | — | — |

Lessons that drive v2:

- **L1 — The output role is easy, the input role is not.** A formula output row (difference of mean final hidden states) makes the model emit the merged token at the right places (use_rate 0.6–0.8 in generation). But after reading the merged token the model continues as if it had read only the last sub-token; answers derail immediately. Editors reached a common floor KL_in ≈ 0.48 with input-row-only patches. A clamp experiment (editor-reported, unverified) showed the deviation is re-created at every layer: restoring the residual state at all layers fixes the continuation, any single layer does nothing.
- **L2 — The potential was small to begin with.** On v1's own outputs the ceiling for code-restricted token sets was 3.65 % (32 tokens) and 5.36 % (128 tokens). The Qwen tokenizer already merges `(` with the next character, so many idioms are single tokens.
- **L3 — 75 % of M0's output tokens are outside code blocks** (prose, explanations, repeated code; re-measured in the handoff: 75.1 % of 1.24 M output tokens over 653 M0 answers; 130 of 653 answers contain no closed code block). 36 % of DEV-VAL answers are truncated at 4,096 tokens. A prompt asking for code only could save far more forwards than any vocabulary edit — it must be measured first (§8, P1).
- **L4 — Teacher-forced probes did not predict generation harm.** Patches with similar KL_in had very different pass@1. Spurious emissions caused 14–30 % of the harm. Generation-based checks (mini) are required before any decision.
- **L5 — Harness issues cost money.** Two paid sessions died on the memory watchdog, one S2 route on a bug, and the auto-submit submitted a patch that its own probe check had flagged for side effects (fixed in v2, §9).

---

## 3. Literature review (what others report)

Weight-space programming (WSP) with LLM editors:

- Hu et al., "Exploring Weight-Space Programming" ([arXiv 2611.09382](https://arxiv.org/html/2611.09382v1)): GPT-6 Astra edits Qwen3.5-0.8B/9B; on 0.8B MATH-500 +29.45 from changing 1,023 BF16 values in one MLP down-projection column of layer 23; 6 of 16 trajectories kept the original; dev gains did not transfer at 9B. Blog: [Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/).
- Self-rewriting ([arXiv 2611.21885](https://arxiv.org/html/2611.21885)): Qwen3.5-27B rewrites itself 22.4 → 29.6 %; 2B/4B/9B fail; budget of 20 forwards and 200 code runs; **embedding and head were excluded** from the editable set. Related: Self-WSP on Qwen3.5-0.8B ([arXiv 2611.28833](https://arxiv.org/pdf/2611.28833)), SelfWrite recursive low-rank edits ([arXiv 2611.29513](https://arxiv.org/html/2611.29513v1)).
- WSP survey ([preprints 202611.2644](https://www.preprints.org/manuscript/202611.2644)): 70 reports; **a simpler non-WSP method matched the WSP result in 34 of 54** cases where one was tried; turning thinking off recovered 94 % of one reported gain. → v2 makes non-weight baselines mandatory (§8, P1).

Vocabulary changes without (or with little) training:

- Token Distillation ([arXiv 2505.20133](https://arxiv.org/html/2505.20133)): new **input** embeddings by matching hidden states of the original tokenization (MSE), ≤ 25 sequences per token, < 10 minutes; does not learn output embeddings; on AdaptiVocab tokens it nearly recovers the original quality. Uses gradients → **not allowed here**, but it is the natural upper bound for the input role and a reference for what "fixing the input role" means.
- AdaptiVocab ([arXiv 2503.19693](https://arxiv.org/html/2503.19693)): **replaces the lowest-frequency tokens at fixed V** with domain n-grams, exponential initialisation, ~25 % token savings — but needs light fine-tuning of embeddings, head, first and last layers; poor without it.
- From Tokens to Words ([arXiv 2410.05864](https://arxiv.org/html/2410.05864)): models detokenise multi-token words in early layers ("inner lexicon"); new input embeddings can be read off the earliest layer where the word representation forms (Patchscopes), with a short trained refinement. FragMend / Defragmenting ([arXiv 2604.16656](https://arxiv.org/pdf/2604.16656v2)) uses Qwen3.5-4B and notes the 4B is an exception, attributed to thinking tokens.
- Training-free transplantation by OMP ([arXiv 2506.06607](https://arxiv.org/html/2506.06607)): works for many tasks, but a number-tokenization mismatch kills GSM8K. zip2zip ([ar5iv 2506.01084](https://ar5iv.labs.arxiv.org/html/2506.01084)): adaptive merged tokens, GSM8K 0.82 → 0.15 without adaptation. Both are warnings that merged tokens break reasoning-heavy outputs.
- In-place tokenizer expansion ([arXiv 2607.15232](https://arxiv.org/html/2607.15232)): 65K → 128K tokens, decode −7–9 %. Vocabulary customisation ([arXiv 2509.26124](https://arxiv.org/html/2509.26124v1)): appended merges never increase token counts; +30K tokens cost ~+1 % forward time and give 20–30 % throughput, but required full training. Thunder-Tok ([arXiv 2506.15138](https://arxiv.org/html/2506.15138v2)), SuperBPE ([NSF PAR 10631158](https://par.nsf.gov/servlets/purl/10631158)), ZeTT ([arXiv 2405.07883](https://arxiv.org/abs/2405.07883)); a code-specific tokenizer needed > 50 B tokens of fine-tuning to recover ([Dagan et al.](https://arxiv.org/html/2402.01035v1)).
- Under-trained tokens ("Magikarp", [arXiv 2405.05417](https://arxiv.org/pdf/2405.05417)): thousands of vocabulary entries are effectively never trained (Qwen1.5: > 2,000 confirmed); detection by embedding statistics, verification by a repetition prompt (probability < 1 %). These rows are the natural reservoir for replacement.

Speculative decoding (the competing way to cut NFE):

- vLLM speculative decoding ([docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)), SGLang ([docs](https://docs.sglang.io/docs/advanced_features/speculative_decoding)); MTP for inference ([arXiv 2502.09419](https://arxiv.org/abs/2502.09419)); DeepSeek-V3 MTP shares embedding and output head with the main model ([arXiv 2412.19437](https://arxiv.org/html/2412.19437)); DeepSeek-V4 uses a 128K vocabulary, MTP depth 1 and evaluates at temperature 1.0 ([arXiv 2606.19348](https://arxiv.org/html/2606.19348)).
- Model-free drafting: SuffixDecoding ([arXiv 2411.04975](https://arxiv.org/html/2411.04975)) reaches 2.11 accepted tokens per step on Magicoder; REST ([arXiv 2311.08252](https://arxiv.org/html/2311.08252)). A token-set built for vocabulary merging is exactly a draft dictionary for these methods → a mandatory baseline.

What this implies for v2 `[inference]`:

1. Nobody reports a training-free vocabulary change that keeps reasoning/code quality; every successful system trains at least the embeddings. Our v1 result (input role fails) is consistent with the literature, not a harness artefact.
2. The spans that merge best (frequent, deterministic continuations like `for i in range(`) are the spans a drafter already accepts. With speculative decoding on, the realised NFE saving of merging can be much smaller than the token saving. This must be measured, not assumed.
3. Replacing under-trained rows (AdaptiVocab-style, fixed V) is the cleanest way to keep the serving stack unchanged; its weak point (needs FT) is the input role, i.e. the same problem as v1.

---

## 4. Handoff measurements (done before v2, no GPU)

Scripts in `tools/handoff/`, results in `runs/handoff_x1/`. All `[measured]` on tokenizers and raw embedding/head matrices fetched by HTTP range requests (`tools/handoff/rangefetch.py`), no model forward.

### 4.1 X1 — the replacement reservoir (`x1_reservoir.json`)

| | Qwen3.5-4B | DeepSeek-V4-Flash-0731 |
|---|---|---|
| tokenizer size / matrix rows | 248,070 / 248,320 → **250 padding rows** (never produced by the tokenizer; near-identical rows, norm ≈ 0.4447) | 129,280 / 129,280 → 0 padding rows |
| embeddings | tied | untied (separate embed and head) |
| added special tokens | 26 | 1,283, of which **1,217 placeholders** (IDs 128000–129261: 800 `<｜place▁holder▁no▁N｜>`, 415 `<|place_holder_mm_span_N|>`) |
| code corpus (code_aux + M0 outputs) | 7.16 M tokens, 3.61 bytes/token, 31,372 IDs used, **216,698 never used** | 6.93 M tokens, 3.73 bytes/token, 24,640 IDs used, **104,640 never used** |
| Magikarp-style candidates (top 2 % by cosine to the padding mean / by input norm / by head cosine) | 4,960 (4,949 never in code; Latin-1 bytes, long Chinese strings, `ForCanBeConverted…`) | 2,559 by input norm (1,018 never in code); 2,559 by head cosine (2,540 never in code; e.g. `ultatua`, `ĠDelaL`, `EDMFunc`) |
| exclude | — | `dspark_noise_token_id` 128799 is a placeholder → never reuse |

Conclusion: both models have far more never-used-in-domain rows than any sensible token set needs (≤ 2,048). The cheapest reservoir is the padding rows (Qwen, 250) and the placeholders (DeepSeek, 1,217), because no tokenizer string has to be removed.

### 4.2 X2 — output saving potential with prose included (`x2_potential_*.json`)

`tools/saving_potential.py` on the 653 M0 answers (80/20 time split, prose included, held-out numbers):

| tokenizer | m = 32 | m = 128 | m = 512 |
|---|---|---|---|
| Qwen3.5-4B | 8.7 % | 14.6 % | 22.5 % |
| DeepSeek-V4 | 6.7 % | 12.4 % | 20.0 % |
| Qwen3 | 6.9 % | 12.8 % | 20.5 % |

v1's code-restricted selection gave 3.65 % (m = 32) and 5.36 % (m = 128). Top candidates now include prose (`, we`, ` of the`) and code (` for i in range`, ```` ```python\n ````). Large m only makes sense with fixed-V replacement (§6.2), and a large share of the gain is prose — which a concise prompt may remove anyway (L3).

### 4.3 X3 — drafters attached to the vocabulary

- **DeepSeek-V4-Flash-0731** ships a DSpark speculative module ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731); vLLM `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'`, SGLang `--speculative-algorithm DSPARK`; the card recommends temperature 1.0, top_p 0.95 for agentic use). Config: `num_nextn_predict_layers 1`, `dspark_block_size 5`, `dspark_target_layer_ids [40,41,42]`, `dspark_markov_rank 256`. Weights `mtp.0`–`mtp.2`; `mtp.2.markov_head.markov_w1/w2` are **vocabulary-sized [129280, 256]**; the draft shares embed and head with the main model. → Replacing one token in DeepSeek touches four vocabulary-sized matrices: embed, head, markov_w1, markov_w2.
- **Qwen3.5-4B** has a native MTP-1 head (`mtp_num_hidden_layers 1`, `mtp_use_dedicated_embeddings false`, 15 `mtp.*` tensors; vLLM ≥ 0.17 `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`, [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-4B)). Known issues: native MTP can be slower than no MTP ([vllm#47277](https://github.com/vllm-project/vllm/issues/47277)); text-only loading ([QwenLM issue 64](https://github.com/QwenLM/Qwen3.8/issues/64)).
- **Qwen3-4B + DeepSpec drafters** — the closest small analogue of DeepSeek's setup. [DeepSpec](https://github.com/deepseek-ai/DeepSpec) releases three drafters for the same target `Qwen/Qwen3-4B`: `deepseek-ai/dspark_qwen3_4b_block7` (DSpark, same family as DeepSeek-V4-Flash), `deepseek-ai/eagle3_qwen3_4b_ttt7` (EAGLE-3), `deepseek-ai/dflash_qwen3_4b_block7` (DFlash), plus 8B/14B and gemma-4-12B variants; its evaluation script measures speculative acceptance on benchmarks including livecodebench (default configs assume 8 GPUs; reduce `CUDA_VISIBLE_DEVICES`). Facts read from the DSpark checkpoint config: 1.39 B parameters, `Qwen3DSparkModel`, 5 layers, block size 7, `target_layer_ids [1,9,17,25,33]`, **own** `embed_tokens [151936, 2560]` and own untied `lm_head`, `markov_w1/w2 [151936, 256]`, confidence head [1, 2816], `mask_token_id 151669` = the first padding row → exclude from the reservoir. Qwen3-4B: tied, matrix rows 151,936 vs tokenizer 151,669 → 267 padding rows (266 usable).
- EAGLE-3 drafters use their own reduced draft vocabulary with a `d2t` mapping (e.g. [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)); a replaced token must be added to the draft vocabulary mapping or it can never be drafted.

---

## 5. The v2 objective: NFE, not token count

Definitions (per problem, then averaged over problems; paired against the reference arm on the same problems):

- `L_tok` — output tokens of the answer in the arm's vocabulary.
- `NFE_tgt` — target decode steps attributable to each request, counted from the engine (prefill, including any token produced by prefill, reported separately). With speculative decoding count actual verify steps, including those with zero accepted draft tokens; separately report mean tokens committed per verify step, τ. Do not infer the counter from visible response length: EOS, truncation, and verification may change that relationship. State the batching policy and report engine forward calls and wall-clock separately for batched runs.
- `B` — output bytes; `bytes_per_fwd = B / NFE_tgt` (vocabulary-independent).
- Primary metric: **change in decode target steps per solve**: total target steps over all attempts, including failed attempts, divided by total successful attempts. Undefined if there are no solves. Measure with the drafter ON, subject to Δ pass@1 ≥ −1 pp; report paired bootstrap 95% intervals by resampling problems with all their seeds. Also report mean target steps per attempt, wall-clock decode tokens/s and bytes/s, drafter-OFF numbers, use_rate, spurious emissions, and CONTROL ΔNLL.

Why replacement rather than adding rows `[inference]`: for small m the FLOP difference is negligible (128 extra head rows on 248,320 = +0.05 % of head FLOPs). The real benefits of fixed V are (a) no shape change anywhere — serving configs, CUDA graphs, tensor-parallel divisibility, vocabulary-sized drafter matrices (DSpark `markov_w1/w2`, EAGLE `d2t`) all stay valid; (b) m can grow to thousands without growing the head. Be explicit about this in the report: the per-forward cost is unchanged in both modes; the gain must come from fewer forwards.

Composition risk with speculative decoding (must be measured, §8 P5): merged tokens cover exactly the predictable spans; the drafter already accepts those spans, so τ may fall when they are merged (fewer "free" accepted tokens per step), and an unadapted drafter cannot draft the new IDs at all. Report τ for every arm, with and without drafter adaptation.

---

## 6. Design decisions

### 6.1 Idea 1 — a sampled, diverse corpus of the model's own outputs

The production model runs at temperature 0.2 (DeepSeek-V4-Flash-0731 in SGLang); v1 used greedy outputs only. v2 builds the token statistics on sampled outputs:

- Generate with vLLM at **T = 0.2** (production) — and T = 1.0 / top_p 0.95 as a sensitivity arm (the DeepSeek card's recommendation) — **n = 8 samples per problem** on SELECT problems of LCB `codegeneration`, plus the other LCB scenarios (`selfrepair`, `testoutputprediction`, `codeexecution`, [LCB paper](https://arxiv.org/html/2403.07974), [repo](https://github.com/livecodebench/livecodebench)) **restricted to problems whose contest date falls in the SELECT window** (the scenarios reuse the same problems; anything later leaks DEV/TEST), plus external code sets that contain no LCB problems.
- Uses of the corpus: (a) token selection (frequency, gain), (b) positives/negatives for formula rows (more contexts per token → better calibration of emission, fewer spurious emissions, L4), (c) estimates of the input-role deviation per token.
- Report: stability of the selected set across sampling seeds (Jaccard at m = 32/128/512), held-out saving on sampled vs greedy outputs, and per-scenario saving.
- Evaluation becomes stochastic too: pass@1 = mean over n = 4 seeds per problem at T = 0.2 (plus the greedy number for continuity with v1). Paired comparisons are per problem (mean over seeds), CI by bootstrap over problems; seeds cannot be paired token-for-token across different vocabularies.

### 6.2 Idea 2 — fixed-V replacement

A new token a = (t₁…t_k) takes over an existing row r from the **reservoir**, in this order of preference:

1. padding rows beyond the tokenizer (Qwen3.5-4B: 250; Qwen3-4B: 266 after excluding the DSpark mask token);
2. placeholder added tokens (DeepSeek: 1,217, excluding 128799);
3. under-trained vocabulary entries: Magikarp candidates verified by a repetition probe (model asked to repeat the token, probability < 1 %), never used in the domain corpus, and **leaf tokens of the BPE merge graph** (r is not an input of any merge) — otherwise removing r changes the tokenization of other strings.

Tokenizer rules:

- Encoding stays ID-level as in v1 (`src/tok/patch.py`): tokenize with the original tokenizer, then merge ID sequences left-to-right, longest match. This guarantees the original segmentation everywhere else.
- For a reused vocabulary entry (case 3): the original string of r must still be encodable without r (remove r's merge; byte-level fallback guarantees encodability). Acceptance test: re-tokenise CONTROL + code_aux + a general-text sample; the token sequence must be identical to the original wherever r did not occur, and decode(encode(x)) == x for all texts.
- Serving: vLLM/SGLang need decoding of r to a's string. Options: register a as an added token on ID r (literal matching on encode — measure how often it differs from the ID-level merge; boundary cases such as a matching inside a longer identifier), or pass `prompt_token_ids` from our tokenizer and patch only the detokenizer. Record which one is used per arm.
- **Tied models** (Qwen3.5-4B, Qwen3-4B): in replacement mode the input and output role share one row r. Options, all to be compared: (i) one shared row (compromise), (ii) **untie** the embedding (copy E into a separate head; same FLOPs, +1.27 GB for Qwen3.5-4B in bf16 — allowed: it is a weight edit, not training), (iii) untied testbed. Untying is scope `S1u`.

Rows to write for each replaced token (scope `S-D`, new): target embedding row, target head row, and the drafter rows that index the vocabulary — DSpark draft `embed_tokens[a]`, draft `lm_head[a]`, `markov_w1[a]`, `markov_w2[a]`; EAGLE-3 `d2t`/draft head. Starting constructions (no LLM): draft embed and head by the same formula as the target rows applied to the drafter's own hidden states; `markov_w1[a] ≈ w1[t_k]` (a is the previous token for the next draft step, it should behave like the last sub-token), `markov_w2[a] ≈ w2[t₁]` (as an output a starts like t₁). These are hypotheses; measure τ.

### 6.3 Input role — directions for v2

v1 showed one embedding row cannot carry the sequence's effect (L1). Directions, from cheapest:

1. Better input rows with more data (Idea 1): weighted blends of sub-token embeddings chosen per token by a teacher-forced scan (the v1 editor's best mechanism), now on sampled contexts.
2. Early-layer detokenization (From Tokens to Words): the state the model builds at the last sub-token in layers 1–4 is the target; search for an input row whose early-layer state matches it — by hand-designed formulas or by the editor; no gradients.
3. Token-conditioned per-layer residual corrections (in the spirit of Gemma 3n per-layer embeddings, [Gemma 3n](https://ai.google.dev/gemma/docs/gemma-3n)): a small table indexed by token ID added to the residual stream at chosen layers. This is an architecture change (extra lookup per layer, still O(1) per token, no FLOP change worth counting) — **research arm only**, labelled as such; values must come from formulas (mean residual deviation per token and layer), not from fitting.
4. Disable tokens whose input role cannot be fixed (stat-v2-safe principle): keep only tokens that pass a generation filter. This is the safe floor.
5. Token Distillation is a literature reference only. Do not run it, or any other gradient-based comparison, as part of this project.

---

## 7. Environment (WSL2)

Hardware: RTX 4070 Ti 12 GB, 32 GB RAM. Run `bash tools/wsl_setup.sh` once; it checks bubblewrap (user namespaces; Ubuntu 24.04 AppArmor note, see [this write-up](https://dev.to/gabrielanhaia/ubuntu-2404-restricts-user-namespaces-thats-why-your-agents-sandbox-wont-start-5abm)), the GPU from WSL ([vLLM GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)), creates `.venv` (torch CUDA + HF), `.venv_vllm` (vLLM ≥ 0.17), `.venv_lcb` (LCB evaluator pinned as in v1: LCB @ `28fef95`, `datasets<4`, `anthropic==0.42.0`), installs pi, then runs the sandbox test and the extension self-test.

Rules:

- **One model-holding process on the GPU at a time** (lock file, as v1 `runs/jobwrap.sh`; port the watchdog to VRAM via `nvidia-smi` and RAM via process-tree RSS). Never SIGSTOP a GPU job.
- vLLM for all generation (M0 corpus, evaluation runs); HF/torch for probes, kernels and patch building. vLLM loads patched weights from a saved checkpoint directory (base files + replaced tensors), never from in-memory objects.
- Qwen3.5 has 24 Gated-DeltaNet linear-attention layers; HF needs the fast kernels (flash-linear-attention / causal-conv1d) or it falls back to slow torch code — check and record which path runs.
- Memory budgets: Qwen3.5-4B bf16 ≈ 8.4 GB weights; with vLLM `--gpu-memory-utilization 0.85` and max-model-len 8,192. Qwen3-4B bf16 8 GB + DSpark draft 2.8 GB is tight on 12 GB: try bf16 with small batch first; fall back to `Qwen/Qwen3-4B-FP8` for the target in generation-only runs (record it; probes stay bf16 on the HF side, layer-by-layer offload if needed).
- Sandboxes: evaluator `src/eval/evaluate.sh` uses Seatbelt on macOS and bubblewrap on Linux (`WSP_EVAL_UNSANDBOXED=1` only for debugging); the editor kernel is wrapped by `ext/wsp-editor/sandbox.mjs` (bwrap with `--dev-bind /dev` so CUDA and `/dev/dxg` work; network off; writes only in the session directory; refuses to run unsandboxed unless `WSP_ALLOW_UNSANDBOXED=1`).
- pi: upstream `@earendil-works/pi-coding-agent` (tested 0.74.2 in the handoff; the extension detects optional flags such as `--no-mcp`). `.pi/settings.json` disables auto-compaction (a compaction call is an unaccounted extra model call and changes the editor's context).

**Amendment 2026-11-29 (D7, user decision; the text above stays as written):**

- **New primary NFE testbed T3** = `LiquidAI/LFM2.5-2.6B` (HF commit `7141b56cd4650af95c7c7b86983443aed050c96a`; `Lfm2ForCausalLM`: 30 layers = 22 short-conv + 8 GQA attention, 32/8 heads, tied embeddings, 128,000 vocab rows) + `LiquidAI/LFM2.5-2.6B-DSpark` (HF commit `458cedab07d0f7b2b05700c77e1aa463d43d6f04`; 327.7M drafter: 5 attention layers, block 9, Markov head rank 256, confidence head; **no embedding/lm_head of its own — it reuses the target's**; its only vocab-sized tensors are `markov_head.markov_w1/w2` [128000, 256]). This is the tensor set a DeepSeek-V4 replacement touches (embed, head, markov_w1, markov_w2), and it fits the 12 GB card (5.02 + 0.61 GB bf16, ~16 KiB KV per target token).
- **NFE engine: SGLang** (the production engine), a version that includes DSpark-for-LFM2 (sgl-project/sglang PR #31041, merged 2026-08-31); own venv `.venv_sglang` (`tools/wsl_setup.sh --with-sglang`). vLLM is kept only for the optional P0' step 7.
- `Qwen/Qwen3.5-4B` stays the v1 continuity reference on the torch backend (P0 gates 1–2 passed); it is no longer the NFE testbed. T2 (Qwen3-4B + DeepSpec drafters) is deferred (same weight-size problem, REPORT.md P30).
- LFM2.5-2.6B always thinks (no switch): v1's non-thinking numbers (75.1 % prose etc.) do not transfer and are re-measured.
- Memory as measured on this host (REPORT.md §12): RAM 23.5 GiB (user `.wslconfig` 24 GB + 16 GB swap); Windows holds ~1.1 GiB of the 12.28 GB VRAM; thresholds derive from MemTotal (`src/guard/meminfo.py`); VRAM is read from the engine's/torch counters, not from `nvidia-smi` (unreliable under WSL).

---

## 8. Phases

Each phase ends with a REPORT entry and a commit `P<n>: <what>`. Times are guidance; if a phase step takes > 2× its estimate, stop it, record why, and re-plan (v1's 40-minute rule).

### P0 — Port MLX → PyTorch/CUDA (entry: setup done)

The v1 code depends on MLX throughout (`src/guard/kernel.py`, `src/probes/probes.py`, `src/model/patched.py`, `src/model/base.py`, `src/baselines/*`, `src/model/facts.py`, tests). Introduce a backend layer (`src/backend/`: `mlx` and `torch`), select with `WSP_BACKEND=torch|mlx`, keep MLX working (the Mac remains a valid host), port module by module. Generation moves to vLLM (`src/eval/runner.py` gets a vLLM path with `prompt_token_ids` and the patched checkpoint).

First regenerate the ignored problem files without changing the frozen split manifests:

```bash
(cd data/lcb_raw/LiveCodeBench && ../../../.venv_lcb/bin/python ../../../tools/dump_lcb_meta.py)
.venv/bin/python src/eval/make_splits.py --materialize-frozen
.venv/bin/python -m pytest -q tests/test_splits.py
```

The question ids must equal the committed `data/*/ids.txt` (frozen v1 splits: SELECT 352 / DEV-EDIT 150 / DEV-VAL 151 / TEST 402). Regenerate the corpora only if `data/code_aux*.jsonl` / `data/control.jsonl` are missing (they are committed).

Acceptance tests (all must pass before P1):

1. Identity: zero patch → patched forward equals base forward exactly (bf16, max abs logit diff 0) on 50 SELECT prefixes of 128 tokens (port of `src/model/identity_test.py`).
2. CONTROL NLL of the base model within 0.01 of `runs/control_nll_base.json` (MLX value).
3. Greedy M0 on DEV-VAL with vLLM: pass@1 within ±3 pp of 0.4636; report the median first-divergence position vs the stored v1 outputs (bit-exact agreement across MLX and CUDA is not expected).
4. Tokenizer patch tests (`src/tok/tok_tests.py`) and the default pytest suite green; `tests/test_sandbox.sh`, `node ext/wsp-editor/selftest.mjs` green.
5. Kernel smoke: `tests/kernel_smoke.py` with the torch backend, kernel ≤ 10 GB VRAM peak.
6. Speed record: tokens/s for M0 generation (vLLM, batch) and for one probe check; update `runs/check_durations.json` (the brief and the editor use it).

### P1 — Non-weight baselines (entry: P0)

Measured on DEV-VAL (orchestrator only) for Qwen3.5-4B, greedy and T = 0.2:

- A0: stock LCB prompt (= M0).
- A1: concise prompt ("Return only the final Python code in one code block, no explanation"); report pass@1, L_tok, prose share, truncation rate.
- A2: native MTP-1 on (vLLM), τ and NFE_tgt, wall-clock.
- A3: n-gram / suffix drafting (vLLM `ngram` method, prompt-lookup), and the v2 token set used as a draft dictionary if supported. Label any offline replay separately as simulated verify steps; do not mix it with measured NFE_tgt.

Stop rule for the project direction: if A1 alone reduces NFE_tgt by more than 3× the best X2 potential at the chosen m with Δpass@1 ≥ −1 pp, all subsequent vocabulary arms are measured **on top of A1** (the prompt is a free baseline, not a competitor to beat).

### P2 — Sampled corpus (Idea 1; entry: P0)

Generate the corpus of §6.1 with vLLM (budget guidance: ≤ 6 GPU-hours total). Deliverables: `data/corpus_v2/*.jsonl` (gitignored), a manifest with counts per scenario/temperature, the stability report.

### P3 — Token sets and reservoir (entry: P2)

- Selection by `src/tok/select.py` (gain-based, overlap-aware) on the P2 corpus, sets TS2-32/128/512/2048, with and without prose candidates, and on top of A1 outputs if the P1 stop rule fired.
- Reservoir per model (§6.2): padding → placeholders → verified under-trained leaf tokens; repetition probe for every reused vocabulary entry; tokenizer acceptance tests; freeze `runs/p3/reservoir_<model>.json` (+ sha256).
- Gate: held-out saving of TS2-128 on sampled outputs ≥ 5 % (drafter off). If not, stop and report.

### P4 — No-LLM constructions at fixed V (entry: P3)

Arms on Qwen3.5-4B (drafter off first, then on): `stat-v2` rows written into reservoir rows (shared row and untied `S1u`), `stat-v2-safe` filtering (generation filter on DEV-EDIT: disable tokens with ≥ 1 spurious emission or ≥ 1 attributed broken answer; freeze before DEV-VAL), early-layer-matched input rows (§6.3-2, formula only), and the add-rows mode as a comparison. One DEV-VAL run per frozen arm. The decision table gets the NFE columns of §5.

### P5 — Drafter composition (entry: P4 has an arm with Δpass@1 ≥ −1 pp)

- T1: Qwen3.5-4B + native MTP: MTP rows for replaced tokens (the MTP head shares the target embedding — `mtp_use_dedicated_embeddings false` — so only verify the head path), τ with and without merged tokens.
- T2: Qwen3-4B + DSpark (`dspark_qwen3_4b_block7`) and EAGLE-3 (`eagle3_qwen3_4b_ttt7`): repeat P1-A0/A1 and the best P4 construction on Qwen3-4B; write `S-D` drafter rows (§6.2); measure τ with DeepSpec's evaluation and NFE_tgt on DEV-VAL. This is the rehearsal for DeepSeek (DSpark, four vocabulary-sized matrices).
- Deliverable: a table of NFE_tgt for {drafter off, drafter on unadapted, drafter on with S-D rows} × {M0, best arm}.

### P6 — Editor sessions (entry: P4 frozen; paid sessions need user authorisation)

The editor's job in v2: improve the input role of replaced tokens and write the drafter rows (scopes S1 / S1u / S2 / S-D), starting from the best P4 arm. Start with one free GLM-5.4 shakedown on the torch backend; then at most one session per paid editor (GPT-6 Astra cap 15 USD, Claude Fable 5.2 cap 30 USD) unless the user authorises more. Every session is compared with the P4 arm it started from; an editor result counts only if it beats that arm on DEV-VAL NFE at Δpass@1 ≥ −1 pp.

### P7 — Decision and transfer note (entry: P5 or a stop rule)

Write the decision: does fixed-V vocabulary editing reduce NFE_tgt with speculative decoding on, without training? Include the transfer plan for DeepSeek-V4-Flash-0731 (placeholder reservoir, four matrices, SGLang serving at T = 0.2, the production logs needed to select tokens) — no production change is made by the agent.

Global stop rules: any phase gate fails → stop, report, wait for the user. Δpass@1 < −10 pp on two consecutive frozen arms → stop constructions and report. Budget limits in §10.

### Amendment 2026-11-29 — P0′ (testbed T3, D7; replaces the vLLM/Qwen3.5 NFE part of P0, everything else of P0 stands)

Entry: P0 gates 0–2 passed on the torch backend (REPORT.md §12). GPU jobs through `runs/jobwrap.sh`, one at a time; `git pull --rebase` + push after each passed gate; stop after step 6 or at a blocker that cannot be resolved in 30 minutes; write the P0′ summary in REPORT.md.

1. Pin both HF repos to commit SHAs (§7 amendment), download, verify the drafter config (`block_size 9`, `dflash_config.mask_token_id 125017`, `target_layer_ids [2, 9, 17, 21, 27]`, `rope_is_neox_style false`) and that its safetensors contain no embed/lm_head.
2. Tokenizer facts: BPE vocab 124,893 + 124 added tokens (max id 125,016); rows 125,017–127,999 map to no token; 125,017 is the DSpark mask token (never a reservoir row). Row norms of `embed_tokens` and `markov_w1/w2` for 125,018–127,999 and for the 100 `<|img_row_N_col_N|>` tokens; check they never occur in LCB prompts/outputs; report the reservoir size next to Qwen3.5-4B's 250.
3. `.venv_sglang` (separate, lock file, optional flag in `tools/wsl_setup.sh`). Launch target + drafter: `--speculative-algorithm DSPARK --speculative-draft-model-path <drafter> --speculative-draft-attention-backend flashinfer --disable-radix-cache`, starting with `--mem-fraction-static 0.80`, `--max-running-requests 8`, `--context-length` sized for thinking outputs. If init fails, lower one knob at a time and record every attempt. Baseline = the same command without the `--speculative-*` flags.
4. `src/eval/sglang_run.py` with the artefacts of `runner.py`/`vllm_run.py`: prompt token ids from the pinned tokenizer; per-request target forwards from SGLang's speculative verify counter in `meta_info` (field name confirmed on the installed version, cross-checked against `completion_tokens` on 5 prompts); committed tokens, τ, NFE_tgt. Sanity check on 20 code prompts, greedy, batch 1: mean accept in the vendor's range (~4.5 on HumanEval); ~2 → suspect RoPE style (PR: 1.9 with Neox vs 5.1 interleaved).
5. Torch backend for LFM2 (`transformers.Lfm2ForCausalLM`; record whether `causal_conv1d` or the reference path runs). Gates on LFM: identity (empty patch, 50 × 128 positions, bit-exact), CONTROL NLL (new reference value), token-id round trip on SELECT, `src/tok/tok_tests.py` and the kernel smoke (gate 5) on torch. Key deliverable: patched-checkpoint export → SGLang round trip — an empty patch exported as target + drafter (Markov rows carried through) must give identical greedy tokens **and** identical per-request NFE vs the original checkpoints.
6. M0 on DEV-VAL with LFM2.5-2.6B: LCB prompt/extraction adapted to a thinking model (code block after `</think>`), `max_new_tokens` high enough, truncation rate reported; greedy for the NFE metric. Report pass@1, output tokens split into think / prose / code, NFE_tgt with and without DSpark, wall time, peak VRAM. Then a sampled-corpus smoke (T = 0.2, n = 2, 20 problems) with the drafter on.
7. Optional, time-boxed to 30 min: one Qwen3.5-4B vLLM attempt (`--enforce-eager`, `max_num_seqs 4`, `max_model_len 4608`, `max_num_batched_tokens 1024`, `gpu_memory_utilization 0.95`, or an explicit KV-cache size). If it fails, record it and drop it.

### Amendment 2026-12-01 — P5′ (offline gates before any further GPU rung; after the P4′ review `docs/reviews/2026-11-30-p4-review.md`)

Entry: P4′ stopped by the ladder rule (REPORT §15.5). Everything below is **pre-registered before any Step 2/3 result is viewed**; nothing in it is changed after a number is seen (deviations get a D-number and are appended, never edited in). Constraints unchanged: no training / fine-tuning, weight editing only; T3 = `LiquidAI/LFM2.5-2.6B` @7141b56 + DSpark on SGLang; greedy dev metric (D13); closed-form solvers only as orchestrator reference arms (`ALLOW_CLOSED_FORM_FOR_EDITOR=false`); no P6.

**Step 0 — fixes.** (a) Kernel brief T3-aware (D=2048, 30 layers `embed`,0..29,`final`, V=128,000, untied S1u `E_in_new`/`U_new`, no exportable bias, torch backend; no Qwen/mlx text on the T3 path); `tools/export_t3.py` supports `disabled` (output row = original reservoir row; input + Markov rows written) and refuses non-zero `b`; round trip on sanity-20 identical. (b) D21's `spurious_rate_of_emitted` is replaced (**D27**). (c) `cross_check` is patch-aware (**D28**): the engine's committed count must equal the number of returned output ids [+1 at EOS].

- **D27 — corrected D21 metrics.** (i) *first-emission precision* = share of answers whose first merged emission (the only one guaranteed to lie on the common prefix with M0) matches M0's text; (ii) *offline teacher-forced false-emission rate* = Step 2's HOLD false positives / HOLD negatives of the exported rows. Promotion rule for DEV-VAL (replaces D21's rule): Δpass@1 vs A0 on the same part ≥ −3 pp AND steps per solve < A0 AND first-emission precision ≥ 0.99 AND offline false-emission rate ≤ 0.01. `spurious_rate_of_emitted` stays in the files as a legacy field, never a criterion.
- **D28 — cross-check.** `completion_tokens == len(output_ids)` (+1 at EOS) for every request and `spec_verify_ct ≤ completion_tokens`; the text-level difference (BPE-canonical re-encoding of the decoded text vs the committed ids) is reported as `canonical_reencode_gap` only (P4′ R1 3312 / abc338_a: +8,317 / +11,616 were loops of short pieces that re-encode into longer merges, not an accounting error).

**Step 1 — greedy SELECT corpus and split.** A0 configuration (DSpark, greedy, 32k context, per-request cap `32768 − prompt − 64`, chunks of 32, stock LCB prompt, server flags of §14.1) on the 352 SELECT problems; `gen_ids` stored. **D29 — split**: `random.Random(20261201).shuffle(sorted(question_ids))`; FIT = first ⌊0.70·352⌋ = 246, HOLD = 106; written to `runs/p5/split.json` (sha256) before Step 2 and never changed. FIT is the only split any construction or threshold is fitted on; HOLD numbers are reported once per construction.

**Step 2 — offline OUTPUT-role gate** (`src/gates/output_gate.py`, HF torch, teacher-forced on the greedy SELECT texts with base ids, full context). Candidate pool = TS3-2982 (2,982 sequences, the X2 pool; ids 125018 + rank). For a = (t₁..t_k): *positives* = positions p with base argmax(p) = t₁ and text[p+1..p+k] = (t₁..t_k); *negatives* = argmax(p) = t₁, text[p+1] = t₁ and the rest does not match; positions with argmax = t₁ but text[p+1] ≠ t₁ (near-ties flipped by the engine) are excluded and counted. Base rate P(seq | argmax t₁) = n₊/(n₊+n₋) on FIT and HOLD. All logits in the model's own arithmetic (bf16 rows and states, fp32 accumulation); a candidate row U wins at p iff `h_p·U_bf16 > max_v h_p·E_v` (it must beat t₁ and every other id). Constructions for U_out[a] — orchestrator reference arms, labelled; the LDA uses a closed-form solver and is never offered to an editor:
  - **R1v1** (v1 `stat`, greedy labels): w = μ₊ − μ₋ over FIT positives / negatives.
  - **R1lda**: w = (Σ + λI)⁻¹(μ₊ − μ₋), Σ = pooled within-class covariance on FIT; λ ∈ {10⁻², 10⁻¹, 1, 10} × tr(Σ)/D chosen by 5-fold CV on FIT blocked by document, objective = recall at precision ≥ 0.99.
  - **Threshold without a bias** (the head has none): U = (1−γ)·E₀[t₁] + α·w, so a wins iff `h·w > θ·logit(t₁)` with θ = γ/α (the bar rises with the first token's own logit); α = 1/mean₊(h·w) fixes the scale. **D30:** θ is chosen on FIT by an exact sweep over the FIT negatives (every achievable false-positive count f = 0, 1, 2, …), taking the smallest f (highest recall) with FIT precision ≥ 0.99 and ≥ 20 FIT true positives; ties → the larger threshold (midpoint between the f-th and (f+1)-th largest FIT negative). A near-constant direction c (mean FIT candidate state) is reported by the coefficient of variation of h·c and used as an additive term (constant threshold) only if CV ≤ 0.2 (**R1c**, labelled).
  - **Keep rule**: HOLD precision ≥ 0.99 AND HOLD recall ≥ 0.30. A joint check with all kept tokens active at once is reported (tokens sharing t₁ compete for the same positions).
  - Output `runs/p5/output_gate.json`; **filtered potential** = Σ_kept recall_HOLD × n₊(HOLD) × (k−1) / total HOLD generated tokens.

**Step 3 — offline INPUT-role gate** (`src/gates/input_gate.py`). HOLD greedy texts re-encoded with the merges of the kept tokens only (prompts with original ids, D20; every occurrence of a kept sequence merged = maximal exposure), teacher-forced with E_in variants: (i) `E0[t_k]`, (ii) `L1` = E0[t_k] + mean layer-1 residual deviation (stat_t3 formula, recomputed on FIT greedy texts), (iii) mean of the constituent rows; "last-state alignment" is not implemented and is not run. Metric per merged occurrence: argmax agreement and KL(p_orig ‖ p_merged) at the position after the merged token (j = 0) and over the next 16 positions (j = 1..16), original encoding vs merged encoding, same text positions. **D31 — tolerance** (fixed before running): a token is kept iff agreement(j=0) ≥ 0.90 AND mean agreement(j=1..16) ≥ 0.90 AND mean KL(j=0) ≤ 0.10 on its HOLD occurrences; tokens with < 3 HOLD occurrences are kept and labelled `input-untested`. The E_in variant of R1′ is the one with the highest overall mean of (agreement(j=0), agreement(j=1..16)) (ties → lower KL).
  Generation test on SGLang (D20, all merged output rows disabled = original reservoir rows): 40 HOLD problems — the first 40 in split order whose greedy answer has ≥ 2,048 generated tokens — prefix = prompt + first 2,048 generated ids, re-encoded with the merges; continue greedy to 8,192 generated tokens; control = the same prefix with base ids. Reported: first-divergence length (tokens after the prefix), 8-gram repetition share of the continuation, pass@1 of both (stock evaluator). **Pass**: pass@1(merged prefix) ≥ pass@1(control) − 10 pp AND median 8-gram repetition share ≤ control + 0.05. A fail stops the direction (negative result).

**Step 4 — stop rule (D32).** If the filtered potential of the tokens that survive both gates, restricted to the D14 cap (ids ≤ 126,234, m ≤ 1,217), is < 3 % of tokens, the vocabulary direction on T3 is stopped: REPORT write-up (a valid negative result), A1b-8192 stays the main lever, no R1′. Otherwise one GPU rung **R1′** on DEV-EDIT (greedy, DSpark, 32k, A0 prompt, D20 encoding, untied export, Markov rows w1[t_k]/w2[t₁], the best construction, the surviving set): metrics per D13/D23, promotion per **D27**.

**Step 5 (optional)** — oracle "expand-on-read" diagnostic (an emitted a is fed back as its constituents) = output-role-only ceiling in forwards; engine-modified diagnostic, not an arm.

**Kernel tools.** `check_output_precision(patch)` (no forward: the stored FIT states of Step 2) and `check_input_agreement(patch)` (HOLD texts, forward budget) are exposed in the kernel namespace so a future editor session gets the gates cheaply; both evaluate a given patch and fit nothing.

**Outcome (2026-12-01, REPORT §16).** Executed as pre-registered with the appended deviations D33 (kernel tools use FIT), D34 (extended-negative arms after the own-t1 joint check showed massive off-t1 wins), D35 (3-fold CV). Greedy SELECT corpus 4,362,567 tokens; FIT 246 / HOLD 106 problems. Output gate: 165 of 2,982 candidates kept (HOLD precision ≥ 0.99, recall ≥ 0.30), filtered potential 1.02 % of tokens (0.81 % within the D14 cap); input gate: 14 tokens survive (0.26 %); the prefix generation test passes D31 (pass@1 0.40 vs 0.40). **D32 fires: the vocabulary direction on T3 is stopped** (negative result); A1b-8192 remains the main lever; no R1′, no P6. Lessons for the transfer note: select by gain × P(seq | argmax t1) with a precision gate; gate the output role over ALL positions (near-positives), never on own-t1 positions alone.

### Amendment 2026-12-01 (b) — P5b′ (scoping the D32 stop: plausibility instead of greedy equivalence, and the NFE ceiling under DSpark; after the P5′ review `docs/reviews/2026-12-01-p5-review.md`)

Entry: P5′ stopped by D32 (REPORT §16). **P54** (input-gate alignment through later merges, a28dd11) is fixed. **D32 is re-labelled as scoped**: it is a negative result for *greedy-equivalent linear rows at a 0.99 bar* (precision against the base model's own greedy text over all positions), not for the vocabulary direction. P5b′ asks the two questions the P5′ gates did not: (i) does a merge reduce the number of target forwards under DSpark at all — bounded by an oracle replay over a measured round trace; (ii) are the rows' false emissions *harmful* (implausible at the production temperature T = 0.2) or merely deviations from greedy text. Constraints unchanged: no training / fine-tuning, weight editing only; T3 = `LiquidAI/LFM2.5-2.6B` @7141b56 + DSpark on SGLang; closed-form solvers only as orchestrator reference arms; no P6. The existing greedy SELECT corpus, FIT/HOLD split (D29) and output-gate store (`runs/p5/output_gate`) are reused, never regenerated. **D36–D39 are pre-registered before any Step 2–4 number is viewed**; deviations get a D-number and are appended. Process rule (P45/P50/P53): every job longer than 10 min is first run end-to-end, including post-processing and summary, on 2–3 documents; raw results go to disk before any aggregation.

**Step 0 — tests and record.** Full test suite incl. `tests/test_input_gate_align.py`; REPORT §17 records P54 (misaligned share 0.026 at j = 1 → 0.280 at j = 16 on the A0 DEV-EDIT texts with the 165 tokens) and the re-labelling of D32.

**Step 1 — input gate re-run (P54).** `src/gates/input_gate.py` on the 165 output-kept tokens, variants **E0 and L1 only**, HOLD occurrences (`--occ-per-doc 400`, `--after 16`), alignment through later merges. Reported: agreement and KL curves by j (expected roughly flat now), the D31 survivors, the filtered potential. D31 tolerance unchanged (agreement(j=0) ≥ 0.90 AND mean agreement(j=1..16) ≥ 0.90 AND mean KL(j=0) ≤ 0.10; < 3 HOLD occurrences → `input-untested`). The survivors are "the Step 1 survivors"; the per-token numbers are reused in Step 4 for every token of the Step 4 set that is among the 165, tokens outside the 165 get the same gate (E0, L1) in Step 4.

- **D36 — round trace.** One greedy SGLang run over the 106 HOLD problems in the A0 configuration (DSpark, greedy, 32k context, per-request cap `32768 − prompt − 64`, stock LCB prompt, server flags of §14.1 / `runs/p5/step1_select_greedy.sh`, chunks of 32, original checkpoints) with `--stream-interval 1`: per request every streamed chunk = the tokens committed by one verify round. Validation per request: number of non-empty chunks == `spec_verify_ct`; Σ chunk lengths == `completion_tokens` == `len(output_ids)`; the concatenated ids == the corpus `gen_ids` (`runs/p5_select_greedy`); reported: mismatch share (requests with any differing id) and the first-divergence length. Cross-check: the server's own per-round record (`SGLANG_DSPARK_DEBUG_DUMP=reqs` → `GET /get_server_info` → `internal_states[].dspark_info_record`: `rid, prefix_len, verify_len, acc_len, correct_drafts, cap_trim, bonus_token` per step). If streaming does not expose the rounds (chunks merged, split or empty), that record is the round source and the fact is documented as a problem number. Reported: accepted-length histogram (committed tokens per round, 1 … block maximum), cap-hit share (rounds committing the block maximum = every draft accepted + bonus), rejection share (rounds ending in a rejection = run ends), τ. The traced ids are the text of the Step 3 replay.
- **D37 — oracle NFE replay (CPU).** Model (an upper bound, stated with every number): (i) rejection points stay at the same text positions (the merged model writes the same text; a *run* = the tokens between two consecutive rejections / the request end, spanning cap-hit rounds); (ii) the drafter is as good in merged units (no rejection inside a run): rounds(run) = ⌈len_merged(run) / B⌉. A merged token that straddles a run end belongs to the run of its first constituent. For each merge set S: re-encode the traced HOLD ids (non-overlapping left-to-right longest-match merges), per run the merged length, rounds_merged(B) = Σ ⌈len/B⌉. Reference at the same B: rounds_base(B) = Σ ⌈len_orig/B⌉ (at the observed block maximum this reproduces the observed round count up to end-of-request rounds; B = 1 is the token count). Saving(B) = 1 − rounds_merged(B) / rounds_base(B). B ∈ {9 (the pre-registered DSpark value), 4, 2, 1} **plus the observed block maximum if it differs from 9** (DSpark proposes 9 drafts and may commit 10 = 9 + bonus; both are reported, D39 uses B = 9). Sets: X2 TS3-64/256/1217/2982; the 165 output-kept; the Step 1 survivors; the Step 4 sets (D38 kept; D38 kept ∩ input gate). Plus a **rounds-aware greedy selection**: candidates ranked by rounds saved at B = 9 on the traced HOLD texts (iterative, overlap-aware: take the best, mark its greedy matches consumed, recount — the X2 procedure with rounds instead of tokens), ceiling at m = 64/256/1217; selected and evaluated on HOLD = an oracle ceiling, not a held-out estimate. Output `runs/p5b/oracle/` (per-doc raw + `oracle.json`).
- **D38 — plausibility output gate** (existing store, T = 0.2, logits in the model's bf16 arithmetic, tempered, fp32 softmax). For every false emission (a row win at a negative position): p_T(seq | h) = P_T(t₁ | h_p) · P_T(t₂..t_k | h, t₁), the second factor = Π_{j≥2} P_T(t_j | h_{p+j−1}) read off the base model teacher-forced on the text (own-t₁ negatives: **exact** for k = 2 — the text has t₁ at p; for k ≥ 3 negatives the factors after t₂ come from a context that diverged after t₁ — labelled); hidden states at p+1.. recomputed by one forward per doc where not stored (`runs/p5b/plaus/`). Off-t₁ negatives (extended store sample, off-T₁ sample, cross wins): p_T ≤ P_T(t₁ | h_p), used as the **upper bound** and labelled. **Harmful ⟺ p_T < 0.01.** Arms (orchestrator reference, closed form): (a) *R1ldaX re-thresholded*: the R1ldaX direction w of D30/D34 (re-fitted identically from the store, `output_gate.py evaluate --save-w --results-dir runs/p5b/plaus/refit`; the P5′ result files are not touched), D30 threshold ladder over the FIT false-emission count f extended to f ≤ n₊(FIT)/2 (growth ×1.2; harmless false emissions are free, so the useful points lie beyond D30's precision-0.99 bound); every ladder point is evaluated in bf16 over all rows; chosen = **the most permissive point (largest f, lowest threshold, highest recall) with FIT harmful-false-emission rate (harmful / emissions) ≤ 0.01 and ≥ 20 FIT true positives** (clarified before the gate was run: D30's "smallest f" is the *strictest* point because precision is monotone in f; for a harmful-rate bar the permissive point is the purpose of D38); (b) *calibrated arm*: ŵ = ridge regression of log P_T(t₂..t_k | h, t₁) on h (**no intercept**) over the FIT own-t₁ positions (positives + ≤ 60k negatives; λ ∈ {10⁻², 10⁻¹, 1, 10} × tr(HᵀH)/D by 3-fold document-blocked CV, held-out MSE), evaluated in two semantics — **clarified 2026-12-01 before the gate was run**: the literal row U = E₀[t₁] + T·ŵ has h·U = logit(t₁) + T·log P_T(cont) < logit(t₁) and therefore can never win a greedy comparison against t₁ (a calibrated merged token is always less likely than its own first token), so a gap-ladder on that row is ill-posed (κ > 0 emits nothing). (b1) *greedy semantics, exportable*: the regression direction used like an LDA direction, U = (1−γ)E₀[t₁] + α·ŵ, the same D30 f-ladder and harmful-rate rule as (a) over the extended negatives; (b2) *production-sampling semantics, no threshold* (what a calibrated merged model would do at T = 0.2 on the base text, teacher-forced): expected emissions Σ P_T(a | h) = Σ P_T(t₁ | h)·P_T(t₂..t_k | h, t₁) over the own-t₁ positions (true = positives, false = negatives, harmful = false with p_T < 0.01), off-t₁ expected emissions bounded by Σ P_T(t₁ | h) (upper bound, counted as harmful, labelled); rate = harmful / all expected emissions, recall = expected true emissions / n₊; keep under the same 0.01 / 0.30 bars. (b1) feeds the greedy rung and the kept set; (b2) is reported as the calibrated ceiling under production sampling. Off-t₁ wins (extended store sample, off-T₁ sample): **p_T ≤ P_T(t₁ | h_p)**; they are counted as harmful in every rate (conservative) and reported split into *certain* (P_T(t₁ | h) < 0.01) and *undetermined* (upper bound ≥ 0.01). **Keep**: HOLD harmful rate ≤ 0.01 AND HOLD recall ≥ 0.30 (same negative definition as the arm). **Joint check**: all kept rows active on every stored position (3.65 M candidate positions + the 44 k off-T₁ sample), wins per row, harmful counted the same way (exact on own-t₁ negatives, upper bound elsewhere); reported: total false-emission rate (harmless included), harmful rate, cross wins. **Then the input gate** (D31 tolerance, P54 alignment, E0 / L1) on the kept set; the final set = D38 kept ∩ input-kept. Reported: kept set, token potential (D30 formula), false-emission rates, Step 3 oracle rounds at B = 9 and B = 1 for both sets.
- **D39 — decision (pre-registered).** (a) If the X2 TS3-2982 oracle round saving at B = 9 is **< 5 %**, the vocabulary direction is closed on DSpark regardless of row quality (even a perfect drafter and perfect rows cannot buy 5 % of the target forwards); the B = 1 / B = 2 numbers are reported as the regime that matters for MTP-1 / no-drafter deployments; if the Step 4 final set gives ≥ 3 % tokens at B = 1, one **no-drafter rung R1″** (DEV-EDIT, greedy, target-only, the final set, untied export, D20 encoding) is run for pass@1 and tokens per solve, otherwise stop. (b) Else, if the Step 4 final set (after the input gate) gives an oracle round saving **≥ 3 % at B = 9**, run **R1″** on DEV-EDIT with DSpark (A0 configuration, the `rung_R1prime.sh` procedure, `--output-gate` = the D38 gate). Reported: Δpass@1 vs A0 (≥ −3 pp), steps (target forwards) per solve vs A0, DSpark accept length vs A0, first-emission plausibility (share of first emissions with p_T ≥ 0.01, ≥ 0.95; computed with the D38 machinery at the emitted positions) and the offline harmful rate (≤ 0.01); promotion only if all hold. (c) Else, stop with the **scoped negative result**: the vocabulary direction on T3 is closed for this testbed; what remains is the transfer note (P7).

**Outcome (2026-12-01, REPORT §17).** Executed as pre-registered with the appended clarifications (the ladder choice "most permissive point", the calibrated arm's two semantics — both written before the gate was run) and the problems P55–P60. **[Superseded in scope by §17.7: arm (b2) is an oracle — it uses the base model's true continuation log-prob, not the fitted row — and its recall is overstated by up to 2×; the decision D39 (c) is unaffected.] Step 1: the P5′ input-role drift was P54; curves flat (L1 agreement 0.913 → 0.966 over j = 1..16), 42 D31 survivors (potential 0.51 %). Step 2: round trace on the 106 HOLD problems validated (rounds == `spec_verify_ct` for 100/106 — the 6 retracted requests differ; Σ rounds == `completion_tokens` for 106/106; stream rounds == the scheduler record except the trimmed final round); 247,501 rounds, τ 4.78 / 5.02, cap-hit share 12.6 %, rejection share 87.4 %, runs mean 5.74 tokens (90 % within one round); greedy texts are not reproducible across batch compositions (P58). Step 3 (oracle, upper bound): X2-2982 saves 35.2 % of tokens but **10.8 % of rounds at B = 9** (10.5 % at B = 10, 26.4 % at B = 4, 32.3 % at B = 2); rounds-aware greedy ceiling 4.3 / 6.7 / 9.8 % at m = 64 / 256 / 1,217. Step 4: R1ldaX re-thresholded for harmlessness at T = 0.2 keeps 147 tokens (potential 2.77 %; 69 % of their own-t₁ false emissions are harmless near-ties) but the corpus-scale joint check shows 11.6 % false / 7.3 % certainly harmful emissions (the 100 k sample under-represents cross wins 100×); the regression arm is not a greedy direction (0 kept) and is harmless by construction under production sampling (872 tokens, recall 0.95); the input gate leaves a final set of 42 tokens (potential 1.14 %, oracle 0.50 % of rounds at B = 9). **D39 (c): stop with the scoped negative result.** (a) does not fire (10.8 % ≥ 5 %): the NFE structure of DSpark leaves room for ≈ 11 %; what fails is the row construction (linear readouts in D = 2,048 cannot separate near-positives from positives at the 1 % level, and the sample-based gate is blind to the frequent near-tie contexts), not the merged-token idea as such. No R1″, no P6. Transfer-note inputs: gate the output role for *harmlessness at the production temperature* on all positions (stratified by frequent near-tie contexts), select by rounds saved (≈ ⅓ of tokens saved at block 9–10, ≈ 90 % at block 2), and treat the input role at j = 0 as the open problem.

### Amendment 2026-12-11 — P7′ (loop-breaking weight edits on T3; after the P5b′ review `docs/reviews/2026-12-01-p5b-review.md`)

Entry: P5b′ stopped by D39 (c). On A0 DEV (32k, DSpark) **52–53 % of all generated tokens sit in truncated answers and ≈ 80 % of those are degenerate loops** (8-gram repetition share > 0.5; §17.7). The vocabulary direction is closed (D37/D39: even a perfect 1,217-token set is worth < 11 % of DSpark forwards; the row construction fails); P7′ attacks the loops instead, with the project's constraints unchanged: **no training, no gradients through training, weight edits only; closed-form / statistical edits are orchestrator reference arms only (`ALLOW_CLOSED_FORM_FOR_EDITOR=false`); every new script is smoke-tested end-to-end on 2–3 problems before any long run; decisions D40+ are written here before any number is viewed; deviations are appended, never edited in.** Testbed T3 = `LiquidAI/LFM2.5-2.6B` @7141b56 + DSpark on SGLang, A0 configuration (stock LCB prompt, 32k context, DSpark on, greedy unless stated). **Primary metric everywhere: target forwards (DSpark rounds, `spec_verify_ct`) per solved problem**; also pass@1, tokens per solve, truncation share, loop share, τ.

- **D40 — vocabulary-on-DSpark closed.** D37/D39 stand: the NFE structure of a block drafter converts a merge into a target forward at ≈ 30 % of its token saving (X2-2982 oracle 10.8 % of rounds at B = 9 with perfect rows and a perfect drafter), and the row gates leave 1 % of tokens (0.5 % of rounds) with rows that emit harmfully in ≈ 10 % of their emissions at corpus scale; the §17.7 note removes the only reading in which (b2) contradicted this. Not re-opened in P7′; no rung is run with merged tokens.
- **D41 — acceptance of a loop-breaking edit** (Step 4, DEV-EDIT 150, greedy, A0 config): pass@1 ≥ A0-DEV-EDIT − 2 pp (≥ 0.600) **AND** target forwards per solve ≤ 0.80 × A0-DEV-EDIT (≤ 2,990). Reported next to A1b-8192 alone (2,552 steps/solve on DEV-VAL, §14.7); the combination edit + A1b-8192 is measured, not assumed to compose. At most one DEV-VAL run per frozen winning arm (winner alone, winner + A1b-8192); nothing is tuned after a DEV-VAL number.
- **D42 — loop detector** (`src/eval/loops.py`): an answer is in a loop from position *onset* when a sliding window of 1,024 generated tokens (stride 1, on the generated ids, EOS excluded) has an **8-gram repetition share > 0.5** — the share of window positions covered by an 8-gram that occurs at least twice inside the window; *loop share* of an answer = (generated tokens from the first such window's start to the end) / generated tokens; an answer is a *looper* iff loop share ≥ 0.25 (label `loop`), `borderline` for 0 < loop share < 0.25, `clean` otherwise. Labels are per answer; the onset is the window start of the first looping window. Unit tests on synthetic texts.
- **D43 — screening cap and screen.** From the Step 1 onset distribution: **cap = 16,384 generated tokens if the p90 onset over loopers is < 12,000, else 24,576.** Screen = all A0 loopers of SELECT FIT + an equal number of passing non-loopers of SELECT FIT (deterministic: lowest question-id order), A0 config with that cap, DSpark, **greedy and one T = 0.2 seed** (`--seed 0`, the server's `--random-seed` recorded), chunks of 32.
- **D44 — screening promotion rule** (Step 3 → Step 4, per arm, greedy run): loop share on the looper half down ≥ 30 % relative to the A0 screen AND pass count on the non-looper half ≥ A0 screen − 1 problem AND target forwards per solve on the whole screen < the A0 screen. Ties / several qualifiers → the lowest forwards per solve; a T = 0.2 run is reported, never a criterion.
- **D45 — Step 5 editor sessions.** Only if `P6_AUTHORISED=yes` and **no arm passes D41**: up to 3 paid sessions, strongest available editor model, kernel tools, 50-generation budget on SELECT FIT, brief = "remove the loop failure, keep pass rate", Step 1–2 artefacts supplied; the editor's edit is evaluated exactly like the arms (same screen, same D41 rule, same DEV-VAL policy).
- **D46 — transfer note for DeepSeek-V4-Flash** (P7 deliverable): before porting anything, measure in the production logs (i) the share of requests hitting `max_tokens` and (ii) the loop share of those requests with the D42 detector; the T3 numbers are only worth porting if that share is material.

**Step 0 (15 min).** D40 recorded; `src/eval/loops.py` + `tests/test_loops.py` (sliding window, onset, per-answer labels on synthetic texts).

**Step 1 (30–40 min, CPU).** On the greedy SELECT corpus (`runs/p5_select_greedy`, FIT and HOLD separately) and on A0 DEV-EDIT / DEV-VAL: loop share, onset distribution (median / p90 position in generated tokens), share of tokens **and of DSpark rounds** spent after onset (rounds from the P5b′ round trace `runs/p5b_roundtrace/rounds.jsonl` for HOLD; for the other runs τ is used: rounds_after ≈ tokens_after / τ_answer), pass rate of looping vs non-looping answers, and what the loop repeats (whole step / line / code block — by the length of the repeating unit: median period of the 8-gram repeats). Decide the cap (D43).

**Step 2 (40 min, GPU).** Directions (`src/gates/loop_directions.py`): one teacher-forced forward per SELECT FIT document (prompt + generated ids, no generation; chunks ≤ 1,024 positions with full context); residual stream at the **input of every writer matrix** (`conv.out_proj`, `self_attn.out_proj`, `feed_forward.w2`) and at the output of every layer (`embed`, `0..29`, `final`), bf16 on the GPU, fp32 statistics. Position classes: **(L)** generated positions ≥ onset of loopers; **(P)** the 2,048 tokens before onset of loopers; **(H)** positions of finished, passing, non-looping answers, matched on relative position (same quantile bins of position / answer length). Per layer *l*: `u_l = normalise(mean_L − mean_H)` and `u_l^P = normalise(mean_P − mean_H)`; separability = AUC of the 1-D projection `h·u_l` on **HOLD** positions (L/P vs H), per layer. Per writer matrix `W` (`out` × `in`, a set of input channels `c` = output columns of the preceding matmul): score `c` by `|u^T W[:, c]| × scale_c`, `scale_c` = RMS of channel `c` on the L (or P) positions; the top-64 channels are the column set `m` of E1. Also list, per writer input, channels with **CV < 0.1** (std / |mean| over all positions; near-constant → bias-emulation candidates) together with their mean value.

**Step 3 (≈ 2 h, GPU).** Screening (D43) with the cap of D43. Arms, **orchestrator reference** (closed-form; labelled):
- **E1** rank-1 projection on the writer matrices of the 2 best layers (best = highest HOLD AUC among writer-input layers; ties → the lower layer): `W ← W − β · u (m ⊙ (u^T W))`, β ∈ {1, 3, 6}, `m` = all columns / top-64 columns (by the Step 2 score); i.e. `u^T W` is multiplied by (1 − β) on the selected columns (β = 1 removes the component of those columns along `u`; β > 1 overshoots, as in the reference's β = 6).
- **E2** the same edit on a band of 3–4 consecutive layers centred on the best layer (β = 3, all columns).
- **E3** bias emulation: LFM2 has no biases, so a constant steering vector is stored as `W[:, c] ← W[:, c] − α · u · mean_c / scale` along the near-constant channels found in Step 2 (those with CV < 0.1 and the largest |mean|), α chosen so that the step in the output along `u` equals the projection gap of the best E1 arm.
- **E4** control: a random direction of the same norm and on the same columns (seed 0), same β as the best E1 arm; a control that changes loop share or pass rate as much as the treatment shows the effect is not directional.
Untied export only if the head is touched (it is not: only `conv.out_proj` / `self_attn.out_proj` / `feed_forward.w2` are edited, so the **tied** export with `tools/export_t3.py` is used; the drafter is unchanged and reads target hidden states, so τ is reported per arm and an edit that breaks τ by > 10 % is penalised in forwards anyway). **Promotion to Step 4: D44.**

**Step 4 (≈ 2 h).** Top 2 arms on DEV-EDIT (150), alone and combined with A1b-8192 (D15 budget forcing). Accept per **D41**.

**Step 5 (≈ 1.5 h).** DEV-VAL once for the single winner (and winner + A1b-8192). Editor sessions only per **D45**.

**Deliverable:** REPORT §18 (results table, decision, transfer note incl. D46), SPEC update (outcome appended below), push.

**Outcome (2026-12-12, REPORT §18).** Executed with the appended deviations C1 (the screen's non-loopers are finished clean answers — SELECT has no pass labels), D47 (2 best layers by HOLD AUC after the P62 decode fix: 17 and 18; band 16–19; E3 α = 0.88), D48 (the 10 runs take 4.5 h > 2× the estimate: pre-registered order, Step 4 decided from the arms that finish; no T = 0.2 seed), D49 (E2 aborted on the 2× time rule after one chunk of 1,851 s), **D50 (E1 β = 1 top-64 promoted to Step 4 despite a 2.3-pp miss on the loop bar — the only arm passing the other two criteria; the control shows ±10 % loop-share noise)** and **D51 (an A1b-8192-only DEV-EDIT run added as the paired reference of the combination arm; accepted iff pass ≥ A1b − 2 pp AND forwards/solve ≤ 0.90 × A1b)**. Step 1: loops hold 44–52 % of the tokens but 29 % of the HOLD rounds (exact) — the honest ceiling of loop-breaking on DSpark; repeated unit = a ≈ 470-token reasoning step. Step 2: one moderate residual direction from layer 9 on (HOLD AUC up to 0.82 at layer 17), pre-onset state ≈ 60 % shifted; written by the late MLPs and the layer-27 attention. Step 3: E1 β = 1 top-64 is the best arm (pass +10, loop share −28 %, forwards/solve −7 %); β = 6 creates loops; all-columns is twice as destructive; the random-direction control *raises* the loop share (+10 %) — the effect is directional; E3 does nothing; no arm passes D44 strictly. Step 4 (DEV-EDIT): the edit alone gives **pass@1 0.680 (+6.0 pp [0, +12]), truncation 29 → 15, forwards/solve 3,278 = 0.877 × A0 → fails D41 on forwards (bar 0.80)**; with A1b-8192 0.613 / 2,237 against **A1b alone 0.613 / 2,276 on the same problems (−1.7 %, within noise) → fails D51**: the thinking budget already removes the loops and the two levers do not compose. Step 5: no winner → no DEV-VAL; **D45 fired but is blocked (B3)**: no editor-provider key in the environment, the session harness is bound to the vocabulary task, and the kernel's S2 limit (≈ 520k values) is below the reference edit (524,288). **Decision: the loop direction is real and editable without training (a pass-rate lever, +6 pp), but it is not a forwards lever on DSpark — a loop is the drafter's best case; A1b-8192 stays the lever.** Problems P61–P66 (left-context slice, bf16 decode of HOLD states, jobwrap deadlock, bias-only export, WSL2 global-sync hang → `sync -f` everywhere, suite hang). Tests: 83 passed / 10 skipped / 8 deselected. Transfer (D46): measure the `max_tokens` hit share and the D42 loop share in the production logs first; the edit is worth porting only where no thinking budget is in place.

### Amendment 2026-12-13 — P8′ (the pass@1-vs-forwards frontier under a thinking budget; after the P7′ review `docs/reviews/2026-12-12-p7-review.md`)

Entry: P7′ done (REPORT §18). The review's reading: the edit's fixes are long-thinking solutions that the 8k budget cuts off, so the comparison is a **frontier over budgets** — A0+B vs edit+B for B ∈ {8k, 12k, 16k, none} — not a single budget. Final bounded phase; constraints unchanged (weight edits only, no training; closed-form edits = orchestrator reference arms; smoke-test every new script on 2–3 problems; the 2× time rule; decisions D52+ pre-registered in REPORT §19 before any number; deviations appended). The authoritative text of D52–D57 is REPORT §19; in short:

- **Step 0 (P67)** — fix the budget driver (`sglang_run.py --budget`): both phases chunked, forced responses keep their output ids, ids-based per-phase cross-check; confirmed on 20 DEV-EDIT problems against the old A1b-8192 run (serial mode reproduces it exactly; batched mode = P58 differences only).
- **D52 — frontier success** (DEV-EDIT 150, greedy, DSpark): (a) for some B ∈ {8,192, 12,288, 16,384}: pass(E\*+B) ≥ pass(A0+B) + 3 pp AND forwards/solve(E\*+B) ≤ 1.05 × forwards/solve(A0+B); AND (b) some E\* point dominates A1b-8192 (pass ≥ 0.613 + 3 pp at forwards/solve ≤ 1.15 × 2,276) or matches the A0 pass rate (0.620) at ≤ 0.90 × 2,276. Otherwise the project is closed with a negative result (README final summary, transfer note, push).
- **D53 — E\***: screen of P7′ (144, cap 24,576, greedy): E1 β = 0.5 / 0.75 top-64 and E1-τ (β = 1); eligible iff pass ≥ 85 − 2; E\* = the eligible arm with the lowest forwards/solve; default = E1 β = 1 top-64.
- **D54 — E1-τ**: the DSpark drafter reads the residual after layers 1, 8, 16, 20, 26 (`target_layer_ids [2, 9, 17, 21, 27]`, input-of-layer capture); columns by loop score |uᵀW[:, c]|·RMS_L(x_c) minus drafter penalty |uᵀW[:, c]|·RMS_H(x_c) on HOLD, β = 1; arm-level tap probe against the P7′ dumps.
- **D55** — Step 2 runs: A0+B and E\*+B for B ∈ {12,288, 16,384} (+ E\*+8,192 for a new E\*), fixed driver, chunks of 32, 20-min estimates (abort at 40), scored by `src/eval/frontier_score.py`.
- **D56** — DEV-VAL once (A0+B\*, E\*+B\*; B\* = the smallest B satisfying D52 (a)); confirmed iff the D52 conditions hold on DEV-VAL with the same sign and ≥ half the DEV-EDIT pass margin.
- **D57** — editor sessions (only if `P6_AUTHORISED=yes`): the harness retooled for S2 loop edits — CPU-only loop kernel (`src/guard/loop_kernel.py`), transformer-block weights only, ≤ 600,000 values (the reference geometry 4 × 64 × 2,048 = 524,288 did not fit the 0.02 % limit), one check (`screen`: export → SGLang + DSpark → fixed 48-problem SELECT-FIT subset → stock evaluator), Step 1/2 artefacts supplied without the E1 recipe, ≤ 3 sessions within the USD cap, the best submitted edit evaluated exactly like E\* at B\* (accepted iff pass ≥ E\*+B\* − 2 problems AND forwards/solve < E\*+B\*).

**Deliverable:** REPORT §19 (frontier table + plot, decision), this outcome paragraph, README "results" summary; if D52 fails, the project is closed (README final summary: A1b budget, loop edit = pass lever, vocabulary on DSpark closed by the round oracle; transfer note for DeepSeek-V4-Flash; push).

**Outcome (2026-12-13, REPORT §19).** Executed with the appended deviations **D58** (B\* = the budget with the largest DEV-EDIT pass margin among those satisfying D52 (a), 12,288, instead of the smallest, 8,192, where the margin was exactly the threshold) and the clarifications of D55 / D57 (Step 4 runs whatever D52 says; B\* also defined when D52 fails). Step 0 (**P67**): the budget driver posted both phases one request at a time (220 tok/s vs 1,120 batched) and dropped the output ids of forced requests, which is what made `cross_check_ok` false; fixed (`src/eval/budget.py`, both phases chunked, ids-based per-phase cross-check), confirmed on 20 DEV-EDIT problems — the serial call pattern reproduces the old A1b-8192 outputs exactly (20 / 20 texts, tokens, forwards), the batched one differs by the P58 batch-composition noise only (same pass count, τ unchanged, 4.2× the throughput); the P7′ budget numbers stand. **P68**: the stock evaluator's 6-s timeout is flaky near the limit (identical code graded TLE then pass). Step 1: the DSpark drafter reads the residual after layers 1, 8, 16, 20, 26; the E1 edit moves its two downstream inputs by ≤ 0.25 % of their natural sd, so the τ loss is a composition effect (loops are the drafter's best case), not input corruption; the τ-preserving column choice (E1-τ) breaks fewer loops and loses the pass gain (79 / 144, 4,985) — not a forwards lever; on the 144-problem screen the β ladder is not monotone (83 / 79 / 85 at β = 0.5 / 0.75 / 1; ± 3–4 problems is the noise floor). **D53: E\* = E1 β = 0.5 top-64** (the only eligible new arm; lowest forwards per solve, 4,738 vs 4,768 — a rule-based choice inside the noise). Step 2 (**D52 met**): on DEV-EDIT the edit moves the frontier under a budget — E\*+8,192 97 / 150 at 2,161 (A0+8k 92 at 2,276), **E\*+12,288 103 / 150 (0.687) at 2,444** (A0+12k 93 at 2,710: + 6.7 pp [0, +13.3], 18 fixed / 8 broken, p = 0.076, − 9.8 %), E\*+16,384 102 at 2,744 (A0+16k 98 at 2,839); E\*+12,288 dominates every original-model point and A1b-8192 (+ 7.3 pp at + 7.4 %). Step 3 (**D56 not met**): on DEV-VAL, once, E\*+12,288 = 90 / 151 (0.596) at 3,137 against A0+12,288 86 (0.570) at 3,332 — + 2.6 pp [− 3.3, + 8.6], 13 fixed / 9 broken, p = 0.52, − 5.9 %; below half the DEV-EDIT margin, and A1b-8192 (0.603 at 2,552) stays the best DEV-VAL point. **P69**: an unsmoked script branch launched a DEV-EDIT job under a wrong id at the first Step 3 start (killed after 3 min, nothing produced or seen). Step 4 (**D57**, `P6_AUTHORISED=yes`): the harness was retooled for S2 loop edits (CPU-only loop kernel, 600k-value limit, one 48-problem screen check on SGLang + DSpark, Step 1/2 artefacts supplied without the E1 recipe) and validated model-free end-to-end and with a GLM-5.4 shakedown (USD 0.46); three paid sessions on `openai/gpt-6.2-astra-pro` completed with explicit submits (USD 3.04 + 3.11 + 3.94, 49–55 min each, 3 checks each); their edits screened at − 15 to − 20 % forwards per solve on the 48-problem subset, but the best one on DEV-EDIT at B\* is **97 / 150 at 2,661 — above A0+12k (93 at 2,710, + 2.7 pp [− 3.3, + 8.7]), below the closed-form E\* (103 at 2,444): not accepted** (the second: 91 at 2,767); on the full 144-problem screen it is 75 at + 6.5 %. The 48-problem check cannot rank edits (best-of-3 on 48 problems selects noise). **Decision: the loop edit moves the DEV-EDIT frontier under a thinking budget, but its held-out effect is within noise at this sample size; A1b-8192 stays the only lever confirmed on DEV-VAL. The planned programme (P0′–P8′) is complete; no further phase is pre-registered.** Tests: 93 passed / 10 skipped / 8 deselected. USD spent in v2: 10.56 of 90.

---

## 9. Editor harness v2 (`ext/wsp-editor/`, `src/guard/kernel.py`)

Changes already made in the handoff:

- Auto-submit never submits a patch whose probe check flagged side effects (CONTROL ΔNLL > 0.05); the skipped candidate is recorded in `AUTO_SUBMIT.json` (`skipped_side_effect_candidate`). Test: `tests/test_kernel_rules.py::test_auto_submit_skips_side_effect_patch`.
- Predictive USD stop: a session is stopped when its spend plus 1.15 × the last turn would exceed `usd_cap` or the global cap (v1 checked only after the fact; ed-fable-2 spent 18.01 on a 15 cap). Global cap per ledger via `WSP_GLOBAL_USD_CAP` (default 90); new ledger `LEDGER.csv` for v2, v1 ledger archived (`docs/v1/LEDGER_v1.csv`, 34.80 USD).
- Kickoff text derived from `time_limit_min` and the measured check durations (v1 said "90 minutes, probe 3–5, mini 30–45" regardless of settings).
- The brief no longer mentions DEV-VAL scoring; it states that the orchestrator scores on hidden held-out problems with the same metrics as `wsp_check`, thresholds as CLI options (`--min-use-rate`, `--max-drop-pp`).
- v1 findings and the input-role failure description are inputs (`--findings @file|none`, `--focus @file|none`, defaults `briefs/findings_v1.md`, `briefs/focus_input_role.md`); the start-state claim is `--start-note` (no longer hard-coded "the start state already emits").
- Kernel wrapped by bwrap on Linux (`sandbox.mjs`); evaluator portable (`evaluate.sh`); pi ≥ 0.74 compatibility (tool error flag inside `result`, optional `--no-mcp`); auto-compaction disabled in `.pi/settings.json`.

To do in P0/P6:

- Port the kernel namespace to the torch backend (`E`, `fwd`, `fwd_patched`, `write_patch`), keep the forward accounting (F_BUDGET 300 units, F_MAX_TEXTS 64, per-call wall limit 300 s, automated-sweep detection) and the guard (torch autograd/optimizers/`torch.linalg.lstsq`/`solve`/`pinv` must be blocked like their MLX/numpy counterparts — extend `src/guard/denylist.json` and its tests).
- Add the NFE metrics (τ via the drafter, NFE_tgt) to the mini check, replacement-mode patches (reservoir IDs instead of new IDs), and scope `S-D` (drafter rows) to `write_patch` and the brief.
- Mini check on GPU: the kernel must release the model (or vLLM must run with a small memory share) — 12 GB holds one 4B model plus KV cache, not two copies.

Post-handoff review: session IDs cannot reuse an existing directory; auto-submit verifies the exact patch files that passed the probe and refuses non-finite CONTROL NLL deltas; mini retries have fresh artifacts and only the pending evaluation can be scored. The pi child checks projected spend before another provider request. The USD cap is an estimate based on completed usage, not a provider-side hard limit. One in-flight response can overrun it, and real sessions must not run concurrently against the same ledger.

---

## 10. Budget, authorisation, ledger

- OpenRouter: v2 ledger cap 90 USD (`WSP_GLOBAL_USD_CAP`); per-session caps GLM-5.4 10 USD (free tier when available), GPT-6 Astra 15 USD, Claude Fable 5.2 30 USD. Each paid session needs the user's explicit "go" for that session; run `ext/wsp-editor/preflight.sh --session <shakedown-id> --mini-session <smoke-id> --cap <usd>` with fresh evidence from the current backend first.
- GPU time is free but exclusive; long jobs go through the queue (append-only `runs/queue.txt`, pause file), never edit a line the driver may have read.
- Never print or store the API key; `.env*` is gitignored.

---

## 11. Reporting

`REPORT.md` (v2) sections: status; main decision table (arm, vocabulary mode add/replace, scope, fitting yes/no, drafter, pass@1 with split label and CI, L_tok, τ, NFE_tgt, bytes/fwd, use_rate, spurious rate, CONTROL ΔNLL, run path); hypotheses (H2.x, below); phase log; problems (P-numbers continue from v1's P25); deviations from this spec (D-numbers).

Hypotheses to test:

- H2.1 A concise prompt (A1) reduces NFE_tgt more than any vocabulary arm. 
- H2.2 With the drafter on, the realised NFE saving of merging is less than half of its token saving.
- H2.3 Sampled corpora give more stable token sets and fewer spurious emissions than greedy corpora.
- H2.4 Fixed-V replacement in reservoir rows performs like the add-rows mode (no penalty from reuse) when the reservoir is padding/placeholder rows.
- H2.5 Without drafter adaptation, merged tokens reduce τ; with S-D rows, τ recovers.
- H2.6 No training-free construction or editor fixes the input role well enough to beat the safe filter (the v1 floor) — the null hypothesis.

---

## 12. Risks

- Numerical drift MLX → CUDA changes greedy outputs; compare distributions, not strings (P0-3).
- Sampling makes paired tests noisier; use n = 4 seeds and report CIs; keep the greedy column.
- Tokenizer surgery on reused vocabulary entries can silently change other tokenizations — the P3 acceptance test is mandatory.
- vLLM support for Qwen3.5 GDN layers, native MTP and DSpark on a single consumer GPU may be incomplete; fall back to DeepSpec/HF evaluation for τ and record it.
- 12 GB VRAM: Qwen3-4B + DSpark may not fit in bf16 with useful batch sizes; FP8 target changes numerics (label it).
- Editor sessions are expensive and so far never beat the safe filter; P6 is gated on P4 for that reason.

---

## 13. Prompts for pi

### 13.1 Kickoff (first run on WSL)

Use the [WSL kickoff prompt](docs/WSL-KICKOFF.md). It governs the first run and stops after P0 for a handoff.

### 13.2 Resume (after any interruption)

```
Resume wsp-vocab v2. Read SPEC.md §0, §8 and §10, then REPORT.md sections Status and the last three log entries, then
`git log --oneline -15` and `runs/queue.txt` / `runs/queue.pause`. Check for running GPU jobs (nvidia-smi, the lock file) and
leftover processes before starting anything. Continue the current phase from the last committed step. Do not repeat
measurements that already have FINISHED markers. Same constraints as in the kickoff.
```

### 13.3 Editor session (brief generated by `ext/wsp-editor/cli.mjs`)

The editor brief is generated, not hand-written: `node ext/wsp-editor/cli.mjs --editor-model <model> --tokens <tokens.json> --init <arm> --scope <S1|S1u|S2|S-D> --check-budget <n> --usd-cap <usd> [--start-patch <dir>] [--start-note <text>] [--findings @file] [--focus @file] [--hint @file]`. Review the generated `sessions/<id>/task_brief.md` before a paid session; it must state the scope, the reservoir mode, the time limit and the check durations, and must not mention held-out data.

---

## Appendix A — Repository map

| Path | What |
|---|---|
| `SPEC.md` | this spec (v2) |
| `docs/v1/` | v1 spec, report, handoff, state, ledger (frozen) |
| `src/tok/` | token selection (`select.py`), ID-level tokenizer patch (`patch.py`), tests |
| `src/model/` | base engine, patched model, patch building, model facts (MLX today; P0 ports) |
| `src/baselines/` | `stat`, `stat-v2`, `stat-v2-safe`, `gain_safe`, ridge reference |
| `src/probes/` | teacher-forced probes (calib_out, emit_recall, KL_in, drift, CONTROL NLL) |
| `src/eval/` | runner, LCB evaluator wrapper (sandboxed), metrics, summaries, splits |
| `src/guard/` | no-train guard and the editor kernel |
| `ext/wsp-editor/` | pi extension (tools, sandbox, session runner, CLI, self-test, mock provider, briefs) |
| `tools/` | `saving_potential.py` (log-based potential), `handoff/` (X1 reservoir, range fetch), `wsl_setup.sh`, `dump_lcb_meta.py` |
| `data/` | splits (`splits.json`, ids), corpora (`code_aux*.jsonl`, `control.jsonl`); problems are regenerated from LCB |
| `runs/` | v1 run artefacts (configs, metrics, probes; generated outputs removed), `handoff_x1/` |
| `sessions/` | v1 editor sessions (briefs, kernel logs, notes, patches; transcripts gzipped) |
| `patches/` | v1 patches (manifest, tokens, deltas) |
| `report_assets/` | v1 plots and decision table |
