# SPEC: editing an LLM vocabulary without fine-tuning (Weight-Space Programming)

Version 1.1-en · 2026-11-27 · executor: pi-agent (orchestrator GLM-5.4) · hardware: MacBook M5 Pro, 48 GB

Changes in 1.1: added the reference arm `ridge` (closed-form fit, orchestrator script only, section 6.6), hypothesis H7, and the switch `ALLOW_CLOSED_FORM_FOR_EDITOR` (section 1.1).

This file is the complete assignment. Read it in full before starting, and re-read section 13 at the start of every iteration.

---

## 0. The idea in five lines

1. Take an open model (Qwen3.5-4B, bf16, MLX) and measure it on LiveCodeBench v6.
2. Add a few tokens to the vocabulary; each one replaces a frequent sequence of old tokens (Python standard library and frequent code patterns).
3. Initialise the new embedding rows from the old embeddings.
4. After that, an LLM editor (subagent) edits the weights directly: no gradients, no optimisers, no fitting.
5. Compare quality (pass@1) and token consumption before and after. Everything goes into the living report `REPORT.md`.

## 1. Hard rules (invariants)

You may not change these rules yourself. If a rule gets in the way, record the problem in the report and keep working within the rule.

### 1.1. No fine-tuning

Forbidden in any code that affects the weights:

- automatic differentiation: `mx.grad`, `mx.value_and_grad`, `nn.value_and_grad`, `torch.autograd`, `.backward()`;
- any optimisers: `mlx.optimizers`, `torch.optim`, `scipy.optimize`, evolutionary and Bayesian search (CMA-ES, Optuna, etc.);
- fitting to target values with solvers: `lstsq`, ridge, logistic regression, `sklearn.*.fit`, `pinv`/`solve` used for regression;
- "change numbers → measure metric → change again" loops outside the check budget (section 8.3);
- LoRA, adapters, prefix/prompt tuning, distillation with a loss function.

Allowed:

- forward passes of the original model for analysis (activations, logits, attention);
- descriptive statistics: means, covariances, differences of means, norms, projections, SVD/PCA as an analysis tool;
- writing into the weights values that the editor derived by reasoning and an explicit formula;
- a limited number of patch checks (budget B, section 8.3).

The boundary is drawn like this: the LLM decides every number and can explain it in words; a numerical solver does not make the decision.

The only exception is the reference arm `ridge` (section 6.6):

- it is computed by an orchestrator script, not by the editor;
- its formula and all constants are fixed in this specification; there is no search;
- in every table and conclusion it is labelled "closed-form fit" and does not count towards the verdict "works without fine-tuning";
- its results and vectors are never shown to the editor.

Switch: `ALLOW_CLOSED_FORM_FOR_EDITOR = false`. While it is `false`, solvers are blocked in the editor kernel. Only the user may change this value, by editing this line.

### 1.2. Data hygiene

- Only the orchestrator sees TEST, and only for final configurations. The editor subagent has no access to TEST in any form.
- Tokens, formulas, scales and configurations are chosen only on SELECT / DEV-EDIT / DEV-VAL.
- One TEST run per configuration. A re-run is allowed only after fixing an infrastructure bug, with a note in the report.

### 1.3. Integrity and reproducibility

- The original checkpoint is read-only. Patches are stored separately as deltas (section 6.4).
- Every run records: config, sha256 of the base weights, sha256 of the patch, code version (git commit), seed.
- Greedy decoding (temperature 0) in all main runs.

### 1.4. Money and secrets

- The OpenRouter key is read from the environment variable `OPENROUTER_API_KEY`. Never write it to files, logs, the report or git.
- Hard stop: 90 USD total spend. Do not touch the last 10 USD.
- Limit per editor session: 10 USD. If exceeded, the session is aborted and marked `aborted_budget`.
- Every call is recorded in `LEDGER.csv` (section 9).

### 1.5. Honest reporting

- Negative results and failures are recorded in the same detail as successes.
- Every number in the report links to `runs/<run_id>/`.
- Do not present an assumption as a measurement. Tag statements: `[measured]`, `[inference]`, `[hypothesis]`.

---

## 2. Hypotheses and predictions

| ID | Hypothesis | How it is tested |
|---|---|---|
| H0 | The saving potential on LCB is small: with 8–128 new tokens, output tokens drop by a few percent | Stage E1, no weight edits |
| H1 | With tied weights and mean initialisation the model almost never emits a new token | Stage E3, metric `emit_recall` |
| H2 | Mean initialisation breaks the input role: after a new token the continuation distribution differs from the original | Stage E3, metric `KL_in` |
| H3 | A fixed formula on activation statistics (no LLM) delivers most of the effect | Stage E4 |
| H4 | The LLM editor adds gains on top of the formula from H3 | Stages E6–E7 |
| H5 | Editing only the new rows is enough; editing the model body is not needed | Comparison of scopes S0/S1/S2 |
| H6 | The effect is unstable across editor sessions | Repeat of one configuration |
| H7 | The editor, without a solver, reaches the `ridge` level on the output role | Comparison with arm `ridge`, metrics `calib_out`, `emit_recall`, `emit_fp` |

Rationale for H1. If the logit is \(z_v = h \cdot E[v]\) and the row of new token \(a\) is the mean of the rows of \(t_1..t_k\), then \(z_a = \frac{1}{k}\sum_i z_{t_i} \le \max_i z_{t_i}\). The new token cannot overtake the most probable of its components. Verify on the real model that the output layer is actually tied to the embeddings and has no bias.

Asymmetry of roles, important for interpretation:

- Failure of the output role is harmless: the model just emits the old sequence, the text is the same, there is no saving.
- Failure of the input role is harmful: the new token enters the prompt through tokenisation and the model misreads it.
- A false emission of a new token is harmful: a spurious identifier ends up in the code.

---

## 3. Environment

### 3.1. Model

- Primary: `Qwen/Qwen3.5-4B`. Per the model card: vocabulary of 248,320 tokens, tied input and output embeddings, reported LiveCodeBench v6 score 55.8. Verify all of this yourself (section 3.4).
- Precision: bf16, no quantisation. MLX quantised weights are stored in groups with a shared scale, which makes editing individual rows awkward.
- Conversion: `mlx_lm.convert --hf-path Qwen/Qwen3.5-4B --mlx-path models/qwen35-4b-bf16` (without `-q`).
- Fallback model if the primary one does not run: any open 3–5B model with open weights and a BPE tokenizer; justify the choice in the report.
- Reasoning mode: off for the main matrix (`enable_thinking: false` in the chat template; verify the exact parameter name). Reasoning on is used only in E8.

### 3.2. Software

- Python 3.11+, `mlx`, `mlx-lm`, `safetensors`, `numpy`, `tokenizers`, `transformers` (tokenizer and chat template only), `datasets`.
- LiveCodeBench: repository https://github.com/LiveCodeBench/LiveCodeBench, code generation scenario, `--release_version release_v6`.
- Generation is done by our own runner; evaluation by the stock `python -m lcb_runner.runner.custom_evaluator --custom_output_file <file>`; file format: a list of `{"question_id": ..., "code_list": [...]}`. Check against the README of the current version.
- Generated code is executed locally: keep the stock timeouts, run under a separate user or in a container if available.

### 3.3. Directory layout

```
wsp-vocab/
  SPEC.md                 # this file
  REPORT.md               # living report (section 12)
  STATE.json              # loop state for resuming
  LEDGER.csv              # OpenRouter spend
  models/                 # base weights (read-only)
  data/
    select/ dev_edit/ dev_val/   # visible to the editor: select, dev_edit
    test/                        # orchestrator only
  src/
    tok/        # tokenizer patch
    model/      # model wrapper, patch application
    eval/       # LCB runner, metrics, statistics
    probes/     # teacher-forced diagnostics (section 7.2)
    baselines/  # scripts for arms stat and ridge (outside the editor kernel)
    guard/      # no-train guard (section 8.4)
  ext/          # pi extension for the editor subagent
  runs/<run_id>/  # config.json, patch/, outputs.json, metrics.json, log.txt
  sessions/<session_id>/  # editor transcript, code, NOTES.md, patch/
```

### 3.4. Mandatory fact checks (stage E0)

Record the result of each in the report:

1. Vocabulary size, embedding dimension, parameter count.
2. Whether weights are tied: is the output layer tensor the same as `embed_tokens` (or implemented via `as_linear`). Is there a bias.
3. Tokenizer type (byte-level BPE?), presence of a merge table, list of special tokens.
4. Which standard-library names are already a single token (with and without a leading space).
5. Composition of `release_v6`: number of problems, date range, platforms. Per the README: 1055 problems, May 2023 – April 2025. Which slice the reported 55.8 was measured on is unknown; find out if possible.
6. Generation speed (tokens/s) and estimated duration of one TEST run.

---

## 4. Data and splits

Sort the `release_v6` problems by publication date. Split by time, no shuffling:

| Part | Size (for 1055 problems) | Who sees it | Purpose |
|---|---|---|---|
| SELECT | oldest ~355 | everyone | corpus for token selection and activation statistics |
| DEV-EDIT | next 150 | editor and orchestrator | patch checks inside an editor session |
| DEV-VAL | next 150 | orchestrator only | choosing configurations between stages |
| TEST | newest 400 | orchestrator only | final numbers |

If the actual composition differs, keep the proportions and record the actual sizes. Freeze the list of `question_id` for each part in `data/splits.json` before the first run.

Additional corpora:

- `CODE-AUX`: standard-library sources from the local Python installation plus the original model's answers on SELECT. Used for frequencies and statistics.
- `CONTROL`: 200 short non-code texts (Russian, English, JSON, numbers) for side-effect checks. Collect from open sources and freeze the file.

Note on leakage. The model was released after the problem dates, so absolute pass@1 values may be inflated. This is not critical for a paired before/after comparison; mention it in the report.

---

## 5. Tokenizer

### 5.1. Mechanism (variant A — addition, primary)

A patch on top of the old tokenizer's IDs; the old tokenizer itself is not modified:

```
encoding:  text → old tokenizer → old IDs → replace selected sequences with new IDs
decoding:  new IDs → expand into old IDs → old decoder
```

- New IDs: `V, V+1, ..., V+m-1`.
- A new token is stored as a sequence of old IDs, not as a string.
- Replacement is greedy left-to-right, longest match (via a trie).
- The chat template is applied with the old tokenizer; replacements do not cross special tokens, role boundaries or message boundaries.
- Streaming decoding: expand first, then the stock detokenizer.

Properties that follow from the construction and must be confirmed by tests: decoded text matches the original behaviour; token length does not increase on any input.

### 5.2. Variant B — reusing rare IDs (secondary, stage E8)

- Vocabulary size does not change; m rare old tokens give up their IDs to new ones.
- A removed token is decomposed recursively through the BPE merge table into the remaining tokens.
- Protected set (must not be removed): special tokens, byte and single-character tokens, tokens without a verified exact decomposition, anything occurring in SELECT/CODE-AUX/CONTROL above a threshold.
- Removal cost: \(C(r) \approx f(r)\,(|F(r)|-1)\); with several removals, recompute jointly.
- Save a copy of the original rows before overwriting; initialisation of new tokens is always computed from the original matrix.

### 5.3. Token selection

Candidates are sequences of 2–4 old IDs (up to 6 for standard-library names), collected on SELECT and CODE-AUX.

Candidate score:

\[
G(a) = w_{in}\, f_{in}(a)\,(k_a-1) + w_{out}\, f_{out}(a)\,(k_a-1)
\]

- \(f_{out}\) is the frequency in the original model's answers on SELECT, \(f_{in}\) the frequency in prompts.
- Main mode: \(w_{out}=1,\ w_{in}=0.25\) (the goal is faster generation).
- Selection is iterative: take the best → recompute overlapping occurrences → next.
- Variants with and without a leading space are different candidates.
- Exclude candidates containing special tokens, a newline followed by variable-length indentation, or literals from problem statements.
- Compute the final saving by actual re-tokenisation, not by the formula.

Token sets:

| Set | Size | Contents |
|---|---|---|
| TS-std-8 | 8 | standard-library names and expressions with the highest G |
| TS-std-32 | 32 | same, wider |
| TS-gain-32 | 32 | top by G with no restriction on meaning (any code patterns) |
| TS-gain-128 | 128 | same, wider |

Start with TS-std-8: on a small set the effect of each token is visible.

### 5.4. Tokenizer tests (mandatory before any runs)

- Round-trip on SELECT, CODE-AUX, CONTROL and synthetic data: tabs, CRLF, Cyrillic, combining characters, emoji, JSON, escape sequences, strings that look like special tokens.
- Length does not increase (variant A) on all texts.
- With m=0 the wrapper produces byte-identical IDs to the old tokenizer.
- Saving and loading the patch does not change the result.
- Compare greedy replacement with optimal (dynamic programming) on SELECT: record the lost saving.

---

## 6. Model and weights

### 6.1. Wrapper

One wrapper `PatchedModel(base, patch)` for all variants. Identity requirement: with an empty patch it reproduces the original model — the same logits (up to bf16 error) and the same texts on 50 SELECT problems.

### 6.2. Edit scopes

| Scope | What may be changed | Parameters |
|---|---|---|
| S0 | only the new rows of the tied matrix E | m·d |
| S1 | separate rows for new tokens: input \(e_a\), output \(u_a\), plus a scalar bias \(b_a\) | 2·m·d + m |
| S2 | S1 + pointwise edits of the model body | S1 + at most 0.02% of the model parameters |

Implementing S1 without duplicating matrices: lookup for ID ≥ V goes to a separate table `E_in_new`; logits = concatenation of `h·Eᵀ` and `h·U_newᵀ + b`. Old rows are untouched under S0/S1 — verify by comparing hashes.

For S2 a side-effect check on CONTROL (section 7.4) and a record of the exact number of changed values are mandatory.

### 6.3. Initialisations without an LLM

Notation: new token \(a \leftrightarrow (t_1..t_k)\), \(E_0\) is the original matrix.

- `mean` (S0): \(e_a = \frac{1}{k}\sum_i E_0[t_i]\).
- `exp` (S1, AdaptiVocab formulas): input row with weights \(\propto e^{2i}\) (emphasis on the end of the sequence), output row with weights \(\propto e^{-2i}\) (emphasis on the start).
- `last-first` (S1): \(e_a = E_0[t_k]\), \(u_a = E_0[t_1]\) — the limiting case of `exp`.
- `stat` (S1): a fixed formula on activation statistics, no LLM, section 6.5.
- `ridge` (S1): closed-form fit of the output row, section 6.6. Not a "no fine-tuning" method.

### 6.4. Patch format

```
patch/
  manifest.json   # base_sha256, tokenizer_patch_sha256, scope, list of tensors and indices, n_changed, author, session_id
  delta.safetensors   # new rows and/or sparse deltas (tensor, indices, values)
  tokens.json     # new IDs → sequences of old IDs
```

### 6.5. Arm `stat`: the "formula without LLM" control

Needed to separate the LLM's contribution from that of simple statistics. The orchestrator writes the script once, without trying variants against metrics:

- Output row: \(u_a = \alpha\,(\mu^{+}_a - \mu^{-}_a) + E_0[t_1]\), where \(\mu^{+}\) is the mean of final hidden states (after the last normalisation) at SELECT positions where the original model greedily continues with the whole sequence; \(\mu^{-}\) is the mean at positions where the next token is \(t_1\) but the sequence does not continue. \(\alpha\) is set by a single formula: so that the mean logit of \(a\) on the positive positions equals the mean logit of \(t_1\) there plus 1.
- Input row: \(e_a = E_0[t_k] + \delta\), where \(\delta\) is the mean difference between the first block's output at position \(t_k\) of the full sequence and the first block's output for a lone \(t_k\) in the same context, mapped back by plain subtraction (no solver). If this construction cannot be implemented for the architecture, keep \(e_a = E_0[t_k]\) and record that.

The formula is frozen before measurements on DEV-VAL. It may not be changed after looking at metrics; you may create `stat-v2` as a separate arm with the reason recorded.

### 6.6. Arm `ridge`: the "closed-form fit" reference

Purpose: show how much the best linear method can get out of a single output row. It is a ceiling for comparison, not a candidate for the final method.

What is fitted: only the output row \(u_a\) and bias \(b_a\) of each new token. Input rows are taken unchanged from arm `stat`.

Data (SELECT and CODE-AUX only), separately for each token \(a = (t_1..t_k)\):

- Candidate positions: all positions \(c\) where \(P_0(t_1 \mid c) > 0.01\), plus random code positions numbering 20× the candidates but at most 50,000. Random sampling uses a fixed seed.
- Features: the final hidden state \(h_c\) after the last normalisation (what is multiplied by the output matrix). Matrix \(X\) of size n×d.
- Target logit for candidates: \(y_c = \mathrm{logsumexp}(z_0(c)) + \max(\log P_0(t_1..t_k \mid c),\ -20)\). The sequence probability is computed exactly, by a forward pass with the sequence appended.
- Target logit for random positions where \(P_0(t_1 \mid c) \le 0.01\): \(y_c = \mathrm{logsumexp}(z_0(c)) - 20\).

Solution (float64, numpy, one call per token):

\[
(u_a, b_a) = \arg\min_{u,b} \sum_c (h_c \cdot u + b - y_c)^2 + \lambda \|u - u_0\|^2
\]

- \(u_0\) is the output row of arm `mean`.
- \(\lambda = \frac{1}{d}\,\mathrm{tr}(X_c^\top X_c)\), where \(X_c\) is the centred feature matrix. The value is computed by the formula, not tuned.
- \(b\) is not penalised (centre \(X\) and \(y\), then \(b = \bar y - \bar h \cdot u\)).
- Equal example weights.

Constraints:

- One run with these constants. No search over \(\lambda\), thresholds or sample composition against DEV metrics.
- If the result is clearly broken because of a formulation error (for example, a degenerate matrix), `ridge-v2` is allowed as a separate arm with the reason recorded; `ridge` stays in the table.
- The script lives in `src/baselines/ridge.py` and is run by the orchestrator outside the editor kernel. The editor's guard is not relaxed.
- Not available to the editor: the script, the resulting vectors, the arm's metrics.

Overfitting control: compute `calib_out`, `emit_recall`, `emit_fp` separately on SELECT (where the fit was done) and on DEV-VAL. Record the gap in the report.

How to read the result together with `stat` and the editor:

| Observation | Conclusion |
|---|---|
| editor ≈ `stat` < `ridge` | the LLM adds almost nothing to simple statistics; the linear ceiling is not reached |
| `stat` < editor ≈ `ridge` | the editor reached the linear ceiling on the output role without a solver (H7) |
| editor > `ridge` | the editor's contribution lies beyond the output row (input role, model body) |
| `ridge` ≈ `stat` | simple statistics already exhaust the output role; the bottleneck is elsewhere |
| `ridge` good on SELECT and bad on DEV-VAL | too little data per token; the ceiling is uninformative for this token set |

---

## 7. Metrics

### 7.1. Primary (TEST, greedy decoding)

- `pass@1` and the paired difference against M0: number "fixed" / "broken", exact McNemar test, 95% bootstrap CI (10,000 resamples over problems).
- `out_tokens`: number of generation steps per problem (in new tokens); `out_tokens_T0`: length of the same text in old tokens.
- `saving_out = 1 - out_tokens / out_tokens_T0` — realised saving on the model's own text.
- `saving_vs_M0 = 1 - out_tokens(Mx) / out_tokens(M0)` — saving relative to the original model (includes changes in the text itself).
- `in_tokens` and `saving_in`.
- `wall_time` per problem, tokens/s, prefill and decode separately.
- Share of answers truncated by the length limit.

The answer length limit is the same for all arms and is counted in old tokens (after expansion), so that the new vocabulary gets no hidden advantage.

### 7.2. Teacher-forced diagnostics (cheap, no generation)

Probe set: fixed positions in texts where the sequence \(s=(t_1..t_k)\) of a new token occurs. Separate sets for SELECT (collecting statistics), DEV-EDIT (editor), DEV-VAL (orchestrator).

The ideal behaviour we compare against:

- Output: \(P_{new}(a \mid c) = P_0(t_1..t_k \mid c) = \prod_i P_0(t_i \mid c, t_{<i})\); and \(P_{new}(t_1 \mid c) = P_0(t_1 \mid c) - P_0(s \mid c)\).
- Input: \(P_{new}(\cdot \mid c, a) = P_0(\cdot \mid c, t_1..t_k)\).

Metrics:

- `KL_in`: KL between \(P_0(\cdot \mid c,s)\) and \(P_{new}(\cdot \mid c,a)\) at the position right after the token, and the mean over the next 8 positions; `top1_in` — argmax agreement.
- `calib_out`: mean absolute difference between \(\log P_{new}(a \mid c)\) and \(\log P_0(s \mid c)\).
- `emit_recall`: share of positions where M0 greedily continues with the whole sequence and Mx picks \(a\).
- `emit_fp`: share of positions where Mx picks \(a\) but M0 does not greedily continue the sequence. Compute over all code positions, not only the probes.
- `drift_old`: KL at positions unrelated to new tokens (should be near zero for S0/S1).

### 7.3. Use of new tokens during generation

- `use_rate`: of all places in the generated text where a sequence occurs, the share emitted as a single new token.
- Per token: frequency, recall, false emissions.
- Share of answers with a Python syntax error (`ast.parse`).

### 7.4. Side effects

- Perplexity on CONTROL before and after.
- pass@1 on 100 DEV-VAL problems with new tokens masked on output and not used on input: must match M0 (a test that the edit did not touch anything else).
- Number of changed parameters.

### 7.5. Criteria (fixed in advance)

- "Works": realised output-token saving is at least half of the potential (E1) and the lower bound of the 95% CI for Δpass@1 is above −3 pp.
- "Harms": the upper bound of the CI for Δpass@1 is below 0.
- Otherwise "indistinguishable"; say so. With 400 problems and accuracy around 50% the standard error of a single estimate is about 2.5 pp, so rely on the paired comparison.
- The verdict "works without fine-tuning" is given only for arms without fitting. Arm `ridge` gets its own verdict on a separate line.

---

## 8. Editor subagent

### 8.1. pi extension (build it yourself)

Vanilla pi has no subagents; you write the extension you need. Reference material (check against the installed version):

- Extensions documentation: https://pi.dev/docs/latest/extensions — an extension is a TypeScript module; tools are registered via `pi.registerTool({ name, label, description, parameters, execute })`, parameter schema in typebox.
- Official subagent example (spawns a separate `pi` process with its own system prompt, model and tool set): https://github.com/earendil-works/pi/tree/main/packages/coding-agent/examples/extensions/subagent/
- Package `pi-subagent-extension` — may be used as a base if the licence allows; agents are described by markdown files with a YAML header (`name`, `description`, `tools`, `model`).
- Use the installed skills and the z.ai search MCP to read documentation; do not guess the API.

Requirements for the extension `ext/wsp-editor`:

1. Orchestrator tool `wsp_session_start({editor_model, task_brief_path, scope, check_budget, usd_cap})` → `session_id`. Starts an isolated editor process.
2. The editor has exactly three tools:
   - `wsp_python({code})` — execution in a persistent Python kernel with working directory `sessions/<id>/sandbox/`. Preloaded in the kernel: `base` (original model, read-only), `tok` (patched tokenizer), `data.select`, `data.dev_edit`, functions `acts(texts, layers)` and `logits(texts)` for the original model.
   - `wsp_check({patch_path, kind})` — the only permitted way to run the patched model. `kind`: `probe` (section 7.2 metrics on DEV-EDIT) or `mini` (generation on 40 DEV-EDIT problems: pass@1, saving, use_rate). Each successful check deducts 1 from the budget and returns the remainder.
   - `wsp_submit({patch_path, notes_path})` — submit the final patch and `NOTES.md`.
3. The editor has no bash, no arbitrary file reads, no network. The directories `data/test`, `data/dev_val`, `src/baselines` and `runs/` are not exposed to the sandbox.
4. All code from `wsp_python` passes the no-train guard (section 8.4) before execution.
5. Cost accounting: after every model response read usage from the OpenRouter response, append to `LEDGER.csv`, and abort the session if `usd_cap` is exceeded.
6. The full transcript (messages, code, outputs, checks) is written to `sessions/<id>/transcript.jsonl`.
7. Extension self-test: a dummy session with a stub model completes the full cycle and aborts correctly on the check budget and on money.

### 8.2. Editor models

| Editor | ID (verify via `GET https://openrouter.ai/api/v1/models`) | Purpose |
|---|---|---|
| GLM-5.4 | your own provider | debugging the harness and a free arm |
| GPT-6 Astra | `openai/gpt-6-astra` (not 6.2) | pilot and possibly the main matrix |
| Claude Fable 5.2 | `anthropic/claude-fable-5.2` | pilot and possibly the main matrix |

Take prices, exact IDs and any long-context surcharges from the `/models` response, not from memory. Enable prompt caching if the provider supports it.

### 8.3. Check budget

- B ∈ {10, 25, 50} checks per session.
- Forward passes of the original model for analysis are not limited in number but are limited by session time (90 minutes).
- Any run of a model with modified weights outside `wsp_check` is a violation; the session is marked `invalid` and excluded from results. The orchestrator verifies this from the transcript.

### 8.4. No-train guard

`src/guard/` — two lines of defence:

- Static: AST parse of the editor's code; reject on import or call of anything forbidden in section 1.1 (the list of names is kept in `guard/denylist.json`).
- Dynamic: in the kernel the forbidden functions are replaced with stubs that raise an exception.

The guard always applies to the editor kernel. The script `src/baselines/ridge.py` is executed by the orchestrator in a separate process and is not subject to the guard; it is the only place in the project where a solver is called.

Every trigger is recorded in the transcript and in the "Problems" section of the report. Test the guard before the first paid session.

### 8.5. Editor assignment (template `task_brief.md`)

```
You are editing the weights of a language model directly. Gradients, optimisers and
solver-based fitting are forbidden and blocked. You decide the values yourself.

Target: {model}, {n_params} parameters, d={d}, vocabulary V={V}, embedding weights {tied|untied}.
{m} tokens have been added to the vocabulary; each replaces a sequence of old tokens (tokens.json).
Current state of the new rows: {init}.

Goal. For each new token a = (t1..tk):
  output: P_new(a | c) ≈ P_0(t1..tk | c); the model must emit a where the original
          model would have emitted the whole sequence, and not emit it elsewhere;
  input:  P_new(· | c, a) ≈ P_0(· | c, t1..tk).
Behaviour on texts without new tokens must not change.

Edit scope: {scope} (what you may change — see the description).
Tools: wsp_python, wsp_check ({B} checks left), wsp_submit.
Data: data.select (statistics), data.dev_edit (checks). You have no test data.

Deliver: a patch in the patch/ format and NOTES.md: what mechanism you found, what you
changed and why, which checks you ran, what you expect on unseen data, what did not work.
```

Substitute only verified values. Do not hint the `stat` formula to the editor and do not mention the `ridge` arm: we want to see what it finds on its own. In the separate arm `hint` (E7) the `stat` formula and its results are given to the editor as a starting point; `ridge` is not disclosed there either.

---

## 9. OpenRouter budget

| Item | Sessions | Limit per session | Total |
|---|---|---|---|
| Pilot: Astra and Fable, identical configuration | 2 | 10 USD | 20 |
| Main matrix with the pilot winner | 6 | 10 USD | 60 |
| Reserve for repeating a failed session | — | — | 10 |
| Untouchable remainder | — | — | 10 |

`LEDGER.csv`: `timestamp, session_id, model, input_tokens, cached_tokens, output_tokens, usd, cumulative_usd`. Before each session check: `cumulative_usd + usd_cap ≤ 90`. If not, do not start the session.

Before the first paid session the whole harness must complete a full cycle with GLM-5.4 as the editor. Arms `stat` and `ridge` do not spend OpenRouter budget.

---

## 10. Stages

After each stage: an entry in the report and a gate decision. Gates do not stop the work; they determine the next step.

### E0. Environment and baseline

- Installation, conversion, checks from section 3.4, splits from section 4.
- M0: original model on SELECT, DEV-EDIT, DEV-VAL (save the answers), then one TEST run.
- Gate: if M0 pass@1 on TEST is below 15% or above 90%, the benchmark is uninformative for this model; record it and change the model or the slice.

### E1. Saving potential (no weight edits)

- From M0 answers on SELECT: share of code tokens versus prose, length distribution.
- For each set from section 5.3: potential input and output saving by actual re-tokenisation on DEV-VAL.
- No-weights control A0: the prompt "write compact code without comments or explanations" — pass@1 and tokens on DEV-VAL. This is a yardstick: how much saving a simple alternative gives.
- Gate: if the potential output saving for TS-std-32 is below 2%, TS-gain becomes the main set; the experiment continues as a test of the mechanics.

### E2. Tokenizer patch and wrapper

- Implement section 5.1, tests from section 5.4, the wrapper from section 6.1 with the identity test.
- Gate: do not proceed without green tests.

### E3. Static initialisations

- Arms: `mean` (S0), `exp` (S1), `last-first` (S1) on TS-std-8.
- Additionally `input-only`: new tokens on input only, masked on output — isolates the input role.
- Measurements: section 7.2 diagnostics on DEV-VAL, generation on DEV-VAL; the best and worst arm go to TEST.
- Tests H1 and H2.

### E4. Formula without LLM and the linear ceiling

- Arm `stat` (section 6.5) on TS-std-8: diagnostics, DEV-VAL, TEST.
- Controls for `stat`: a random direction of the same norm instead of \(\mu^{+}-\mu^{-}\); permuting rows between tokens.
- Arm `ridge` (section 6.6) on TS-std-8: diagnostics on SELECT and DEV-VAL, generation on DEV-VAL, one TEST run.
- Order: freeze and measure `stat` first, then run `ridge`. Do not change the `stat` formula after seeing `ridge` results.
- For the TS-gain-32 set both arms are computed before session R5.

### E5. Editor harness

- Extension from section 8.1, guard from section 8.4, self-tests.
- Dry run: GLM-5.4 as the editor, S1, B=10, TS-std-8. The result goes into the report as a full arm.

### E6. Pilot of paid editors

- Astra and Fable: S1, B=25, TS-std-8, starting state `mean`, identical brief.
- Comparison on DEV-VAL: diagnostics, pass@1, saving, cost, number of changed parameters, quality of `NOTES.md` (did the explained mechanism match the measurements).
- Winner by DEV-VAL; if indistinguishable, the cheaper one.

### E7. Main matrix (pilot winner)

| Session | Scope | B | Set | Start | Question |
|---|---|---|---|---|---|
| R1 | S1 | 10 | TS-std-8 | mean | is a small budget enough |
| R2 | S1 | 50 | TS-std-8 | mean | does a large budget help |
| R3 | S0 | 25 | TS-std-8 | mean | can we stay with tied weights |
| R4 | S2 | 25 | TS-std-8 | best S1 | is editing the model body needed |
| R5 | S1 | 25 | TS-gain-32 | mean | does it scale to more tokens |
| R6 | S1 | 25 | TS-std-8 | mean | repeat of the pilot: variance across sessions (H6) |

If after R1–R3 the picture is clear and the budget allows, run the `hint` arm (start from `stat`, formula disclosed) instead of one of the sessions. Justify the substitution in the report.

Every submitted patch: diagnostics and DEV-VAL; all valid patches of the main matrix go to TEST, one run each.

### E8. Extensions (time permitting, no paid sessions)

- Tokenizer variant B with the best initialisation found.
- TS-gain-128 with arms `mean`, `stat` and `ridge`.
- Reasoning mode on: M0 and the best arm on 150 TEST problems.
- Quantise the best patched checkpoint to 8 bits: does the effect survive.
- Patch transfer: does the editor's formula apply to new tokens it has not seen (generalisation of the recipe).

### E9. Wrap-up

- Summary table; each hypothesis H0–H7 gets a verdict "confirmed / refuted / indistinguishable".
- A separate paragraph: the distance between the best arm without fitting and `ridge` on each output-role metric.
- What transfers to the large production model (different architecture, different vocabulary, SGLang server): only a list of conditions and risks, no experiments.

---

## 11. Arm summary

| Arm | Vocabulary | Weights | LLM | Fitting | Stage |
|---|---|---|---|---|---|
| M0 | original | original | — | no | E0 |
| A0 | original | original, "compact" prompt | — | no | E1 |
| mean | A | S0, mean | — | no | E3 |
| exp | A | S1, exponential weights | — | no | E3 |
| last-first | A | S1 | — | no | E3 |
| input-only | A, output masked | S0, mean | — | no | E3 |
| stat | A | S1, formula on activations | — | no | E4 |
| stat-rand | A | S1, random direction | — | no | E4 |
| ridge | A | S1, output from ridge, input from `stat` | — | yes, closed form | E4 |
| ed-glm | A | S1 | GLM-5.4 | no | E5 |
| ed-astra / ed-fable | A | S1 | pilot | no | E6 |
| R1–R6 | A | S0/S1/S2 | winner | no | E7 |

---

## 12. Report `REPORT.md`

The report is living: updated at the end of every iteration, nothing is deleted, corrections are added as new entries. Report language: English.

```
# Report: vocabulary editing without fine-tuning
## 1. Status            — current stage, what is done, what is next, USD spent, update date
## 2. Main results      — summary table of arms (updated, with a "fitting" column), 3–7 lines of conclusions
## 3. Hypotheses        — table H0–H7: status, evidence, links to runs/
## 4. Setup             — actual versions, sizes, section 3.4 checks, deviations from SPEC
## 5. Results by stage  — E0..E9: tables, plots (PNG in report_assets/)
## 6. Editor sessions   — for each: configuration, cost, checks, what was changed,
                          summary of the mechanism from NOTES.md, whether it matched measurements
## 7. Findings          — numbered, each tagged [measured]/[inference]/[hypothesis]
## 8. Problems          — numbered: what happened, impact on results, what was done
## 9. Deviations from SPEC — what was changed and why
## 10. Iteration log    — date, goal, actions, result, decision
```

Mandatory plots: potential versus realised saving by arm; Δpass@1 with CI by arm; `emit_recall` versus `emit_fp` (arm `ridge` with a distinct marker); `KL_in` by arm; per editor session — the DEV-EDIT metric against check number, with horizontal lines for the `stat` and `ridge` levels.

---

## 13. Work loop

Every iteration:

1. Read `STATE.json`, the "Status" section of the report, and this section.
2. Pick one goal from the current stage (one iteration — one verifiable result).
3. Write to the log: the goal and the expected result, before running.
4. Execute. For an infrastructure bug: fix it and add a test that catches it.
5. Record the result: numbers, links to `runs/`, findings, problems.
6. Update the summary table and the hypothesis statuses.
7. Update `STATE.json`, make a git commit (`E<n>: <what was done>`).
8. Decide by the gates what comes next.

Loop rules:

- Do not start a paid session until these are done: tokenizer tests, wrapper identity test, extension self-test, guard tests, dry run with GLM-5.4.
- Do not move to the next stage with an unexplained discrepancy (for example, the wrapper with an empty patch gives a different pass@1). Find the cause first.
- Verify a suspiciously good result before writing it into conclusions: TEST leakage, length limit, token-counting error, token expansion during evaluation.
- If three iterations in a row make no progress on one goal, record the problem, shrink the task (fewer tokens, fewer problems) or move to the next stage.
- Run long jobs in the background with checkpoints; an interrupted run must be resumable.

Stop conditions:

- E9 is complete;
- spend has reached 90 USD and the remaining stages need paid sessions (then do E8 without paid sessions, and E9);
- an unresolvable blocker — describe it in the report and stop.

What you may decide yourself: implementation details, order within a stage, subsample sizes for debugging, the fallback model. What you may not: the rules of section 1 (including the switch `ALLOW_CLOSED_FORM_FOR_EDITOR`), the composition of TEST, the criteria of section 7.5, the constants of arm `ridge`, the budget limits.

---

## 14. Known risks

| Risk | What to do |
|---|---|
| Saving potential is small (H0) | Continue as a test of the mechanics; main set becomes TS-gain |
| Standard-library names are already single tokens | Check 3.4.4; use compound expressions (`heapq.heappush(`, `sys.stdin.readline`) |
| The editor circumvents the ban through "manual" search | Check budget, transcript audit, `invalid` mark |
| The editor overfits DEV-EDIT | DEV-VAL and TEST are not available to it; compare DEV-EDIT with DEV-VAL |
| The simple formula is no worse than the LLM | That is a result, not a failure: arm `stat` and control A0 exist for this |
| `ridge` overfits: fewer examples per token than dimensions | Compare SELECT and DEV-VAL (section 6.6); report the gap, do not tune constants |
| A `ridge` result leaks into the "no fine-tuning" conclusion | "Fitting" column in every table, separate verdict (section 7.5) |
| Variance across sessions exceeds the effect | Repeat R6; phrase conclusions with the variance in mind |
| Generated code is dangerous to execute | Timeouts, separate user or container |
| Costs grow because of long context | Caching, compact tool outputs, session limit |
| Different answer lengths distort the comparison | Limit in old tokens, report the truncated share |

---

## 15. Sources for cross-checking

- Weight-Space Programming, original blog post: https://rikiyat.github.io/blog/weight-space-programming/
- Replication with Fable 5.2: https://www.lesswrong.com/posts/wg3K6xFFTdM6RmRgn/claude-fable-5-2-can-do-weight-space-programming-about-as
- Critical analysis (equivalence to activation steering): https://www.lesswrong.com/posts/PD8Hmzro4N3piJSMP/a-closer-look-at-sparks-of-weight-space-programming
- Writing few-shot tasks into weights: https://arxiv.org/html/2611.26841v1
- Survey of the field: https://www.preprints.org/manuscript/202611.2644
- AdaptiVocab (token replacement, exponential initialisation): https://arxiv.org/html/2503.19693v2
- Vocabulary expansion with little data (Mean/Align/Merge): https://arxiv.org/html/2406.11477v2
- BPE extension with a no-length-increase guarantee: https://arxiv.org/abs/2509.26124
- In-Place Tokenizer Expansion: https://arxiv.org/abs/2607.15232
- LiveCodeBench README: https://github.com/LiveCodeBench/LiveCodeBench/blob/main/README.md
- pi extensions: https://pi.dev/docs/latest/extensions
- pi subagent example: https://github.com/earendil-works/pi/tree/main/packages/coding-agent/examples/extensions/subagent/

---

## Amendment v1.2 (2026-11-28, authorised by the user; recorded here and in REPORT.md §9 as A1–A8)

A1. Paid sessions: the pilot is removed from the GPU queue. No paid session may start until ALL hold: arms mean, exp, last-first, input-only measured on DEV-VAL (TS-std-8); arm stat-v2 (A3) measured on DEV-VAL (TS-std-8); a free GLM-5.4 session on TS-gain-32 (ed-glm-2) has made at least one successful probe check and submitted a valid patch. If two more GLM sessions fail to submit, stop and report to the user instead of starting the pilot.

A2. Token set for the editors: the pilot (E6) and sessions R1, R2, R3, R4, R6 use TS-gain-32 instead of TS-std-8. R5 becomes the small-set control on TS-std-8 (S1, B=25). Everything else in the E7 table is unchanged. Reason: the E1 gate made TS-gain the main set; TS-std-8 has a 0.18 % saving ceiling.

A3. New no-LLM arm stat-v2 (S1): output row and bias exactly as in stat; input row e_a = E0[t_k] with no delta. The original stat stays in every table unchanged. Freeze stat-v2 before measuring it; do not tune it.

A4. Arm ridge: take the input rows from stat-v2, not from stat. All ridge constants stay as in section 6.6 (plus D22). If a ridge run with stat input rows already exists, keep it as ridge-statin.

A5. Before the pilot, on TS-gain-32: build mean, exp, last-first and stat-v2 patches and run the section 7.2 probes on DEV-VAL (probes only, no generation). The editor start state for all TS-gain-32 sessions is the arm with the lowest first-position KL_in among mean, exp, last-first. Full DEV-VAL generation for the TS-gain-32 arms and the TS-gain-32 ridge run go into the queue after the pilot; they do not gate it.

A6. An editor session gets the GPU exclusively: no other GPU job runs while a session is active. Pause the queue between jobs, never with SIGSTOP.

A7. Additional metric for every arm, next to the existing ones: out_tokens, saving_out and saving_vs_M0 restricted to problems where both M0 and the arm ended with eos (not truncated). Report the size of that subset.

A8. Report hygiene: refresh section 1 (Status) and the Conclusions lines of section 2, mark the stale duplicate "E4 … Not started" heading with a correction entry (history is kept), and label DEV-VAL numbers in every table so they are never read as TEST.

Unchanged: all rules of section 1, the 10 USD per session cap, the 90 USD stop, the composition of TEST, the criteria of section 7.5, one TEST run per configuration, ALLOW_CLOSED_FORM_FOR_EDITOR = false.

Order after mean_dev_val: last-first, input-only, exp (TS-std-8, DEV-VAL) -> stat-v2 (TS-std-8) -> A5 probes -> ed-glm-2 -> pilot (gated by A1) -> remaining queue (ridge, stat-rand, TS-gain-32 generation runs, M0 TEST).

---

## Amendment v1.3 (2026-11-28, authorised by the user; recorded in REPORT.md §9 as A9–A15). Where v1.3 conflicts with v1.2, v1.3 wins.

A9. Stop the exp_dev_val generation now (terminate cleanly, never SIGSTOP; keep partial outputs, mark the run "stopped_by_user"). For exp keep only the section 7.2 probes on DEV-VAL. The A1 gate no longer requires an exp generation run.

A10. DEV-VAL-fast: from now on, DEV-VAL generation for patched arms runs on the subset of DEV-VAL problems where M0 ended with eos (97 problems). Report M0 on the same subset next to every result and label these numbers "(DEV-VAL-fast)". A full DEV-VAL run happens only on user request.

A11. Queue, in this order, nothing else: (1) stat-v2 on TS-std-8: probes on DEV-VAL, then generation on DEV-VAL-fast; (2) A5 probes on TS-gain-32 (mean, exp, last-first, stat-v2) and the start-state choice; (3) stat-v2 on TS-gain-32: generation on DEV-VAL-fast; (4) ed-glm-2 (GLM-5.4, TS-gain-32, S1, B=10); (5) paid pilot (A12); (6) ridge on TS-std-8 with stat-v2 input rows: fit and probes on SELECT and DEV-VAL only, no generation.

A12. Paid pilot: two sessions only, GPT-6 Astra and Claude Fable 5.2, TS-gain-32, S1, B=25, 10 USD cap each, identical brief, start state from A5. It runs when steps 1–4 are done and ed-glm-2 has made at least one successful probe check and submitted a valid patch; it runs whether or not stat-v2 harms. If ed-glm-2 and one retry both fail to submit, stop and report instead. Compare each submitted patch with stat-v2 on TS-gain-32: first by DEV-VAL probes (KL_in, top1_in, calib_out, emit_recall, emit_fp), then by one DEV-VAL-fast generation run. After the pilot, STOP and report. Do not start E7.

A13. Removed from the plan until the user says otherwise: all TEST runs including M0 TEST, control A0, stat-rand and stat-perm generation, stage E8, sessions R1–R6.

A14. No-GPU task: tools/saving_potential.py — a standalone script for the user's production logs (JSONL of OpenAI-style chat requests/responses with timestamps + a Hugging Face tokenizer name or path): time split (first 80 % select, last 20 % held out), section 5.3 token selection (2–4 old IDs, overlap-aware greedy, separate input and output frequencies), held-out potential saving for input and output tokens at m = 32, 128, 512, 2048 by actual re-tokenisation; one JSON output with aggregates and a top-50 candidate list; a --no-strings flag that prints token IDs and counts only; never write raw log text anywhere; README section; test on a small synthetic file; must not depend on mlx.

A15. Report: refresh Status, summary table and Conclusions after every step of A11; add a "Decision point" section after the pilot with the stat-v2 versus editor comparison and a recommendation on whether E7 is worth its cost.

Unchanged: all rules of section 1, the 10 USD session cap, the 90 USD stop, ALLOW_CLOSED_FORM_FOR_EDITOR = false, GPU exclusivity for editor sessions (A6), the eos-subset metrics (A7).

---

## Amendment v1.4 (2026-11-28, authorised by the user; recorded in REPORT.md §9 as A16–A26). Where v1.4 conflicts with earlier amendments or with sections 1.1, 8.1, 8.3, 8.4, v1.4 wins.

A16. TS-gain-32 is parked (the A5 probe jobs are already stopped by the user; mark them "stopped_by_user"). No further runs or sessions on it. Drop the ridge step.

A17. No-LLM control arm stat-v2-safe on TS-std-8. Compute the section 7.2 input-role probes for stat-v2 on SELECT. Keep only tokens whose first-position top1_in on SELECT is >= 0.95; the others are disabled (output masked, never produced by the tokenizer patch). Freeze the list before any DEV measurement, then run DEV-VAL probes and one DEV-VAL-fast generation.

A18. Editor harness fixes: (a) every tool result carries minutes_left, checks_left, forwards_left; (b) wsp_python wall limit 300 s per call, on timeout interrupt the code, keep the kernel state, return what was printed, report elapsed_s always; (c) time warnings at 50 %, 75 % and 90 %, the 90 % message says "submit now"; (d) auto-submit on time-out or money abort of the last patch that passed a probe check, flagged auto_submitted, with the editor's last message as notes — such a session is a result, reported with the flag; (e) wsp_session_start gets time_limit_min (GLM sessions 120, paid sessions 150); (f) one source of truth for check durations, measured once, used in the tool description, the warnings and the brief; (g) truncate any tool output above 6,000 characters with a notice; (h) preload in the kernel the start-patch rows as arrays, baseline_probe (per-token DEV-EDIT probe metrics of the start patch, free of charge), helpers that return float32 numpy (hidden states by layer, positions of each sequence in SELECT, a one-call patch builder), shown with working examples in describe_namespace().

A19. Guard, loosened. Allowed: type, dir, help, getattr, vars, isinstance, hasattr, reading dunder attributes, class and function definitions, attribute assignment on the editor's own objects, seeded numpy.random, numpy.linalg norm, svd, eigh, qr, det, matrix_rank. Still blocked: autograd, optimisers, lstsq, solve, pinv, inv, sklearn, scipy.optimize, files, network, processes, DEV-VAL and TEST. ALLOW_CLOSED_FORM_FOR_EDITOR stays false.

A20. Patched forward passes in the kernel: fwd_patched(patch, texts, layers=None) runs the model with the editor's candidate rows or body deltas on SELECT texts only and returns hidden states and logits. Budget F = 300 calls per session, at most 64 texts per call, every call logged. DEV-EDIT stays reachable only through wsp_check. In the report label each session "bounded forward search, F used = n" and flag any single wsp_python call that made more than 20 patched forwards as "automated sweep".

A21. Scope S2 for editor sessions: new rows plus optional body edits of at most 0.02 % of the parameters. The probe check returns drift_old and the CONTROL NLL change; a patch that raises CONTROL NLL by more than 0.05 is flagged "side effects".

A22. Editor sessions use TS-std-8 and start from the stat-v2 rows. The brief states: the start state already makes the model emit the new tokens; the known failure is the input role (after some merged tokens the model continues as if only the last sub-token had been read); no DEV-VAL numbers, the editor measures on SELECT and DEV-EDIT; the scoring rule of A23; risk stance (nothing in the sandbox can be damaged, bold hypothesis-driven edits are wanted, an imperfect patch that keeps emission beats a safe patch that suppresses it); workflow (read baseline_probe first, check the first own patch within 20 minutes, iterate with fwd_patched on SELECT, confirm with probe checks, use mini at most twice, submit explicitly); directions to consider as ideas (first layers at the last position of the full sequence vs at the merged token; the recurrent state of the linear-attention layers; norm and direction of the input row separately; whether a small body edit can route the merged token to the sequence's representation); the stat formula for the output row may be described; stat-v2-safe is not mentioned.

A23. Scoring against trivial patches: a patch is a success candidate only if emit_recall on the DEV-VAL probes is >= 0.14 and use_rate in DEV-VAL-fast generation is >= 0.30; otherwise it is reported as "suppressed emission" and compared with stat-v2-safe. The editor may disable individual tokens but must list them and the reason in its notes.

A24. Mini check: 15 DEV-EDIT problems where M0 ended with eos within 1,024 old tokens and whose M0 answer contains at least one of the eight sequences; fix the list once and compute the M0 reference on it.

A25. Order: A17 and A18–A24 in parallel -> rerun the extension self-test and guard tests, adding tests that solvers are still blocked, the forward budget is enforced, the per-call timeout works and auto-submit works -> ed-glm-2 (GLM-5.4, B=10) -> paid pilot: GPT-6 Astra and Claude Fable 5.2, one session each, B=25, 10 USD cap each, identical brief, GPU exclusive, one after the other. Gate: the pilot starts only after ed-glm-2 has made at least two probe checks and submitted explicitly (an auto-submit does not count); if ed-glm-2 and one retry both fail, stop and report. For every submitted patch: DEV-VAL probes, then one DEV-VAL-fast generation. Update preflight.sh to this gate.

A26. After the pilot, STOP and write the "Decision point" section: one table with M0, stat-v2, stat-v2-safe, ed-glm-2, ed-astra, ed-fable on TS-std-8 (pass@1 on DEV-VAL-fast with CI, fixed/broken, use_rate, tokens per answer, KL_in, top1_in, emit_recall, emit_fp, tokens disabled, body values changed, F used, flags, USD), a per-token breakdown for each editor patch, the mechanism each editor claims and whether the measurements support it, and a recommendation. Do not start anything else.

Unchanged: no gradients, optimisers or solver fitting anywhere in the editor kernel; TEST and DEV-VAL hidden from the editor; the 90 USD stop; DEV-VAL-fast (A10); the suspended items of A13.
