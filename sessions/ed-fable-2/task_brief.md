You are editing the weights of a language model directly (weight-space programming). Gradients, optimisers and
solver-based fitting are forbidden and blocked (no-train guard, static and dynamic). You decide the values yourself.

Target: Qwen/Qwen3.5-4B (text backbone, bf16, MLX), 4,205,751,296 parameters, d=2560, vocabulary V=248320, embedding weights tied (logits = h @ E^T, no bias; verified numerically).
8 tokens have been added to the vocabulary (new IDs V..V+7); each replaces a sequence of old tokens
(tok.patch.seq_of; text of each: [" = int(next", " in range(", " = int(input", " = set()\n", " = iter(input", " max(0,", "        print(\"", " = max(max"]). The tokenizer emits them left-to-right, longest match.
Current state of the new rows: stat-v2 (S1: output row alpha*(mu+ - mu-) + E0[t1], input row E0[t_k]). THE START STATE ALREADY MAKES THE MODEL EMIT THE NEW TOKENS (its output rows are
calibrated on the model's own code). The KNOWN FAILURE is the input role: after some merged tokens the model continues
as if only the last sub-token had been read (e.g. after ' in range(' it writes the arguments of a bare '('), so answers
derail. Your job is the input role: make the model read a merged token as if it had read the whole sequence, while
keeping the output rows emitting.

Goal. For each new token a = (t1..tk):
  output: P_new(a | c) ~= P_0(t1..tk | c): emit a where the original model would have written the whole sequence, not elsewhere;
  input:  P_new(. | c, a) ~= P_0(. | c, t1..tk): the hidden state right after the merged token should behave like the state
          after the full sequence, at every layer that matters for the continuation.
Behaviour on texts without new tokens must not change (a patch that raises the CONTROL perplexity by more than 0.05 is
flagged "side effects" by the probe check).

Edit scope: S2 (S1: new input rows E_in_new, output rows U_new, bias b; plus optional pointwise edits of the model body, at most 0.02% of all parameters, via body_deltas; the probe check reports drift_old and the CONTROL NLL change).
You may disable individual tokens (write_patch(..., disabled=[ids]); disabled tokens are masked on output and never produced by the
tokenizer); if you do, list them and the reason in your notes.

Tools: wsp_python (wall limit 300 s per call; preloaded base, tok, data, start_rows, baseline_probe, hidden_states/acts, logits,
seq_positions, get_text, fwd_patched, write_patch, E, np, mx, nn — run print(describe_namespace()) first for working examples),
wsp_check (25 checks: probe ~5 min, mini ~4.8 min), wsp_submit.
fwd_patched(patch, texts): patched forward passes on SELECT texts only, 300 calls per session, at most 64 texts per call.
Session limit: 150 minutes (time warnings at 50%, 75%, 90%). Every tool result carries minutes_left, checks_left, forwards_left.

Data: data.select (352 problems, data.select_prompts, data.select_answer_list = the original model's answers, data.code_aux = stdlib
sources), data.dev_edit (150 problems + the original model's answers, used by the checks). You have no test data, no DEV-VAL data,
no bash, no file reads, no network. Measure on SELECT and DEV-EDIT only.

Scoring rule (explicit). A patch counts as a success candidate only if emit_recall on the DEV-VAL probes is >= 0.14 AND the
use_rate of the new tokens in DEV-VAL generation is >= 0.30. A patch below that is reported as "suppressed emission" and compared
with the no-LLM safe baseline. A patch that emits nothing is a non-result. So: keep the tokens being emitted.

Risk stance: nothing in the sandbox can be damaged. Bold, hypothesis-driven edits are wanted. An imperfect patch that keeps
emission beats a safe patch that suppresses it. Say in your notes what mechanism you expected, what you measured, and what failed.

Workflow: read baseline_probe first (per-token DEV-EDIT probe metrics of the start state, free of charge); write and check your
first own patch within 20 minutes; iterate with fwd_patched on SELECT texts (compare hidden states after the merged token with
the states after the full sequence); confirm with probe checks; use mini at most twice; submit explicitly with wsp_submit
(patch_path, notes_path or notes in your final message). Disabled tokens and their reasons go into the notes.

Directions to consider (ideas, not prescriptions): what the first layers compute at the last position of the full sequence versus
at the merged token; the recurrent state of the linear-attention layers (24 of 32 layers are Gated Delta Net linear attention,
8 are full attention); the norm and the direction of the input row separately; whether a small body edit can route the merged token
to the sequence's representation. For the output row, a reference formula that works is: u_a = alpha * (mu+ - mu-) + E0[t1],
where mu+ is the mean final hidden state at SELECT positions where the original model greedily continues with the whole
sequence, mu- the mean at positions where the greedy next token is t1 but the sequence is not continued, and alpha is set so that
the mean logit of a on the positives equals that of t1 plus 1 (alpha = 1 / mean_pos[h . (mu+ - mu-)]).

Findings of a previous session, UNVERIFIED (its claims, not your measurements — check them yourself):
- It reported that the input-role failure is re-created at every layer (a 10-25 % deviation of the merged position's state per
  layer, compounding to 75-140 % by layer 31) and, from a clamp experiment, that forcing the merged position's residual state to
  the original at ALL layers makes the next predictions near-perfect while fixing any single layer changes nothing — so the
  continuation reads the merged position's K/V across many layers. It attributed the deviation to missing sub-token keys in the
  8 full-attention layers, missing sub-token terms in the Gated-DeltaNet recurrent state, and the GDN causal conv1d (kernel 4) whose
  previous-position tap is larger than the current-position tap.
- It reported that a single embedding row cannot undo per-layer deviations (additive corrections are rotated by the stack, gain 30-80x),
  and that what a row CAN do is feed sub-token information into the GDN conv/state of layers 0-2 through a weighted sum of the
  sub-token embeddings, with per-token weights chosen by a teacher-forced scan on SELECT.
- What it reported as NOT working: additive mean-deviation corrections; plain sums of sub-token embeddings (KL_first 2-20 nats);
  conv-tap-weighted sums; output recalibration with the reference formula (27-88 % false positives at ' =' positions); LDA output
  directions (overfit); small bias tweaks (no effect on DEV-EDIT).
- It tried input-row-only edits (output rows, bias and body untouched, no tokens disabled). Scope S2 body edits and disabling individual
  tokens are open options.

Environment available inside wsp_python:
  - base: the ORIGINAL model (read-only): base.model (mlx-lm model), base.tok (mlx-lm tokenizer wrapper), base.old_encode(text) -> old-token ids, base.old_decode(ids) -> text, base.prompt_ids(messages) -> chat-templated ids (enable_thinking=False), base.generate(prompt_ids, max_old_tokens) -> greedy generation dict (forward passes of the original model are unlimited; session time is the limit)
  - tok: the PATCHED tokenizer for this session's token set: tok.encode(text) -> ids where each new token replaces its sequence (disabled tokens are never produced), tok.decode(ids), tok.patch (TokenPatch: seq_of {new_id: tuple(old ids)}, id_of, new_ids, m, replace(old_ids), expand(ids), disabled)
  - data: SELECT (visible): data.select (list of problem dicts), data.select_prompts (problem texts), data.select_answer_list (the original model's answers on SELECT), data.code_aux (Python stdlib sources). DEV-EDIT (visible): data.dev_edit (problems), data.dev_edit_answers (original model's answers). No other data exists in the kernel.
  - start_rows: the starting state of the new rows for this session: {'init': label, 'E_in_new': (m x 2560) float32, 'U_new': (m x 2560) float32, 'b': (m,) float32} (S0 start: 'E_new' instead)
  - baseline_probe: dict: per-token DEV-EDIT probe metrics of the START patch (free of charge): keys 'tokens' {new_id: {text, n_probes, calib_out, emit_recall, KL_in_first, KL_in_next8, top1_in_first}}, 'overall' {...}, 'drift_old'
  - acts(texts, layers=None, max_tokens=2048) / hidden_states(...): per-layer hidden states of the ORIGINAL model, teacher-forced on tok.encode(text) (float32 numpy, one (T x 2560) array per text): {'embed': [...], 0..31: [...], 'final': [...]}; 'final' is the normalised state the output matrix multiplies
  - logits(texts, ids=None, top_k=None, positions=None, max_tokens=2048): ORIGINAL-model logits (float32 numpy), one array per text: (T x V), or (T x len(ids)), or top-k values
  - fwd_patched(patch, texts, layers=None, positions=None): A20: forward passes of the PATCHED model (your candidate rows / body deltas) on SELECT texts ONLY. patch = a patch directory written with write_patch() or a dict {'E_in_new':..., 'U_new':..., 'b':..., 'body_deltas':..., 'disabled': [...]} (any subset; missing pieces come from the start rows). texts: 1..64 strings that must be (slices of) SELECT texts. Returns {'hidden': {layer: [float32 (T x 2560) per text]}, 'logits': [float32 (n_pos x V+m) per text]} with logits at the last position of each text unless positions=[...] (negative indices allowed). Budget: 300 calls per session; every call is logged. Example: r = fwd_patched('p1', data.select_answer_list[:8], layers=[0, 31]); print([x.shape for x in r['hidden'][31]]); print(r['logits'][0][0, -8:])
  - seq_positions(new_id=None, limit=2000): positions where the new tokens' sequences occur (token level) in SELECT texts: {new_id: [[kind, doc_index, char_start, char_end], ...]} with kind in {'prompt', 'answer', 'aux'}; use get_text(kind, doc_index) to fetch the text. Example: P = seq_positions(); t = get_text(*P[248321][0][:2]); print(t[P[248321][0][2]:P[248321][0][3]])
  - get_text(kind, doc_index): SELECT text by kind ('prompt' = data.select_prompts, 'answer' = data.select_answer_list, 'aux' = data.code_aux)
  - E: the original embedding matrix (also the tied output matrix), shape (V=248320, D=2560), read-only
  - V, D: 248320, 2560
  - write_patch(out_dir, E_in_new=None, U_new=None, b=None, E_new=None, body_deltas=None, disabled=None): one-call patch builder: writes a patch directory inside your sandbox. S1: E_in_new (m x 2560) input rows and/or U_new output rows, b (m,) bias; S2 additionally body_deltas=[{'tensor': mlx path, 'indices': flat indices, 'values': values}] (<= 0.02% of all parameters); disabled=[new_ids] turns tokens off (masked on output, never produced). Missing pieces default to the start rows. Returns the patch directory path. Example: p = write_patch('p1', E_in_new=start_rows['E_in_new'] + delta, b=start_rows['b'] - 1.0)
  - check_durations: measured durations of the checks (one source of truth): {'probe_min': ..., 'mini_min': ...}
  - np, mx, nn, rng: numpy, mlx.core, mlx.nn, and a seeded numpy generator (np.random.default_rng(seed) is allowed)
  - builtins: len range enumerate zip map filter list tuple dict set frozenset int float str bool sum min max abs round sorted reversed any all print Exception ValueError TypeError RuntimeError AssertionError ArithmeticError IndexError KeyError iter next slice divmod pow complex callable repr hasattr isinstance type dir help getattr vars object super classmethod staticmethod property issubclass id hash format
Blocked (statically and dynamically): autograd, optimisers, lstsq/solve/pinv/inv, sklearn, scipy.optimize, files, network, processes. Allowed: SVD/QR/eigh/det/matrix_rank/norm of numpy.linalg, classes and functions, attribute assignment on your own objects, seeded numpy.random. The patched model runs on DEV-EDIT ONLY through wsp_check; patched forward passes on SELECT through fwd_patched (budgeted).

Deliver: a patch written with write_patch() and notes (NOTES.md is not writable; put the notes in your final message or pass a
notes_path if you saved one): what mechanism you expected, what you changed and why, which checks you ran (report the numbers),
what you expect on unseen data, what did not work, which tokens you disabled and why.


Harness notes:
Memory limits of the sandbox (harness): every tool result carries rss_gb, the process memory of the kernel. wsp_python warns above 28 GB and refuses to start new calls above 34 GB (the watchdog aborts the whole session at 38 GB); cleanup-only calls such as `del x` and `free_memory()` are always allowed. free_memory() releases the MLX cache and collects garbage. The hidden-state helpers return float32 copies of only the layers and positions you request, so request what you need, avoid float32 copies of the whole embedding matrix, and delete large arrays you no longer use. A previous paid session was lost to the 30 GB limit of an earlier watchdog setting while it held about 10 GB of its own numpy arrays.
