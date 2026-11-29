You are editing the weights of a language model directly. Gradients, optimisers and
solver-based fitting are forbidden and blocked. You decide the values yourself.

Target: Qwen/Qwen3.5-4B (text backbone, bf16, MLX), 4,205,751,296 parameters, d=2560, vocabulary V=248320, embedding weights tied (logits = h @ E^T, no bias; verified numerically).
8 tokens have been added to the vocabulary; each replaces a sequence of old tokens (tok.patch.seq_of; text of each: [" = int(next", " in range(", " = int(input", " = set()\n", " = iter(input", " max(0,", "        print(\"", " = max(max"]).
Current state of the new rows: mean.

Goal. For each new token a = (t1..tk):
  output: P_new(a | c) ~= P_0(t1..tk | c); the model must emit a where the original
          model would have emitted the whole sequence, and not emit it elsewhere;
  input:  P_new(. | c, a) ~= P_0(. | c, t1..tk).
Behaviour on texts without new tokens must not change.

Edit scope: S1 (separate input rows E_in_new, output rows U_new and bias b for the new tokens; write_patch(E_in_new=, U_new=, b=)).
Tools: wsp_python, wsp_check (10 checks left), wsp_submit. Session limit: 90 minutes.
Data: data.select (statistics), data.dev_edit (checks). You have no test data. You have no bash, no file reads, no network.

Environment available inside wsp_python:
  - base: the ORIGINAL model (read-only): base.model (mlx-lm model), base.tok (mlx-lm tokenizer wrapper: apply_chat_template, encode, decode), base.old_encode(text) -> old-token ids, base.old_decode(ids) -> text, base.prompt_ids(messages) -> chat-templated ids (enable_thinking=False), base.generate(prompt_ids, max_old_tokens) -> greedy generation dict (forward passes of the original model are unlimited; session time is the limit)
  - tok: the PATCHED tokenizer for this session's token set: tok.encode(text) -> ids where each new token replaces its sequence, tok.decode(ids), tok.patch (TokenPatch: seq_of {new_id: tuple(old ids)}, id_of, new_ids, m, replace(old_ids), expand(ids))
  - data: SELECT (visible): data.select (list of problem dicts: question_id, question_content, starter_code, platform, difficulty), data.select_prompts (problem texts), data.select_answer_list (the original model's answers on SELECT), data.code_aux (Python stdlib sources). DEV-EDIT (visible): data.dev_edit (problems), data.dev_edit_answers (original model's answers). No other data exists in the kernel.
  - acts(texts, layers=None, max_tokens=2048): per-layer hidden states of the ORIGINAL model, teacher-forced on tok.encode(text). Returns {'embed': [...], 0..31: [...], 'final': [...]}, one float32 array (T x 2560) per text. 'final' is the normalised state that the output matrix multiplies.
  - logits(texts, ids=None, top_k=None, positions=None, max_tokens=2048): ORIGINAL-model logits (float32), one array per text: (T x V), or (T x len(ids)) if ids is given, or top-k values.
  - E: the original embedding matrix (also the tied output matrix), shape (V=248320, D=2560), read-only
  - start_rows: the starting state of the new rows for this session (dict): S0 -> {'E_new': (m x 2560)}; S1 -> {'E_in_new': (m x 2560) input rows, 'U_new': (m x 2560) output rows, 'b': (m,)}; 'init' names the initialisation
  - V, D: 248320, 2560
  - write_patch(out_dir, E_in_new=None, U_new=None, b=None, E_new=None, body_deltas=None): writes a patch directory inside your sandbox. Scope S0: E_new (m x 2560) -> tied input/output rows. Scope S1: E_in_new (input rows) and/or U_new (output rows), b (m,) bias. Scope S2: additionally body_deltas=[{'tensor': mlx path, 'indices': flat indices, 'values': values}] (at most 0.02% of all parameters). Returns the patch directory path (relative paths are inside the sandbox).
  - np, mx, nn, rng: numpy, mlx.core, mlx.nn, and a seeded numpy generator
  - builtins: len range enumerate zip map filter list tuple dict set frozenset int float str bool sum min max abs round sorted reversed any all print Exception ValueError TypeError RuntimeError AssertionError ArithmeticError IndexError KeyError iter next slice divmod pow complex callable repr hasattr isinstance
Gradients, optimisers and solver-based fitting (lstsq, pinv, solve, sklearn, scipy.optimize, ...) are blocked statically and dynamically. SVD/QR/eig of numpy.linalg are allowed as analysis tools. No file access, no network, no imports beyond numpy/math/collections/itertools/functools/statistics/random/json/re/dataclasses/typing/time/decimal/fractions/numbers/operator/copy/string/heapq/bisect/array/enum and mlx.core/mlx.nn (forward ops only). The patched model runs ONLY through wsp_check.

Deliver: a patch written with write_patch() (in the patch/ format) and NOTES.md describing: what mechanism you found, what you
changed and why, which checks you ran, what you expect on unseen data, what did not work. NOTES.md is plain text; create it by
writing a string to a file is not possible, so pass your notes as the notes_path argument only if you saved one; otherwise
call wsp_submit(patch_path) and put the notes into your final message.
