# NOTES (editor final message; no notes file was submitted)

Submitted `patch_v3` (S1). No NOTES.md file was possible, so the notes are here.

## Mechanism found
- Verified numerically that `base.model.model(ids)` returns the post-norm final state and `h @ E^T` equals the logits (bf16), so I could evaluate any candidate output row offline on the original model's hidden states.
- **The eight patched sequences almost never occur at token level.** In real code the model writes ` len`(2343)+`(x`(2007), ` print`(1133)+…, ` isinstance`(11074)+…, ` ValueError`(14953)+… . The sequences (2798,7), (1302,7), (284,4696,7), … only arise when the bare word is immediately followed by `(` and then a digit/space/newline (e.g. top-level `print(1)`, `len(1)`). 200 stdlib files contained 3 token-level hits; 6 generated DEV-EDIT answers and 20 SELECT answers contained **zero**. The probe check confirmed: `n_probes = 0` (nothing in DEV-EDIT to teacher-force).
- In every natural context the original model's probability of continuing t1 with `(` (id 7) is ≤ e^-4 (it prefers merged `(`-variants), so P_0(seq|c) is tiny wherever these tokens fire. A calibrated new row (logit = log P_0(seq|c)) can never beat t1 in greedy decoding; emission and calibration are mutually exclusive under S1 (t1's logit cannot be lowered).
- Output/inclusion stats: for `len`(2798), 22/36 natural occurrences are non-call (`` `len` ``, `__len__`, prose); for ` getattr`(29017) prose mentions ("using getattr, and") are common. A b>0 row would corrupt these.

## What I changed and why
- `E_in_new[i] = E[t_k] + 0.5·Σ_{j<k} E[t_j]` — keeps the identity of the final token `(` (which drives the next-token prediction) while encoding the function name. RMSNorm at layer 0 makes mean vs. sum immaterial; the 0.5 weight keeps cos ≈ 0.89 (two-token) / 0.82 (three-token) with `E['(']`.
- `U_new[i] = E[t1]`, `b = −0.8` (two-token: print(, getattr(, ' getattr(', len() or `−1.5` (three-token: isinstance(, ValueError(, hasattr(, TypeError(). The new logit tracks log P_0(t1|c) exactly, shifted to roughly the typical log P(t_k…|c,t1) in the only contexts where the sequence fires (top-level calls), and stays strictly below t1 so greedy output text is identical to the original and prose/`__len__` contexts can never be corrupted. Distributional leak is ≤ e^-0.8·P(t1) in code and ≤ e^-1.5·P(t1) in prose.

## Checks run
- probe on `patch_v1` (prototype-gated rows): `n_probes = 0`, drift_old_KL = 0 → harness had no DEV-EDIT positions; no calib/recall signal obtainable.
- mini on `patch_v2`: crashed inside the harness (`TypeError: object of type 'int' has no len()` at the use_rate computation) – infrastructure error, not the patch.
- Offline checks on the original model: margins over t1 for prose/code contexts; split-half AUC of a prototype "call-context" gate (1.0 within dedented-stdlib data for len, but it failed to transfer to chat-template contexts: margin −1.6 in a code block expecting `len(1)`), which is why the gated design was dropped in favour of the conservative one.

## Expectations on unseen data
- Generation identical to the original (no greedy change), pass@1/syntax unchanged, use_rate ≈ 0, token saving ≈ 0, emit_fp = 0. Where the sequences do occur, log P_new(a|c) ≈ log P_0(t1|c) − 0.8 (≈ P_0(seq|c) in top-level call contexts, an over-estimate elsewhere). Input side: should approximate P_0(·|c,seq) through the `(`-dominant embedding; untested due to the empty probe.

## What did not work
- Calibrated rows with b = median log P(rest) (−5 to −33): kills the token entirely.
- Prototype-gated rows (U = E[t1] + λ·(μ_call − μ_noncall)): separate well within the data they were built from but do not generalise across context distributions; emitted `len(` where the model wanted `__len__`/prose in transfer tests.
- Offline emulation of the patched forward pass (manual layer loop / embedding swap) is blocked by the mask API and the no-monkeypatch guard, so the input rows could not be measured.
