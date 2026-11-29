# NOTES (editor final message; no notes file was submitted)

Submitted **p2** (input rows only; output rows, bias, body untouched; no disabled tokens).

## NOTES

### Mechanism found
1. **The input-role failure is re-created at every layer.** With the merged position's residual stream clamped to the original state entering layer *l*, that layer's output still deviates 10–25 % of the state norm (consistent across contexts, ‖mean d‖/mean‖d‖ = 0.5–0.99), compounding to 75–140 % by layer 31. Structural causes: missing sub‑token keys in the 8 full‑attention layers, missing sub‑token terms in the Gated‑DeltaNet recurrent state, and – notably – the GDN causal `conv1d` (kernel 4) whose **previous‑position tap is 1.0–1.8× larger than the current‑position tap**, so the merged position's q/k/v are dominated by the context token before it rather than by the preceding sub‑token.
2. **Clamp experiment:** forcing h_l = original at the merged position at *all* layers makes the next 8 predictions essentially perfect (KL≈0), while fixing any *single* layer changes nothing → the continuation reads the merged position's K/V across many layers (threshold decisions, e.g. `)` vs `))` after `' = int(next' + '(iterator'`).
3. **A single embedding cannot undo the per‑layer deviations:** additive mean‑deviation corrections are rotated by the stack (a random embedding perturbation reaches layer 31 with gain 30–80× and cos≈0.02 to the perturbation). What the row *can* do is feed the sub‑token information into the GDN conv/state at layers 0–2 via a **weighted sum of sub‑token embeddings**; weights chosen per token by a SELECT teacher‑forced scan (KL at the merged position and next 8 positions vs. the original model on the full sequence).

### Changes (E_in_new only)
| token | new input row |
|---|---|
| `' = int(next'` | `E[(next]` (unchanged) |
| `' in range('` | `E[(] + 1.5·E[ range] + 0.5·E[ in]` |
| `' = int(input'` | `E[(input] + 0.33·E[ int] + 0.33·E[ =]` |
| `' = set()\n'` | `E[\n] + E[()] + 0.6·E[ set]` |
| `' = iter(input'` | `E[(input]` (unchanged – `E[(input]+E[ iter]` was better on SELECT but worse on DEV‑EDIT, reverted) |
| `' max(0,'` | `E[,] + 0.6·E[0] + 0.6·E[(]` |
| `'        print("'` | `E[(\"] + 0.6·E[ print]` |
| `' = max(max'` | `E[(max]` (unchanged) |

### Checks (probe, DEV‑EDIT)
- start: KL_in_first **0.711**, KL_in_next8 **0.383**, top1 0.829/0.886, emit_recall 0.376, emit_fp 0.00033
- p1: 0.595 / 0.335 / 0.872/0.901 / recall 0.313 / fp 0.00025; control NLL +0.0045, no side effects (`' = iter(input'` KL_first 0.14→1.21 → reverted)
- **p2 (submitted): KL_in_first 0.478, KL_in_next8 0.326, top1_in_first 0.887, top1_next8 0.904, emit_recall 0.313, emit_fp 0.00025, drift_old 0.0078, control NLL +0.0045, no side effects.**
  Per token (start→p2): `' in range('` 1.31/0.41 → 0.39/0.11 (recall 1.0→0.94); `' = set()\n'` 4.47→4.05; `' max(0,'` 2.24→1.87; `'        print("'` 1.18→0.86; `' = int(input'` 0.22→0.25.
- p3 (p2 + bias +0.06/+0.12): identical → not submitted. mini: failed twice with an infrastructure error (stock evaluator / sandbox‑exec) → no generation numbers.

### Expectations on unseen data
Emission stays carried by `' in range('` and `' = iter(input'` (recall 0.94–0.96), so use_rate should be near the start state; input‑role KL ~30 % (first) / ~15 % (next 8) lower, with continuations after loop headers much closer to the original. Still broken: `' = set()\n'` (model still gives mass to `'</think>'`/```` ``` ```` after the merged newline, KL_first≈4), `' = int(next'` loses paren depth; near‑zero‑recall tokens remain rare.

### Did not work
Additive mean‑deviation corrections (x0+d̄_l); full sums of sub‑token embeddings (KL_first 2–20 nats); conv‑tap‑weighted sums [1,1.56,0.51,0.2]; output recalibration with the reference formula (27–88 % false positives on `' ='`‑positions); LDA output directions (overfit, 3–9 % held‑out FP); small bias tweaks (no DEV‑EDIT effect).
