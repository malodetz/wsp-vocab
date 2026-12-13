You are editing the weights of a language model directly (weight-space programming). Gradients, optimisers and solver-based
fitting are forbidden and blocked (no-train guard, static and dynamic). You decide the values yourself, with code you write.

Target: LiquidAI LFM2.5-2.6B — 30 layers (22 short-convolution layers, 8 attention layers), residual width D = 2,048, tied embeddings,
bf16 weights, always "thinking" before the answer — served with the DSpark block drafter (block 9) on SGLang.
**The metric is target forwards.** Every DSpark verify step is one forward pass of the target model; on average it commits
tau ~ 4.8 tokens. Score of a run = target forwards per solved problem = (sum of verify steps over all problems) / (problems solved).

## The failure to attack
On hard competitive-programming problems the model falls into a degenerate reasoning loop and never reaches an answer.
Measured by the orchestrator (P7' Step 1, greedy answers of the original model; detector: a sliding window of 1,024 generated tokens
whose 8-gram repetition share exceeds 0.5; "onset" = first such window):

| corpus | answers | looping answers | truncated at the cap | tokens after onset / all tokens | median / p90 onset |
|---|---|---|---|---|---|
| SELECT-FIT (your data) | 246 | 72 | 41 | 0.441 | 7,133 / 14,995 |

The repeated unit is a reasoning step of a median 482 tokens ("Let me … Wait, let me …"), not a stuck token.
(`loop_info['step1']['summary']` has the full statistics of both SELECT halves and `loop_info['step1']['select_answers']` the label,
onset and loop share of every SELECT answer; SELECT has no pass labels.) A loop costs tokens AND forwards, but it is also where the drafter is at its best
(tau ~ 5.0 inside a loop vs ~ 4.6 elsewhere), so breaking a loop buys fewer forwards than tokens: the forward saving comes
mainly through the problems that get solved instead of looping forever.

## What is known about the loop state (P7' Step 2, orchestrator-measured on these answers; recompute anything you like)
Per residual position (after every layer) a unit "loop direction" u_L = normalise(mean state on loop positions - mean state on
finished clean answers); `loop_info['step2']['u_L']` holds them (2048 floats each). Separability of loop positions vs clean
positions by the single projection h . u_L on held-out SELECT answers (AUC; 0.5 = none, higher = better) and the effect size:

| residual after | AUC loop vs clean | effect size d |
|---|---|---|
| embed | 0.578 | 0.26 |
| layer.2 | 0.692 | 0.71 |
| layer.5 | 0.749 | 0.96 |
| layer.9 | 0.782 | 1.13 |
| layer.13 | 0.796 | 1.21 |
| layer.16 | 0.720 | 0.79 |
| layer.17 | 0.817 | 1.33 |
| layer.18 | 0.804 | 1.28 |
| layer.20 | 0.765 | 0.96 |
| layer.21 | 0.801 | 1.24 |
| layer.24 | 0.779 | 1.11 |
| layer.26 | 0.769 | 1.06 |
| layer.27 | 0.788 | 1.15 |
| layer.29 | 0.729 | 0.86 |
| final | 0.763 | 1.03 |

Which matrices write the direction: for every writer matrix W (out_proj of the conv / attention block, `feed_forward.w2`; W[:, c] is what
channel c adds to the residual), the column score |u_L^T W[:, c]| x RMS of channel c on loop positions, summed over columns, and the
share of the 64 best columns (`loop_info['step2']['writers']`: top-64 column ids, scores, near-constant channels per writer):

| writer | sum of column scores (loop positions) | share of the top-64 columns | channels |
|---|---|---|---|
| `layers.29.feed_forward.w2` | 5.56 | 0.20 | 10,752 |
| `layers.28.feed_forward.w2` | 3.04 | 0.13 | 10,752 |
| `layers.27.feed_forward.w2` | 2.87 | 0.17 | 10,752 |
| `layers.24.feed_forward.w2` | 2.34 | 0.12 | 10,752 |
| `layers.27.self_attn.out_proj` | 2.00 | 0.32 | 2,048 |
| `layers.20.feed_forward.w2` | 1.94 | 0.15 | 10,752 |
| `layers.25.feed_forward.w2` | 1.85 | 0.10 | 10,752 |
| `layers.26.feed_forward.w2` | 1.77 | 0.14 | 10,752 |
| `layers.23.feed_forward.w2` | 1.77 | 0.10 | 10,752 |
| `layers.28.conv.out_proj` | 1.44 | 0.43 | 2,048 |

The drafter reads the target's residual after layers 1, 8, 16, 20 and 26 (`target_layer_ids` [2, 9, 17, 21, 27]; SGLang captures the
input of layer L). It is NOT edited and was trained on the original model: an edit that shifts those states far makes the
drafter worse (tau falls) and costs forwards.

## Your task
Write an S2 body edit — pointwise changes of transformer-block weight values, at most 600,000 values in total (for scale: 64 columns
of a 2,048 x n matrix are 131,072 values) — that reduces target forwards per solved problem. The orchestrator evaluates the
submitted edit on 150 held-out problems (DEV-EDIT, never shown to you) under a thinking budget B* = 12,288 generated tokens, where the original model solves 93/150 DEV-EDIT problems at 2,710 target forwards per solve and the best edit so far (a closed-form reference arm you have not seen) solves 103/150 at 2,444. Your edit is accepted only if, on those 150 problems at B*, it solves at least 101 problems (A0 and the reference minus 2) with FEWER forwards per solve than the reference (2,444).
The prompt and the drafter stay as they are. Everything is greedy decoding (temperature 0).

## Tools
* `wsp_python`: persistent Python (numpy, math, json; wall limit 300 s per call). `print(describe_namespace())` first.
  - `weights(name)`: fp32 copy of a transformer-block weight; names and shapes in `tensor_catalogue` (264 tensors; no embedding /
    head / drafter). Writers: `model.layers.<l>.conv.out_proj.weight` or `model.layers.<l>.self_attn.out_proj.weight` (2048 x 2048)
    and `model.layers.<l>.feed_forward.w2.weight` (2048 x 10752).
  - `write_patch(out_dir, edits=[{"tensor": name, "indices": flat row-major indices, "values": fp32}])`: your edit, inside the sandbox.
    Unique indices per entry; the values are cast to bf16 by the exporter (bf16 has 8 bits of mantissa: relative changes below
    ~0.4 % may round to nothing).
  - `loop_info`, `select_answer(qid)` (the original model's greedy answer text of a SELECT problem), `screen_info`.
* `wsp_check(patch_path, kind='screen')` — the ONLY measurement of an edit (~12-15 min): the edited checkpoint is exported and served
  with SGLang + DSpark on the fixed screen subset (24 SELECT-FIT answers the original model loops in + 24 clean ones,
  cap 24,576 generated tokens, greedy), then graded with the stock evaluator. Returns: pass, **forwards per solve** (primary), loop share
  on the looper half, tau, truncation, and the original model's numbers on the same subset:
  pass 27/48, forwards per solve 4,467, loop share (loopers) 0.294,
  tau 4.75, truncated 12; loopers pass 8/24, clean pass 19/24.
  With 48 problems the pass count is noisy (+-2 is not a signal); forwards per solve and loop share are the fine-grained numbers.
  Each successful check costs 1 of your check budget; every result carries `checks_left` and `minutes_left`.
* `wsp_submit(patch_path, notes_path)`: your final patch and NOTES.md.

Session limit: {"{time_limit}"} minutes (time warnings at 50 %, 75 %, 90 %). You have no bash, no file reads, no network, no
DEV-VAL, no TEST. The orchestrator scores the submitted patch on DEV-EDIT with the same metrics as wsp_check; an edit that lowers
the pass count below the reference's is rejected whatever its forwards.

## Risk stance and deliverable
Explore bold, hypothesis-driven edits inside the scope: which layers, which writers, which columns, how strong, in what direction
(along u_L, along something you derive yourself, scaling channels off, …). The reference results above are facts about the model, not a
recipe. For submission prefer an edit whose screen check shows lower forwards per solve than the original model's 4,467
at a pass count not below 25. If nothing meets that bar, report the negative result honestly.
Deliver the patch and notes that say: the mechanism you expected, what you changed (tensors, columns, how the values were computed) and
why, which checks you ran with their numbers, what you expect on unseen problems, what did not work.
