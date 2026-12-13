# NOTES - loop-direction writer edit (S2 body edit)

## Mechanism expected
The residual loop direction u_L (mean loop position minus mean clean position, per residual position) is
written by the late-layer writers (column score |u_L^T W[:,c]| x RMS of channel c on loop positions;
sum_score_L for layers 27-29 = 16.1 of the ~30 total). u_L(L) changes direction between the build-up layers
and the last layers (cos(u_L(29), u_L(<=20)) <= 0.22), so layers 27-29 write a late-stage form of the
direction that the unembedding sees, and they are not read by the DSpark drafter (taps = inputs of layers
2, 9, 17, 21, 27), so edits there leave tau untouched.

## What changed (p2 = submitted; p1 = measured)
Tensors: model.layers.{27,28,29}.{conv|self_attn}.out_proj.weight and model.layers.{27,28,29}.feed_forward.w2.weight.
Columns: the 292 columns with the highest loop column score across these six writers (orchestrator top-64
score where known, else |u_L^T W[:,c]| scaled so each writer's proxy sums to its sum_score_L):
layers.27.self_attn.out_proj 79, layers.27.feed_forward.w2 34, layers.28.conv.out_proj 50,
layers.28.feed_forward.w2 22, layers.29.conv.out_proj 32, layers.29.feed_forward.w2 75 columns
(598,016 values). They cover 3.35 of the 16.1 loop column score of these layers (21%).
Values: p1 (measured): W[:,c] <- W[:,c] - (u_L^T W[:,c]) u_L  (the column no longer writes along u_L).
p2 (submitted, UNMEASURED): W[:,c] <- W[:,c] + (u_L^T W[:,c]) u_L  (component along u_L doubled).
u_L = loop_info['step2']['u_L']['layer.<L>'] of the writer's own layer (verified: the orchestrator column
scores are reproduced only with that choice). Values computed with numpy from weights(name).

## Checks
wsp_check p1 (screen, 48 problems): pass 28 (A0 27), forwards/solve 4,296 (A0 4,467, ratio 0.962),
tau 4.750 (A0 4.754), truncated 12 (12), loop share on loopers 0.419 (A0 0.294), clean half 0.096 (A0 0.054);
loopers pass 8/24 (8), clean 20/24 (19).
=> Removing the late-layer writing along u_L did NOT break loops: loop share rose in both halves while pass
   count and total forwards stayed the same. Only one check was available (checks_left = 0 afterwards).

## Why p2 is submitted
At these writers, moving the final state toward -u_L increased looping. The symmetric step in the other
direction (doubling instead of removing the same component of the same columns; identical magnitude of
weight change) is the first-order extrapolation expected to reduce the loop share. The edit stays in layers
27-29 so tau should stay at 4.75. NOT measured: if the p1 loop-share rise was generic perturbation and not the
direction, p2 behaves like p1 (pass ~28, forwards ~4,300 on the screen subset). Risk: a stronger +u_L
component could make answers terminate earlier and be wrong.

## Expectation on unseen problems
p1-like behaviour: about the A0 pass count (+-2), forwards per solve a few % below A0, higher loop share.
If the sign hypothesis holds: lower loop share, fewer truncated answers, more passes and fewer forwards per
solve. Neither is expected to be a large change; p1-like behaviour would not reach the reference bar.

## What did not work
Removing the loop direction from the top columns of the late writers (p1): no reduction of looping, no
meaningful forward saving. Row-truncated projections and mid-layer writers (20-26) were considered but not run.

