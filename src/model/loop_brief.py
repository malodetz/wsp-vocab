"""P8' Step 4 (D57 of REPORT §19): the task brief of an S2 loop-edit editor session, generated from measured artefacts only
(SPEC §8.5: substitute only verified values; no held-out data, no DEV-VAL numbers, no orchestrator recipe).

  python src/model/loop_brief.py --out runs/p8/editor/brief.md [--b-star B]

Sources: runs/p7/step1_loops.json (Step 1 loop statistics), runs/p7/dirs/directions.json + collect.json (Step 2 directions and
writer scores), runs/p8/editor_screen.json + editor_screen_ref.json (the check and its reference), runs/p8/frontier_dev_edit.json
and runs/p8/step1_select.json (B*, the E* point the editor has to beat on DEV-EDIT). The E1 projection recipe (u, beta, the
column rule) is NOT disclosed: ALLOW_CLOSED_FORM_FOR_EDITOR=false and the editor must invent its own edit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def build(b_star: int | None = None) -> str:
    s1 = json.loads((ROOT / "runs/p7/step1_loops.json").read_text())
    dirs = json.loads((ROOT / "runs/p7/dirs/directions.json").read_text())
    ref = json.loads((ROOT / "runs/p8/editor_screen_ref.json").read_text())
    sub = json.loads((ROOT / "runs/p8/editor_screen.json").read_text())
    fe = json.loads((ROOT / "runs/p8/frontier_dev_edit.json").read_text()) if (ROOT / "runs/p8/frontier_dev_edit.json").exists() else {}
    sel = json.loads((ROOT / "runs/p8/step1_select.json").read_text()) if (ROOT / "runs/p8/step1_select.json").exists() else {}
    fs = s1["SELECT-FIT"]["summary"]
    layers = dirs["layers"]; names = [r["layer"] for r in layers]
    auc = {r["layer"]: r.get("auc_L_H") for r in layers}
    best = sorted([l for l in auc if auc[l] is not None], key=lambda l: -auc[l])[:6]
    wrows = sorted(dirs["writers"], key=lambda w: -w["sum_score_L"])[:10]
    b = b_star
    e_star = sel.get("E_star", "E1_b1_top64")
    ept = (fe.get("points", {}).get("E*", {}) or {}).get(str(b)) if b else None
    apt = (fe.get("points", {}).get("A0", {}) or {}).get(str(b)) if b else None
    final = ""
    if ept and apt:
        final = (f"under a thinking budget B* = {b:,} generated tokens, where the original model solves {apt['pass']}/150 DEV-EDIT problems at {apt['forwards_per_solve']:,.0f} target forwards per solve "
                 f"and the best edit so far (a closed-form reference arm you have not seen) solves {ept['pass']}/150 at {ept['forwards_per_solve']:,.0f}. Your edit is accepted only if, on those 150 problems at B*, "
                 f"it solves at least {max(apt['pass'] - 2, ept['pass'] - 2)} problems (A0 and the reference minus 2) with FEWER forwards per solve than the reference ({ept['forwards_per_solve']:,.0f}).")
    elif b:
        final = f"under a thinking budget B* = {b:,} generated tokens (pass >= the original model's - 2 problems, fewer forwards per solve than the reference edit)."
    rows_w = "\n".join(f"| `{w['name']}` | {w['sum_score_L']:.2f} | {w['top64_share_L']:.2f} | {w['n_chan']:,} |" for w in wrows)
    rows_l = "\n".join(f"| {l} | {fmt(auc.get(l))} | {fmt(next((r.get('d_L_H') for r in layers if r['layer'] == l), None), 2)} |" for l in names if l in ("embed", "layer.2", "layer.5", "layer.9", "layer.13", "layer.16", "layer.17", "layer.18", "layer.20", "layer.21", "layer.24", "layer.26", "layer.27", "layer.29", "final"))
    return f"""You are editing the weights of a language model directly (weight-space programming). Gradients, optimisers and solver-based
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
| SELECT-FIT (your data) | {fs['n']} | {fs['n_loop']} | {fs['truncated']} | {fmt(fs['loop_token_share'], 3)} | {fs['onset_median']:,.0f} / {fs['onset_p90']:,.0f} |

The repeated unit is a reasoning step of a median {fs['period_median']:,.0f} tokens ("Let me … Wait, let me …"), not a stuck token.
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
{rows_l}

Which matrices write the direction: for every writer matrix W (out_proj of the conv / attention block, `feed_forward.w2`; W[:, c] is what
channel c adds to the residual), the column score |u_L^T W[:, c]| x RMS of channel c on loop positions, summed over columns, and the
share of the 64 best columns (`loop_info['step2']['writers']`: top-64 column ids, scores, near-constant channels per writer):

| writer | sum of column scores (loop positions) | share of the top-64 columns | channels |
|---|---|---|---|
{rows_w}

The drafter reads the target's residual after layers 1, 8, 16, 20 and 26 (`target_layer_ids` [2, 9, 17, 21, 27]; SGLang captures the
input of layer L). It is NOT edited and was trained on the original model: an edit that shifts those states far makes the
drafter worse (tau falls) and costs forwards.

## Your task
Write an S2 body edit — pointwise changes of transformer-block weight values, at most 600,000 values in total (for scale: 64 columns
of a 2,048 x n matrix are 131,072 values) — that reduces target forwards per solved problem. The orchestrator evaluates the
submitted edit on 150 held-out problems (DEV-EDIT, never shown to you) {final}
The prompt and the drafter stay as they are. Everything is greedy decoding (temperature 0).

## Tools
* `wsp_python`: persistent Python (numpy, math, json; wall limit 300 s per call). `print(describe_namespace())` first.
  - `weights(name)`: fp32 copy of a transformer-block weight; names and shapes in `tensor_catalogue` (264 tensors; no embedding /
    head / drafter). Writers: `model.layers.<l>.conv.out_proj.weight` or `model.layers.<l>.self_attn.out_proj.weight` (2048 x 2048)
    and `model.layers.<l>.feed_forward.w2.weight` (2048 x 10752).
  - `write_patch(out_dir, edits=[{{"tensor": name, "indices": flat row-major indices, "values": fp32}}])`: your edit, inside the sandbox.
    Unique indices per entry; the values are cast to bf16 by the exporter (bf16 has 8 bits of mantissa: relative changes below
    ~0.4 % may round to nothing).
  - `loop_info`, `select_answer(qid)` (the original model's greedy answer text of a SELECT problem), `screen_info`.
* `wsp_check(patch_path, kind='screen')` — the ONLY measurement of an edit (~12-15 min): the edited checkpoint is exported and served
  with SGLang + DSpark on the fixed screen subset ({len(sub['loopers'])} SELECT-FIT answers the original model loops in + {len(sub['nonloopers'])} clean ones,
  cap 24,576 generated tokens, greedy), then graded with the stock evaluator. Returns: pass, **forwards per solve** (primary), loop share
  on the looper half, tau, truncation, and the original model's numbers on the same subset:
  pass {ref['pass']}/{ref['n']}, forwards per solve {ref['forwards_per_solve']:,.0f}, loop share (loopers) {fmt(ref['loop_share_loopers'])},
  tau {fmt(ref['tau_mean'], 2)}, truncated {ref['truncated']}; loopers pass {ref['loopers']['pass']}/{ref['loopers']['n']}, clean pass {ref['nonloopers']['pass']}/{ref['nonloopers']['n']}.
  With 48 problems the pass count is noisy (+-2 is not a signal); forwards per solve and loop share are the fine-grained numbers.
  Each successful check costs 1 of your check budget; every result carries `checks_left` and `minutes_left`.
* `wsp_submit(patch_path, notes_path)`: your final patch and NOTES.md.

Session limit: {{"{{time_limit}}"}} minutes (time warnings at 50 %, 75 %, 90 %). You have no bash, no file reads, no network, no
DEV-VAL, no TEST. The orchestrator scores the submitted patch on DEV-EDIT with the same metrics as wsp_check; an edit that lowers
the pass count below the reference's is rejected whatever its forwards.

## Risk stance and deliverable
Explore bold, hypothesis-driven edits inside the scope: which layers, which writers, which columns, how strong, in what direction
(along u_L, along something you derive yourself, scaling channels off, …). The reference results above are facts about the model, not a
recipe. For submission prefer an edit whose screen check shows lower forwards per solve than the original model's {ref['forwards_per_solve']:,.0f}
at a pass count not below {ref['pass'] - 2}. If nothing meets that bar, report the negative result honestly.
Deliver the patch and notes that say: the mechanism you expected, what you changed (tensors, columns, how the values were computed) and
why, which checks you ran with their numbers, what you expect on unseen problems, what did not work.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/p8/editor/brief.md")
    ap.add_argument("--b-star", type=int, default=None)
    ap.add_argument("--time-limit", type=int, default=120)
    a = ap.parse_args()
    b = a.b_star
    if b is None and (ROOT / "runs/p8/frontier_dev_edit.json").exists():
        fe = json.loads((ROOT / "runs/p8/frontier_dev_edit.json").read_text())
        oks = [x["B"] for x in fe["d52"]["a"] if x["ok"]]
        E = fe["points"].get("E*", {}); A = fe["points"].get("A0", {})
        # D57 clarification (ii): B* when D52 fails = lowest forwards per solve among E*+B with pass >= A0+B - 2; else highest E*+B pass
        cand = [(E[k]["forwards_per_solve"], k) for k in E if k != "None" and E[k]["forwards_per_solve"] and k in A and E[k]["pass"] >= A[k]["pass"] - 2]
        # D58: among the budgets satisfying D52 (a), the one with the largest DEV-EDIT pass margin E*+B - A0+B (ties -> the smaller)
        b = min([x for x in fe["d52"]["a"] if x["ok"]], key=lambda x: (-(x["pass_E"] - x["pass_A0"]), x["B"]))["B"] if oks else (min(cand)[1] if cand else max((E[k]["pass"], k) for k in E if k != "None")[1])
        b = int(b)
    text = build(b).replace("{{time_limit}}", str(a.time_limit))
    p = ROOT / a.out; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    print(json.dumps({"out": str(p), "chars": len(text), "b_star": b}))


if __name__ == "__main__":
    main()
