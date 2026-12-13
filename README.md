# wsp-vocab — vocabulary editing by weight-space programming (no fine-tuning)

Can a language model learn new, longer tokens (e.g. ` for i in range(`) **without any training** — only by writing
weight values directly, by formula or by an LLM "editor" agent — and does that reduce the number of forward passes
needed to write the same code?

- **v1** (Qwen3.5-4B, MLX on a MacBook, LiveCodeBench v6): the output role of a merged token is easy (formula rows make
  the model emit it in the right places); the input role is not (after reading a merged token the model continues as if
  it had read only the last sub-token, and answers derail). Best training-free arm: −6.2 pp pass@1 for a 0.1 % token
  saving; LLM editors (GLM-5.4, GPT-6 Astra, Claude Fable 5.2) did not beat it. Full report: [`docs/v1/REPORT_v1.md`](docs/v1/REPORT_v1.md).
- **v2** ([`SPEC.md`](SPEC.md)): move to a CUDA box (WSL2, 12 GB GPU), measure **target forwards (NFE) with speculative
  decoding on** instead of token counts, keep the vocabulary size fixed by **replacing** padding / placeholder /
  under-trained rows, build token statistics on **sampled** outputs, compare against mandatory non-weight baselines
  (concise prompt, n-gram drafting, native MTP), and rehearse drafter adaptation on Qwen3-4B + DSpark / EAGLE-3 before
  any DeepSeek-V4 transfer.

## Results (v2 on testbed T3, 2026-12)

T3 = `LiquidAI/LFM2.5-2.6B` (always "thinks") + the DSpark block drafter on SGLang, LiveCodeBench v6, greedy decoding. The metric is
**target forwards per solved problem** (DSpark verify steps / passes; lower is better). Held-out discipline: DEV-EDIT (150) for
decisions, DEV-VAL (151) seen once per frozen arm, TEST never. Rules are pre-registered in `REPORT.md` §14–§19; all numbers below are `[measured]` there.

| arm | DEV-EDIT (150): pass@1 at forwards / solve | DEV-VAL (151): pass@1 at forwards / solve |
|---|---|---|
| original model, no budget (32k cap) | 0.620 at 3,738 | 0.583 at 4,679 |
| **thinking budget B = 8,192 (A1b)** | 0.613 at 2,276 | **0.603 at 2,552 (−45 % forwards / solve)** |
| thinking budget B = 12,288 | 0.620 at 2,710 | 0.570 at 3,332 |
| loop-breaking weight edit (closed form, 524,288 values, writer columns of layers 17–18), no budget | 0.680 at 3,278 | — |
| edit (β = 0.5) + B = 8,192 | 0.647 at 2,161 | — |
| **edit (β = 0.5) + B = 12,288** | **0.687 at 2,444** (vs original + 12k: +6.7 pp [0, +13], −9.8 %) | 0.596 at 3,137 (vs original + 12k: +2.6 pp [−3.3, +8.6]) |

- **What works: the thinking budget.** Closing the reasoning at 8,192 tokens and letting the model answer cuts target forwards per solve by
  45 % on DEV-VAL at +2.0 pp (the only lever confirmed on held-out problems). It removes most degenerate loops by construction.
- **The loop-breaking edit is a pass-rate lever, not a forwards lever.** A training-free rank-1 removal of one residual direction (the
  "loop direction", mean loop state minus mean clean state) from 64 columns of the four writer matrices of layers 17–18 raises DEV-EDIT
  pass@1 by 6–7 pp and halves truncation; a random direction on the same columns does not. Under DSpark the forwards saving comes only
  through the extra solves, because a loop is the drafter's best case (loops hold 52 % of the tokens but 29 % of the verify steps).
- **Under a thinking budget the edit moves the DEV-EDIT frontier** (every edited point lies up-left of the original model's point at the
  same budget; edit + 12k beats the 8k budget alone by +7.3 pp at +7.4 % forwards / solve) — **but the held-out confirmation failed its
  pre-registered bar**: on DEV-VAL the same comparison gives +2.6 pp (13 fixed / 9 broken, p = 0.52), and the plain 8k budget remains
  the best DEV-VAL point. Treat the edit as a promising, unconfirmed pass-rate lever.
- **Vocabulary editing on a block drafter is closed by the round oracle.** With a perfect 2,982-token set and a perfect drafter a merge
  converts into target forwards at only ≈ 30 % of its token saving (35 % of tokens → 10.8 % of DSpark rounds at block 9), and the
  training-free row constructions that survive the harmlessness gates cover 1 % of tokens. The negative result is about linear rows in
  d = 2,048, not about merged tokens as such.
- **LLM editor sessions do not beat the closed-form edit** (P8′ Step 4). Three sandboxed GPT-6.2 Astra Pro sessions wrote their own loop edits
  (rank-1 removals on late layers, attention-feedback attenuation, a loop-conditioned MLP gate; USD 10.10). On the 48-problem check they
  look strong (−15 to −20 % forwards / solve), but the best one on DEV-EDIT at B = 12,288 is 0.647 at 2,661 — above the original model
  with the same budget (0.620 at 2,710), below the closed-form edit (0.687 at 2,444) — and neutral on the full screen. A 48-problem check
  cannot rank edits.
- **Transfer to DeepSeek-V4-Flash** (no production change is made): first measure, in the production logs, the share of requests hitting
  `max_tokens` and their loop share with the detector of `src/eval/loops.py`; apply a thinking budget before any weight edit, and value a
  loop-breaking edit there only if it raises the pass rate at a small forward cost (`REPORT.md` §18.8, §19.5).

Tooling that came out of it: `src/eval/sglang_run.py` + `src/eval/budget.py` (NFE-correct budget runs with a per-phase cross-check),
`src/eval/loops.py` (loop detector), `src/gates/loop_directions.py` / `loop_arms.py` / `tools/edit_export_t3.py` (direction, writers,
closed-form edits, checkpoint export), `ext/wsp-editor/` with a CPU-only loop-edit kernel for sandboxed editor sessions.

## Hard rules

No gradients, no optimisers, no fine-tuning. Closed-form solvers only as a labelled reference arm run by the
orchestrator. Editors are sandboxed pi agents with three tools and no access to held-out data.

## Quick start (WSL2 / Linux with an NVIDIA GPU)

```bash
bash tools/wsl_setup.sh --check  # host checks only; no downloads
bash tools/wsl_setup.sh          # torch CUDA, vLLM, LCB evaluator, pi, self-tests
export PATH="$HOME/.local/bin:$PATH"
pi "$( < docs/WSL-KICKOFF.md )"
```

Start pi as the orchestrator, not as the editor. The [copy/paste kickoff](docs/WSL-KICKOFF.md) scopes the first run to
SPEC.md §8, Phase P0 (the PyTorch/CUDA port and acceptance tests). No paid editor session is part of P0.

Model-free tool usable on any chat logs: [`tools/saving_potential.py`](tools/README.md) estimates how many input/output
tokens a set of merged tokens would save for a given tokenizer.

## Layout

See SPEC.md, Appendix A. v1 artefacts (runs, sessions, patches, plots) are kept for reference; generated model outputs that
are large or regenerable are excluded, editor transcripts are gzipped.

## License

MIT (see `LICENSE`). Third-party components (LiveCodeBench, model weights) keep their own licenses and are not included.
