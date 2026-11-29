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
