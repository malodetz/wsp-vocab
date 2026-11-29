# Handoff experiments (no GPU)

Measurements made while preparing v2 (SPEC.md §4). Results: `runs/handoff_x1/`.

| Script | What | Result |
|---|---|---|
| `rangefetch.py <repo> <file.safetensors> <tensor> <out.bin>` | download a single tensor from a Hugging Face safetensors shard by HTTP range requests (header first, then the byte range); writes raw bf16 + a `.json` with dtype/shape | used for `model.embed_tokens.weight` / `lm_head.weight` of Qwen3.5-4B and DeepSeek-V4-Flash-0731 |
| `x1_reservoir.py` | X1: padding rows, added/placeholder tokens, IDs never used in the code corpus, Magikarp-style under-trained candidates (cosine to the padding mean / norm / head cosine) | `x1_reservoir.json` |
| `../saving_potential.py` | X2: output saving potential on M0 answers with prose included (80/20 time split) | `x2_potential_{qwen35,ds,qwen3}.json` |

Inputs for `x1_reservoir.py` go to `runs/handoff_x1/raw/` (gitignored): `qwen_tok.json`, `ds_tok.json` (tokenizer.json of each model),
`qwen_embed.bin`, `ds_embed.bin`, `ds_head.bin` (+ `.json`) from `rangefetch.py`. The X2 log file was built from
`runs/m0_select/outputs.jsonl` + `runs/m0_dev_edit/outputs.jsonl` (one `{"timestamp", "prompt": "", "output"}` row per answer).
