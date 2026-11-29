"""E0.2 / E0.4 — mandatory fact checks of SPEC §3.4 (items 1–4), reproduced by script.

Run:  . .venv/bin/activate && python src/model/facts.py
Writes runs/e0_facts/facts.json and prints a readable summary. Touches nothing in models/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen35-4b-bf16"
OUT_DIR = ROOT / "runs" / "e0_facts"

# A fixed short prompt (chat template applied with reasoning off) for the numeric checks.
MSGS = [{"role": "user", "content": "Reply with the single word: ok"}]


def main() -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.models.qwen3_5 import create_attention_mask, create_ssm_mask
    from tokenizers import Tokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    facts: dict = {}

    # ---------------------------------------------------------------- 3.4.1 sizes
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    tc = cfg["text_config"]
    index = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    tnames = sorted(index["weight_map"])
    model, tok = load(str(MODEL_DIR))
    flat = tree_flatten(model.parameters())
    n_params = sum(v.size for _, v in flat)
    by_kind: dict[str, int] = {}
    for k, v in flat:
        kind = (
            "embedding" if k.endswith("embed_tokens.weight")
            else "linear_attn" if ".linear_attn." in k
            else "self_attn" if ".self_attn." in k
            else "mlp" if ".mlp." in k
            else "norms"
        )
        by_kind[kind] = by_kind.get(kind, 0) + int(v.size)
    E = model.language_model.model.embed_tokens.weight
    facts["3.4.1"] = {
        "embedding_rows_V": int(E.shape[0]),
        "hidden_d": int(E.shape[1]),
        "n_params_text_backbone": int(n_params),
        "n_tensors": len(flat),
        "n_tensors_in_index": len(tnames),
        "params_by_kind": by_kind,
        "embedding_share_of_params": float(E.size / n_params),
        "num_hidden_layers": tc["num_hidden_layers"],
        "layer_types_summary": {
            "linear_attention": tc["layer_types"].count("linear_attention"),
            "full_attention": tc["layer_types"].count("full_attention"),
        },
        "full_attention_interval": tc["full_attention_interval"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "intermediate_size": tc["intermediate_size"],
        "mlp_only_layers": tc["mlp_only_layers"],
        "rope_parameters": tc["rope_parameters"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "dtype": str(E.dtype),
        "hf_architectures": cfg["architectures"],
        "hf_model_type": cfg["model_type"],
        "text_model_type": tc["model_type"],
        "mlx_model_class": type(model).__name__,
    }

    # ---------------------------------------------------------------- 3.4.2 tying / bias
    ids = tok.apply_chat_template(MSGS, add_generation_prompt=True, enable_thinking=False)
    ids = mx.array([ids]) if not isinstance(ids, mx.array) else ids
    inner = model.language_model.model  # Qwen3_5TextModel
    cache = inner.make_cache() if hasattr(inner, "make_cache") else None
    # Reproduce the forward pass to get the final normalised hidden state h.
    layer_list = inner.pipeline_layers if hasattr(inner, "pipeline_layers") else inner.layers
    cache = [None] * len(layer_list)
    h0 = inner.embed_tokens(ids)
    fa_mask = create_attention_mask(h0, None)
    ssm_mask = create_ssm_mask(h0, None)
    h = h0
    for layer, c in zip(layer_list, cache):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=c)
    h = inner.norm(h)
    logits_model = model.language_model(ids)
    logits_manual = h @ E.T
    diff = mx.abs(logits_model - logits_manual).max()
    # Last-position logits; check vs. the tied path once more with float32 for a tight bound.
    diff32 = mx.abs(logits_model.astype(mx.float32) - (h.astype(mx.float32) @ E.astype(mx.float32).T)).max()
    has_lm_head = hasattr(model.language_model, "lm_head")
    lm_head_bias = any(k.endswith("lm_head.bias") for k in tnames)
    # Padding rows: norms of rows beyond the tokenizer's used IDs (checked below, after tokenizer load).
    facts["3.4.2"] = {
        "tie_word_embeddings_config": bool(tc["tie_word_embeddings"]),
        "has_lm_head_attribute": bool(has_lm_head),
        "lm_head_tensor_in_checkpoint": any("lm_head" in k for k in tnames),
        "lm_head_bias_in_checkpoint": bool(lm_head_bias),
        "attention_bias": tc.get("attention_bias"),
        "logits_equals_h_dot_Et_max_abs_diff_bf16": float(diff),
        "logits_equals_h_dot_Et_max_abs_diff_fp32": float(diff32),
        "logits_shape": list(logits_model.shape),
        "output_path_in_mlx_lm": "language_model.model(inputs) -> norm -> embed_tokens.as_linear(h)",
    }

    # ---------------------------------------------------------------- 3.4.3 tokenizer
    tk = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    vocab_size_tok_base = tk.get_vocab_size(with_added_tokens=False)
    added = [t for t in tk.get_added_tokens_decoder().values()]
    specials = sorted(t.content for t in added if t.special)
    merges = len(json.loads((MODEL_DIR / "tokenizer.json").read_text())["model"]["merges"])
    # GPT-2 style byte -> unicode mapping: a byte-level BPE has all 256 mapped characters in its vocab.
    def _bytes_to_unicode():
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        return dict(zip(bs, (chr(c) for c in cs)))
    vocab = tk.get_vocab()
    byte_chars_present = all(ch in vocab for ch in _bytes_to_unicode().values())
    enc_prompt = tk.encode("Hello, world!\n\tdef f(x): return x*2\n", add_special_tokens=False).ids
    enc_prompt_mlx = tok.encode("Hello, world!\n\tdef f(x): return x*2\n")
    used_ids_total = vocab_size_tok_base + len(added)
    facts["3.4.3"] = {
        "tokenizer_class": type(tk.model).__name__,
        "is_byte_level_bpe": bool(byte_chars_present) and type(tk.model).__name__ == "BPE",
        "all_256_gpt2_byte_chars_present": bool(byte_chars_present),
        "base_vocab_size": vocab_size_tok_base,
        "n_added_tokens": len(added),
        "special_tokens": specials,
        "added_tokens": [t.content for t in added],
        "n_merges": merges,
        "normalizer": type(tk.normalizer).__name__ if tk.normalizer else None,
        "pre_tokenizer": type(tk.pre_tokenizer).__name__ if tk.pre_tokenizer else None,
        "decoder": type(tk.decoder).__name__ if tk.decoder else None,
        "used_ids_total": used_ids_total,
        "embedding_rows": int(E.shape[0]),
        "padding_rows": int(E.shape[0]) - used_ids_total,
        "mlx_tokenizer_agrees_on_sample": enc_prompt == enc_prompt_mlx,
        "chat_template_flag_enable_thinking": "enable_thinking" in (MODEL_DIR / "chat_template.jinja").read_text(),
        "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
        "pad_token": getattr(tok, "pad_token", None),
    }
    # Norms of padding rows vs used rows.
    used = used_ids_total
    pad_rows = np.array(E.astype(mx.float32)[used:])
    facts["3.4.1"]["padding_rows_all_zero"] = bool(np.all(pad_rows == 0))
    facts["3.4.1"]["padding_rows_max_abs"] = float(np.abs(pad_rows).max()) if pad_rows.size else 0.0
    facts["3.4.1"]["used_rows_mean_abs"] = float(np.abs(np.array(E.astype(mx.float32)[:used])).mean())

    # ---------------------------------------------------------------- 3.4.4 std-lib names as single tokens
    probes = [
        # common builtins / keywords with code context
        "max", "len", "print", "min", "sum", "range", "int", "str", "list", "dict", "set", "sorted",
        "def main():", "if __name__ == '__main__':", 'if __name__ == "__main__":', "input()", "input().split()",
        "map(int, input().split())", "for _ in range(int(input())):", "import sys", "import heapq",
        "from collections import defaultdict", "sys.stdin.readline", "sys.stdin", "heapq.heappush(",
        "heapq.heappush(heap, x)", "heapq.heappop(heap)", "math.inf", "float('inf')", "math.gcd(",
        "itertools.combinations(", "bisect.bisect_left(", "np.array(", "numpy", "collections.Counter(",
        "print(*ans)", "return ans", "n, m = map(int, input().split())", "\\n", "    return ",
    ]
    rows = []
    for s in probes:
        n_plain = len(tk.encode(s, add_special_tokens=False).ids)
        n_space = len(tk.encode(" " + s, add_special_tokens=False).ids)
        toks = [tk.decode([i]) for i in tk.encode(s, add_special_tokens=False).ids]
        rows.append({"text": s, "n_tokens": n_plain, "n_tokens_leading_space": n_space, "tokens": toks})
    # Whole stdlib: fraction of module names that are single tokens (with and without leading space).
    mods = sorted(sys.stdlib_module_names)
    single_plain = [m for m in mods if len(tk.encode(m, add_special_tokens=False).ids) == 1]
    single_space = [m for m in mods if len(tk.encode(" " + m, add_special_tokens=False).ids) == 1]
    facts["3.4.4"] = {
        "python_version_used_for_stdlib_list": sys.version.split()[0],
        "n_stdlib_modules": len(mods),
        "n_single_token_plain": len(single_plain),
        "n_single_token_leading_space": len(single_space),
        "multi_token_examples_plain": [m for m in mods if m not in single_plain][:40],
        "probes": rows,
    }

    facts["meta"] = {"base_sha256_file": str(ROOT / "runs/e0_convert/base_sha256.txt"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT_DIR / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False))

    # ---------------------------------------------------------------- printable summary
    def p(title, d):
        print(f"\n== {title} ==")
        for k, v in d.items():
            if k in ("probes", "added_tokens", "multi_token_examples_plain"):
                continue
            print(f"  {k}: {v}")
    p("3.4.1", facts["3.4.1"]); p("3.4.2", facts["3.4.2"]); p("3.4.3", facts["3.4.3"])
    f44 = facts["3.4.4"]
    print("\n== 3.4.4 ==")
    print(f"  stdlib modules: {f44['n_stdlib_modules']}, single token plain: {f44['n_single_token_plain']}, with leading space: {f44['n_single_token_leading_space']}")
    print(f"  multi-token examples: {f44['multi_token_examples_plain'][:25]}")
    for r in rows:
        print(f"  {r['n_tokens']:>2} / {r['n_tokens_leading_space']:>2}  {r['text']!r:45} {r['tokens']}")
    print(f"\nwritten: {OUT_DIR / 'facts.json'}")


if __name__ == "__main__":
    main()
