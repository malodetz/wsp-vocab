"""Base model access (read-only) + the "old tokenizer" used for all token counting.

The checkpoint in models/qwen35-4b-bf16 is never written to. All constants below were
measured by src/model/facts.py (runs/e0_facts/facts.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen35-4b-bf16"

V = 248_320          # embedding rows (new tokens get IDs V, V+1, ...)
D = 2_560            # hidden size
USED_IDS = 248_070   # 248,044 BPE + 26 added tokens; IDs >= USED_IDS are padding rows
FIRST_ADDED_ID = 248_044            # IDs >= FIRST_ADDED_ID are added tokens (hard boundaries for the patch)
EOS_ID = 248_046                    # <|im_end|>
PAD_ID = 248_044                    # <|endoftext|>
STOP_IDS = {EOS_ID, PAD_ID}
REASONING_FLAG = "enable_thinking"  # chat-template flag verified at E0.2

# MLX weight path of the tied embedding inside the converted model (see facts.py 3.4.2)
EMBED_PATH = "language_model.model.embed_tokens.weight"


class BaseEngine:
    """Original model + original tokenizer. Identity reference for every patched engine."""

    def __init__(self, model_dir: Path | str = MODEL_DIR):
        from mlx_lm import load
        from tokenizers import Tokenizer

        self.model, self.tok = load(str(model_dir))
        self.hf = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.model_dir = str(model_dir)

    # ---- prompts -------------------------------------------------------------------------
    def prompt_ids(self, messages: list[dict]) -> list[int]:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        assert isinstance(ids, list), type(ids)
        return list(ids)

    # ---- old tokenizer (counting, decoding) -------------------------------------------------
    def old_encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False).ids

    def old_decode(self, ids: list[int]) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=False)

    # ---- generation ----------------------------------------------------------------------
    def generate(self, prompt: list[int], max_old_tokens: int, stop_ids=STOP_IDS) -> dict:
        """Greedy decoding. The length limit applies to the *expanded old-token* count of the
        generated part (for the base model this is simply the number of generated tokens)."""
        import time

        cache = self.model.make_cache()
        ids = mx.array([prompt])
        t0 = time.perf_counter()
        out = self.model(ids, cache=cache)
        mx.eval(out)
        logits = out[:, -1, :].astype(mx.float32)
        next_id = int(mx.argmax(logits, axis=-1)[0])
        t_prefill = time.perf_counter() - t0
        gen: list[int] = []
        finish = "length"
        t_decode = 0.0
        while True:
            if next_id in stop_ids:
                finish = "eos"
                break
            gen.append(next_id)
            if len(gen) >= max_old_tokens:
                break
            t1 = time.perf_counter()
            out = self.model(mx.array([[next_id]]), cache=cache)
            mx.eval(out)
            logits = out[:, -1, :].astype(mx.float32)
            next_id = int(mx.argmax(logits, axis=-1)[0])
            t_decode += time.perf_counter() - t1
        expanded = self.expand(gen)
        text = self.old_decode(expanded)
        return {
            "gen_ids": gen,
            "expanded_old_ids": expanded,
            "text": text,
            "steps": len(gen),
            "n_old": len(expanded),
            "n_old_reenc": len(self.old_encode(text)),
            "finish": finish,
            "t_prefill_s": t_prefill,
            "t_decode_s": t_decode,
            "prompt_tokens": len(prompt),
            "max_old_tokens": max_old_tokens,
        }

    def logits(self, inputs, cache=None):
        """Full logits (1, T, V) for model-side ids (identity for the base model)."""
        return self.model(inputs, cache=cache) if cache is not None else self.model(inputs)

    def expand(self, ids: list[int]) -> list[int]:
        """Model-side IDs -> old IDs (identity for the base model)."""
        return list(ids)


def base_sha256() -> str:
    for line in (ROOT / "runs" / "e0_convert" / "base_sha256.txt").read_text().splitlines():
        if line.startswith("base_sha256="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("base_sha256 not found")
