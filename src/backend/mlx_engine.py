"""MLX backend (v1 code, moved verbatim from src/model/base.py and src/model/patched.py in v2 P0; macOS path).

mlx is imported lazily inside the methods that use it, so this module can be imported (and inspected) on a host
without mlx. The computations are unchanged from v1: same model directory (models/qwen35-4b-bf16), same greedy loop,
same patched output path (emb.as_linear == h @ E.T).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.model.base import D, MODEL_DIR, STOP_IDS, V, BaseEngine


class MLXBaseEngine(BaseEngine):
    """Original model + original tokenizer on MLX (v1 BaseEngine)."""

    def __init__(self, model_dir: Path | str = MODEL_DIR):
        from mlx_lm import load
        from tokenizers import Tokenizer

        self.model, self.tok = load(str(model_dir))
        self.hf = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.model_dir = str(model_dir)
        self.E = self.model.language_model.model.embed_tokens.weight  # the tied embedding (also the output matrix); v2: same attribute on the torch engine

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
        import mlx.core as mx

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


class MLXPatchedEngine(MLXBaseEngine):
    """Patched model (SPEC §6): PatchedEngine(base, patch) — one wrapper for all variants (v1, verbatim).

    The on-disk checkpoint is never modified. The wrapper keeps the new rows *outside* the base model:
      input  : id < V  -> E[id]                (original embedding, read-only)
               id >= V -> E_in_new[id - V]     (m x d table, scope S0: E_in_new == U_new)
      output : logits = concat(h @ E^T, h @ U_new^T + b)      (h = final normalised hidden state)
    Scope S2 (pointwise body edits): sparse deltas are applied to an in-memory copy of the affected
    tensors when the engine is constructed; the number of changed values is recorded in the manifest.
    Identity requirement (SPEC §6.1): with an empty patch the engine reproduces the base model's logits
    (exact in bf16) and texts — verified by src/model/identity_test.py.
    With `share=<BaseEngine or PatchedEngine>` NO second copy of the weights is loaded: the module tree is rebuilt
    (same class, same args) and `update()`d with the SHARED arrays, so active memory stays at one copy; only the
    overlays (new rows, bias, sparse body deltas on touched tensors) are additional (P17)."""

    def __init__(self, patch_dir: Path | str, model_dir: Path | str = MODEL_DIR, share=None):
        import mlx.core as mx

        if share is not None:
            # share tokenizer + weights; structural copy of the module tree referencing the same arrays
            self.model_dir = getattr(share, "model_dir", str(model_dir))
            self.tok = share.tok
            self.hf = share.hf
            src_model = share.model
            self.model = type(src_model)(src_model.args) if hasattr(src_model, "args") else None
            if self.model is None:
                raise RuntimeError("cannot build a structural copy of the shared model (no .args)")
            self.model.update(src_model.parameters())
            self.model.eval()  # a freshly constructed module is in training mode; the loaded one is in eval mode (P17)
        else:
            super().__init__(model_dir)
        self.patch_dir = Path(patch_dir)
        self.manifest = json.loads((self.patch_dir / "manifest.json").read_text())
        from src.tok.patch import PatchedTokenizer, TokenPatch

        self.patch = TokenPatch.load(self.patch_dir / "tokens.json")
        self.scope = self.manifest.get("scope", "S1")
        self.m = self.patch.m
        delta_path = self.patch_dir / "delta.safetensors"
        delta = mx.load(str(delta_path)) if delta_path.exists() else {}
        m, d = self.m, D
        self.E = self.model.language_model.model.embed_tokens.weight
        if m == 0:
            self.E_in_new = mx.zeros((0, d), dtype=self.E.dtype)
            self.U_new = self.E_in_new
            self.b_new = mx.zeros((0,), dtype=mx.float32)
        else:
            if "E_new" in delta and "E_in_new" not in delta:  # scope S0 (tied)
                self.E_in_new = delta["E_new"].astype(self.E.dtype)
                self.U_new = self.E_in_new
                self.b_new = mx.zeros((m,), dtype=mx.float32)
            else:
                self.E_in_new = delta["E_in_new"].astype(self.E.dtype)
                self.U_new = delta.get("U_new", self.E_in_new).astype(self.E.dtype)
                self.b_new = delta.get("b", mx.zeros((m,))).astype(mx.float32)
            assert self.E_in_new.shape == (m, d), self.E_in_new.shape
            assert self.U_new.shape == (m, d), self.U_new.shape
        # scope S2: sparse pointwise body edits applied to an in-memory copy
        self.n_body_changed = 0
        self.body_paths: list[str] = []
        sp = self.patch_dir / "body_deltas.safetensors"
        if sp.exists():
            self._apply_body_deltas(mx.load(str(sp)))
        self.mask_output = bool(self.manifest.get("mask_output", False))  # arm 'input-only' (SPEC E3): new tokens never emitted
        self.disabled = set(int(x) for x in self.manifest.get("disabled_ids", getattr(self.patch, "disabled", set()) or set()))  # A17/A23: masked on output, never produced by the tokenizer
        self.new_ids = self.patch.new_ids
        self.ptok = PatchedTokenizer(self.hf, self.patch)
        self.E_original_hash_rows = None

    def _apply_body_deltas(self, deltas: dict) -> None:
        """Sparse pointwise edits: manifest['body_deltas'][i] = {"tensor": mlx path, "n": count}; file holds indices_i / values_i.
        Copy-on-write along the path (dicts AND lists); the shared base tree is never mutated (P19/P24)."""
        import mlx.core as mx
        import numpy as np

        from src.model.tree_utils import resolve_tensor_path, tree_get, tree_set

        tree = self.model.parameters()
        for i, meta in enumerate(self.manifest.get("body_deltas", [])):
            name = resolve_tensor_path(tree, meta["tensor"])
            idx = np.array(deltas[f"indices_{i}"]).astype(np.int64).reshape(-1)
            vals = np.array(deltas[f"values_{i}"].astype(mx.float32)).reshape(-1)
            w = tree_get(tree, name.split("."))
            if w.shape[0] * (w.size // w.shape[0]) == 0:
                raise ValueError(f"empty tensor at {name}")
            wn = np.array(w.astype(mx.float32)).reshape(-1)
            if idx.size and idx.max() >= wn.size:
                raise ValueError(f"index {idx.max()} out of range for {name} (size {wn.size})")
            wn[idx] = vals
            tree = tree_set(tree, name.split("."), mx.array(wn.reshape(tuple(w.shape))).astype(w.dtype))
            self.body_paths.append(name)
            self.n_body_changed += int(idx.size)
        self.model.update(tree)

    # ------------------------------------------------------------------ prompts
    def prompt_ids(self, messages: list[dict]) -> list[int]:
        old = super().prompt_ids(messages)
        return self.patch.replace(old)

    # ------------------------------------------------------------------ expansion / decoding
    def expand(self, ids: list[int]) -> list[int]:
        return self.patch.expand(ids)

    def old_decode(self, ids: list[int]) -> str:
        return self.hf.decode(self.expand(list(ids)), skip_special_tokens=False)

    # ------------------------------------------------------------------ forward pieces
    def _embed(self, ids) -> "object":
        import mlx.core as mx

        if self.m == 0:
            return self.model.language_model.model.embed_tokens(ids)
        safe = mx.minimum(ids, V - 1)
        emb = self.E[safe[0]]  # (T, d) gather
        is_new = ids[0] >= V
        new_rows = self.E_in_new[mx.maximum(ids[0] - V, 0)]
        return mx.where(is_new[:, None], new_rows, emb)[None]

    def hidden(self, inputs, cache=None):
        """Final normalised hidden states (what the output matrix multiplies)."""
        inner = self.model.language_model.model
        return inner(inputs, cache=cache, input_embeddings=self._embed(inputs))

    def logits_from_hidden(self, h):
        import mlx.core as mx

        emb = self.model.language_model.model.embed_tokens  # nn.Embedding; as_linear(h) == h @ weight.T (the base model's exact output path)
        if self.m == 0:
            return emb.as_linear(h)
        new_logits = (h @ self.U_new.T + self.b_new).astype(h.dtype)
        if self.mask_output:
            new_logits = mx.full(new_logits.shape, -1e4, dtype=h.dtype)
        elif self.disabled:
            new_logits = new_logits + mx.array([(-1e4 if nid in self.disabled else 0.0) for nid in sorted(self.patch.seq_of)], dtype=h.dtype)
        return mx.concatenate([emb.as_linear(h), new_logits], axis=-1)

    def logits(self, inputs, cache=None):
        return self.logits_from_hidden(self.hidden(inputs, cache=cache))

    # ------------------------------------------------------------------ generation
    def generate(self, prompt: list[int], max_old_tokens: int, stop_ids=STOP_IDS) -> dict:
        import mlx.core as mx

        cache = self.model.make_cache()
        ids = mx.array([prompt])
        t0 = time.perf_counter()
        logits = self.logits(ids, cache=cache)
        mx.eval(logits)
        next_id = int(mx.argmax(logits[:, -1, :].astype(mx.float32), axis=-1)[0])
        t_prefill = time.perf_counter() - t0
        gen: list[int] = []
        finish = "length"
        t_decode = 0.0
        seqlen = {i: len(s) for i, s in self.patch.seq_of.items()}
        n_old = 0
        while True:
            if next_id in stop_ids:
                finish = "eos"
                break
            add = seqlen.get(next_id, 1)
            if n_old + add > max_old_tokens:
                break  # D12: stop before a token that would cross the old-token limit
            gen.append(next_id)
            n_old += add
            if n_old >= max_old_tokens:
                break
            t1 = time.perf_counter()
            logits = self.logits(mx.array([[next_id]]), cache=cache)
            mx.eval(logits)
            next_id = int(mx.argmax(logits[:, -1, :].astype(mx.float32), axis=-1)[0])
            t_decode += time.perf_counter() - t1
        expanded = self.expand(gen)
        text = self.old_decode(expanded)
        return {
            "gen_ids": gen, "expanded_old_ids": expanded, "text": text, "steps": len(gen),
            "n_old": len(expanded), "n_old_reenc": len(self.old_encode(text)), "finish": finish,
            "t_prefill_s": t_prefill, "t_decode_s": t_decode, "prompt_tokens": len(prompt), "max_old_tokens": max_old_tokens,
        }
