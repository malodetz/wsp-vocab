"""PyTorch/CUDA backend (v2 P0): port of the v1 MLX engines to `Qwen3_5ForCausalLM` on CUDA.

What is loaded: ONLY the text backbone of Qwen/Qwen3.5-4B @ 851bf6e (the HF checkpoint is a VLM: 738 tensors =
426 `model.language_model.*` + 15 `mtp.*` + 297 `model.visual.*`; `lm_head` is tied to `embed_tokens`). Keys
`model.language_model.X` are remapped to `model.X` and loaded with `load_state_dict(strict=True, assign=True)` into a
module built on the meta device, so exactly one copy of the weights exists in memory (8.4 GB bf16 on the GPU; the CPU
side holds the state dict only during the load). Parameter count is asserted against the v1 measurement
(4,205,751,296, runs/e0_facts/facts.json).

No gradients anywhere: parameters are set requires_grad=False and every forward runs under torch.inference_mode().
Interface = src/model/base.py::BaseEngine (same keys in the generate() dict as the MLX engine).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.backend.serialize import load_arrays
from src.model.base import D, HF_REPO, HF_REVISION, MODEL_DIR, STOP_IDS, V, BaseEngine

TEXT_PREFIX = "model.language_model."
V1_N_PARAMS = 4_205_751_296  # v1 facts 3.4.1 (text backbone, tied embedding counted once)
V1_N_TENSORS = 426


def resolve_model_dir(model_dir: Path | str | None) -> tuple[str, str | None]:
    """-> (local checkpoint dir, HF revision or None). The facade's default (the v1 MLX directory) and None mean the
    pinned HF checkpoint; any other existing directory is used as a local HF checkpoint."""
    if model_dir is None or Path(model_dir) == MODEL_DIR:
        repo, rev = HF_REPO, HF_REVISION
    else:
        repo, rev = str(model_dir), (HF_REVISION if not Path(model_dir).is_dir() else None)
    if Path(repo).is_dir():
        return repo, None
    from huggingface_hub import snapshot_download

    try:  # the pinned revision is cached after the first download: do not contact the Hub again
        return snapshot_download(repo, revision=rev, local_files_only=True), rev
    except Exception:  # noqa: BLE001
        return snapshot_download(repo, revision=rev), rev


def text_state_dict(path: str) -> dict[str, torch.Tensor]:
    """The 426 text tensors of the VLM checkpoint, remapped to Qwen3_5ForCausalLM keys, bf16 on CPU."""
    from safetensors import safe_open

    index = json.loads((Path(path) / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for k, shard in index.items():
        if k.startswith(TEXT_PREFIX):
            by_shard.setdefault(shard, []).append((k, "model." + k[len(TEXT_PREFIX):]))  # VLM 'model.language_model.X' -> CausalLM 'model.X'
    sd: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(Path(path) / shard), framework="pt", device="cpu") as f:
            for full_key, new_key in keys:
                sd[new_key] = f.get_tensor(full_key)
    return sd


def load_text_model(path: str, device: torch.device | str = "cuda") -> tuple[torch.nn.Module, dict]:
    """Text model of a pinned checkpoint on `device`, one copy of the weights. model_type 'lfm2' (T3 testbed, plain text
    checkpoint: keys as-is, tied lm_head) or 'qwen3_5' (VLM checkpoint: only the 426 text tensors, remapped, v1 reference)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "lfm2":
        from transformers import Lfm2ForCausalLM

        with torch.device("meta"):
            model = Lfm2ForCausalLM(cfg)
        from safetensors import safe_open

        sd: dict[str, torch.Tensor] = {}
        shards = sorted(Path(path).glob("model-*.safetensors")) or [Path(path) / "model.safetensors"]
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    sd[k] = f.get_tensor(k)
        text_cfg = cfg
    elif cfg.model_type == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM

        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
        sd = text_state_dict(path)
    else:
        raise ValueError(f"unsupported model_type {cfg.model_type!r} (lfm2, qwen3_5)")
    n_tensors = len(sd)
    expected_params = sum(t.numel() for t in sd.values()) + (0 if "lm_head.weight" in sd else 0)  # tied head counted once
    if "lm_head.weight" in sd:
        expected_params -= sd["lm_head.weight"].numel()  # tied: the same storage under two names
    tied = bool(getattr(text_cfg, "tie_word_embeddings", True))
    if tied:  # one Parameter object for both names, so assign keeps them tied
        emb = torch.nn.Parameter(sd["model.embed_tokens.weight"], requires_grad=False)
        sd["model.embed_tokens.weight"] = emb
        sd["lm_head.weight"] = emb
    model.load_state_dict(sd, strict=True, assign=True)
    if tied and model.lm_head.weight is not model.model.embed_tokens.weight:
        model.tie_weights()
    # non-persistent buffers (the RoPE inv_freq tables) are computed at __init__ and are not in the checkpoint: rebuild
    # them on CPU (32 fp32 values) instead of leaving meta tensors that .to(device) cannot copy
    meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
    if meta_bufs:
        rebuild_meta_buffer_modules(model)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta_left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if meta_left:
        raise RuntimeError(f"tensors never materialised: {meta_left[:5]}")
    n_params = sum(p.numel() for p in model.parameters())
    if cfg.model_type == "qwen3_5" and (n_params != V1_N_PARAMS or n_tensors != V1_N_TENSORS):
        raise RuntimeError(f"text backbone mismatch: {n_params:,} params / {n_tensors} tensors (v1: {V1_N_PARAMS:,} / {V1_N_TENSORS})")
    if n_params != expected_params:
        raise RuntimeError(f"parameter count mismatch: model {n_params:,} vs checkpoint {expected_params:,}")
    info = {
        "model_type": cfg.model_type, "model_class": type(model).__name__, "config_class": type(text_cfg).__name__, "n_tensors": n_tensors, "n_params": n_params,
        "tied_lm_head": model.lm_head.weight is model.model.embed_tokens.weight, "dtype": str(next(model.parameters()).dtype),
        "attn_implementation": getattr(text_cfg, "_attn_implementation", None), "vocab_size": int(text_cfg.vocab_size), "hidden_size": int(text_cfg.hidden_size),
        "layer_types": {k: sum(1 for t in text_cfg.layer_types if t == k) for k in set(text_cfg.layer_types)} if getattr(text_cfg, "layer_types", None) else None,
        "conv_kernel": ("causal_conv1d" if _has_causal_conv1d() else "reference torch path (causal_conv1d not installed)") if cfg.model_type == "lfm2" else None,
        "device": str(device),
    }
    return model, info


def _has_causal_conv1d() -> bool:
    try:
        import causal_conv1d  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def rebuild_meta_buffer_modules(model: torch.nn.Module) -> list[str]:
    """Non-persistent buffers (RoPE tables etc.) are computed in __init__ and are not in any checkpoint, so after a
    meta-device load they are still meta. Rebuild every module that owns one, on CPU, from its own config (the module
    must take a single `config` argument); the rebuilt module is re-attached at the same path. Returns the rebuilt names."""
    rebuilt = []
    for name, mod in list(model.named_modules()):
        if any(b is not None and b.is_meta for b in getattr(mod, "_buffers", {}).values()) and hasattr(mod, "config"):
            fresh = type(mod)(mod.config)
            if name:
                parts = name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = parent[int(p)] if isinstance(parent, torch.nn.ModuleList) else getattr(parent, p)
                setattr(parent, parts[-1], fresh)
            rebuilt.append(name)
    return rebuilt


def structural_copy(model: torch.nn.Module) -> torch.nn.Module:
    """A second module tree over the SAME tensors (the torch analogue of the MLX `share=` path, P17): built on the
    meta device, then loaded from `model.state_dict()` with assign=True, which rebinds parameters to tensors sharing
    storage with the originals. Non-persistent buffers (RoPE tables) are not in state_dict() and are rebinded from the
    source tree. Body edits on the copy rebind a cloned tensor; the original is never touched."""
    with torch.device("meta"):
        new = type(model)(model.config)
    new.load_state_dict(model.state_dict(), strict=True, assign=True)
    rebind_meta_buffers(model, new)
    new.eval()
    for p in new.parameters():
        p.requires_grad_(False)
    return new


def rebind_meta_buffers(src: torch.nn.Module, dst: torch.nn.Module) -> int:
    """Point every still-meta buffer of `dst` at the corresponding real buffer of `src` (same names). Returns the count."""
    src_bufs = dict(src.named_buffers())
    n = 0
    for name, b in list(dst.named_buffers()):
        if b.is_meta:
            parts = name.split(".")
            node = dst
            for p in parts[:-1]:
                node = node[int(p)] if isinstance(node, torch.nn.ModuleList) else getattr(node, p)
            setattr(node, parts[-1], src_bufs[name])
            n += 1
    return n


def resolve_torch_param(model: torch.nn.Module, path: str) -> tuple[torch.nn.Module, str, str]:
    """Accept the MLX path ('language_model.model.layers.0.x.weight'), the torch path ('model.layers.0.x.weight') and
    the short form ('layers.0.x.weight'); -> (module, attr, full torch path)."""
    cands = [path, f"model.{path}", f"model.{path[len('language_model.model.'):]}" if path.startswith("language_model.model.") else path]
    for c in cands:
        parts = c.split(".")
        node = model
        ok = True
        for p in parts[:-1]:
            try:
                node = node[int(p)] if isinstance(node, torch.nn.ModuleList) else getattr(node, p)
            except (AttributeError, IndexError, ValueError):
                ok = False
                break
        if ok and node is not model and parts[-1] in getattr(node, "_parameters", {}):
            return node, parts[-1], c
    raise ValueError(f"tensor path '{path}' not found; valid forms: 'layers.<i>.<name>.weight', 'model.layers.<i>...', 'language_model.model.layers.<i>...'")


class TorchBaseEngine(BaseEngine):
    """Original model + original tokenizer on torch/CUDA (see src/model/base.py for the interface)."""

    def __init__(self, model_dir: Path | str | None = None, device: str = "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False: the torch backend needs CUDA (WSP_BACKEND=mlx on macOS)")
        self.device = torch.device(device)
        self.model_dir, self.revision = resolve_model_dir(model_dir)
        t0 = time.perf_counter()
        self.model, self.load_info = load_text_model(self.model_dir, self.device)
        torch.cuda.synchronize()
        self.load_s = round(time.perf_counter() - t0, 2)
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer

        self.hf = Tokenizer.from_file(str(Path(self.model_dir) / "tokenizer.json"))
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        # model-derived constants (v1's src.model.base constants are Qwen3.5-4B's; the T3 testbed has V=128000, D=2048)
        cfg = self.model.config
        self.V, self.D = int(cfg.vocab_size), int(cfg.hidden_size)
        eos = [cfg.eos_token_id] if getattr(cfg, "eos_token_id", None) is not None else []
        gc_path = Path(self.model_dir) / "generation_config.json"
        if gc_path.exists():
            g = json.loads(gc_path.read_text()).get("eos_token_id", [])
            eos += g if isinstance(g, list) else [g]
        self.stop_ids = {int(e) for e in eos}
        torch.cuda.reset_peak_memory_stats()

    # ---- facts -----------------------------------------------------------------------------
    @property
    def E(self) -> torch.Tensor:
        return self.model.model.embed_tokens.weight

    def vram_peak_gb(self) -> float:
        return torch.cuda.max_memory_allocated() / 2**30

    def vram_reserved_gb(self) -> float:
        return torch.cuda.memory_reserved() / 2**30

    # ---- prompts -------------------------------------------------------------------------
    def prompt_ids(self, messages: list[dict]) -> list[int]:
        out = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
        if hasattr(out, "keys"):  # BatchEncoding in some transformers versions
            out = out["input_ids"]
        if out and isinstance(out[0], (list, tuple)):
            out = out[0]
        return [int(i) for i in out]

    # ---- old tokenizer (counting, decoding) -------------------------------------------------
    def old_encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False).ids

    def old_decode(self, ids: list[int]) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=False)

    # ---- forward pieces --------------------------------------------------------------------
    def _ids(self, inputs) -> torch.Tensor:
        if isinstance(inputs, torch.Tensor):
            return inputs.to(self.device, dtype=torch.long)
        if inputs and isinstance(inputs[0], (list, tuple)):
            return torch.tensor([list(r) for r in inputs], dtype=torch.long, device=self.device)
        return torch.tensor([list(inputs)], dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def logits(self, inputs, cache=None):
        """Full logits (B, T, V) bf16 for model-side ids; identical to the model's own forward path."""
        x = self._ids(inputs)
        return self.model(input_ids=x, cache=cache, use_cache=cache is not None).logits

    @torch.inference_mode()
    def hidden(self, inputs, cache=None):
        """Final normalised hidden states (what the output matrix multiplies)."""
        x = self._ids(inputs)
        return self.model.model(input_ids=x, cache=cache, use_cache=cache is not None).last_hidden_state

    def expand(self, ids: list[int]) -> list[int]:
        return list(ids)

    # ---- generation ----------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, prompt: list[int], max_old_tokens: int, stop_ids=None) -> dict:
        """Greedy decoding with the model's own cache; the length limit applies to the expanded old-token count of the
        generated part (identity for the base model). argmax in fp32 like the MLX engine."""
        stop_ids = self.stop_ids if stop_ids is None else stop_ids
        x = self._ids(prompt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model(input_ids=x, use_cache=True, logits_to_keep=1)
        cache = out.cache
        next_id = int(torch.argmax(out.logits[0, -1].float(), dim=-1))
        torch.cuda.synchronize()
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
            out = self.model(input_ids=torch.tensor([[next_id]], dtype=torch.long, device=self.device), cache=cache, use_cache=True, logits_to_keep=1)
            next_id = int(torch.argmax(out.logits[0, -1].float(), dim=-1))
            torch.cuda.synchronize()
            t_decode += time.perf_counter() - t1
        expanded = self.expand(gen)
        text = self.old_decode(expanded)
        return {
            "gen_ids": gen, "expanded_old_ids": expanded, "text": text, "steps": len(gen),
            "n_old": len(expanded), "n_old_reenc": len(self.old_encode(text)), "finish": finish,
            "t_prefill_s": t_prefill, "t_decode_s": t_decode, "prompt_tokens": len(prompt), "max_old_tokens": max_old_tokens,
            "peak_vram_gb": round(self.vram_peak_gb(), 3),
        }


class TorchPatchedEngine(TorchBaseEngine):
    """Patched view of the model on torch (same semantics as MLXPatchedEngine):
      input  : id < V -> E[id]; id >= V -> E_in_new[id - V]
      output : logits = concat(lm_head(h), h @ U_new^T + b)   (h = final normalised hidden state; lm_head is the base
               model's own tied output path, so with m == 0 the base logits are bit-identical to TorchBaseEngine)
      S2     : sparse body deltas rebind cloned tensors on the shared copy; the base tensors are never modified.
    """

    def __init__(self, patch_dir: Path | str, model_dir: Path | str | None = None, share=None, device: str = "cuda"):
        from src.tok.patch import PatchedTokenizer, TokenPatch

        self.patch_dir = Path(patch_dir)
        self.manifest = json.loads((self.patch_dir / "manifest.json").read_text())
        self.patch = TokenPatch.load(self.patch_dir / "tokens.json")
        self.scope = self.manifest.get("scope", "S1")
        self.m = self.patch.m
        if share is not None:
            if not isinstance(share, TorchBaseEngine):
                raise TypeError(f"share= must be a torch engine of the same backend, got {type(share).__name__}")
            self.device, self.model_dir, self.revision = share.device, share.model_dir, share.revision
            self.V, self.D, self.stop_ids = share.V, share.D, share.stop_ids
            self.hf, self.tok, self.load_info, self.load_s = share.hf, share.tok, {"share": True}, 0.0
            self.model = structural_copy(share.model)
        else:
            super().__init__(model_dir, device=device)
        delta = load_arrays(self.patch_dir / "delta.safetensors")
        m, d = self.m, self.D  # model-derived D (Qwen3.5: 2560, LFM2: 2048)
        dev = self.device
        if m == 0:
            self.E_in_new = torch.zeros((0, d), dtype=torch.bfloat16, device=dev)
            self.U_new = self.E_in_new
            self.b_new = torch.zeros((0,), dtype=torch.float32, device=dev)
        else:
            to_dev = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(dev)  # noqa: E731  (f32 numpy -> bf16 rows / f32 bias, as on the MLX side)
            if "E_new" in delta and "E_in_new" not in delta:  # scope S0 (tied)
                self.E_in_new = to_dev(delta["E_new"], torch.bfloat16)
                self.U_new = self.E_in_new
                self.b_new = torch.zeros((m,), dtype=torch.float32, device=dev)
            else:
                self.E_in_new = to_dev(delta["E_in_new"], torch.bfloat16)
                self.U_new = to_dev(delta["U_new"], torch.bfloat16) if "U_new" in delta else self.E_in_new
                self.b_new = to_dev(delta["b"], torch.float32) if "b" in delta else torch.zeros((m,), dtype=torch.float32, device=dev)
            assert tuple(self.E_in_new.shape) == (m, d), tuple(self.E_in_new.shape)
            assert tuple(self.U_new.shape) == (m, d), tuple(self.U_new.shape)
        self.n_body_changed = 0
        self.body_paths: list[str] = []
        sp = self.patch_dir / "body_deltas.safetensors"
        if sp.exists():
            self._apply_body_deltas(load_arrays(sp))
        self.mask_output = bool(self.manifest.get("mask_output", False))
        self.disabled = set(int(x) for x in self.manifest.get("disabled_ids", getattr(self.patch, "disabled", set()) or set()))
        self._dis_mask = torch.tensor([(-1e4 if nid in self.disabled else 0.0) for nid in sorted(self.patch.seq_of)], dtype=torch.float32, device=dev)
        self.new_ids = self.patch.new_ids
        # P5' (step 0a): replace mode (v2 fixed-V, SPEC §6.2) — the new ids are reservoir rows INSIDE V; the overlay rows are
        # indexed by the sorted new ids (build_patch / kernel write order); input: E_in_new[row of id]; output: the base logits
        # at the new ids are REPLACED by h @ U_new^T + b (shape stays V). add mode (v1): ids >= V, logits concatenated (V+m).
        self.replace = getattr(self.patch, "mode", "add") == "replace"
        if self.replace:
            self._new_ids_t = torch.tensor(sorted(self.patch.seq_of), dtype=torch.long, device=dev)
            lut = torch.full((self.V,), -1, dtype=torch.long, device=dev)
            lut[self._new_ids_t] = torch.arange(m, device=dev)
            self._new_lut = lut
        else:
            self._new_lut = None
        self.ptok = PatchedTokenizer(self.hf, self.patch)

    def _apply_body_deltas(self, deltas: dict) -> None:
        for i, meta in enumerate(self.manifest.get("body_deltas", [])):
            module, attr, full = resolve_torch_param(self.model, meta["tensor"])
            idx = np.asarray(deltas[f"indices_{i}"], dtype=np.int64).reshape(-1)
            vals = torch.from_numpy(np.asarray(deltas[f"values_{i}"], dtype=np.float32).reshape(-1))
            w = getattr(module, attr)
            if idx.size and int(idx.max()) >= w.numel():
                raise ValueError(f"index {int(idx.max())} out of range for {full} (size {w.numel()})")
            wn = w.detach().clone()
            wn.view(-1)[idx] = vals.to(wn.dtype).to(wn.device)
            module._parameters[attr] = torch.nn.Parameter(wn, requires_grad=False)  # rebind: the shared original is untouched
            self.body_paths.append(full)
            self.n_body_changed += int(idx.size)

    # ------------------------------------------------------------------ prompts / decoding
    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return self.patch.replace(super().prompt_ids(messages))

    def expand(self, ids: list[int]) -> list[int]:
        return self.patch.expand(ids)

    def old_decode(self, ids: list[int]) -> str:
        return self.hf.decode(self.expand(list(ids)), skip_special_tokens=False)

    # ------------------------------------------------------------------ forward pieces
    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.m == 0:
            return self.E[x]
        if self._new_lut is not None:  # replace mode: new ids are reservoir rows inside V
            idx = self._new_lut[x]
            emb = self.E[x]
            is_new = idx >= 0
            if bool(is_new.any()):
                emb = torch.where(is_new[..., None], self.E_in_new[idx.clamp(min=0)], emb)
            return emb
        V = self.V  # add mode (v1): new ids >= V
        emb = self.E[x.clamp(max=V - 1)]
        is_new = x >= V
        if bool(is_new.any()):
            new_rows = self.E_in_new[(x - V).clamp(min=0)]
            emb = torch.where(is_new[..., None], new_rows, emb)
        return emb

    @torch.inference_mode()
    def hidden(self, inputs, cache=None):
        x = self._ids(inputs)
        return self.model.model(inputs_embeds=self._embed(x), cache=cache, use_cache=cache is not None).last_hidden_state

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        base = self.model.lm_head(h)  # the base model's exact output path (tied: h @ E^T)
        if self.m == 0:
            return base
        new = (h @ self.U_new.T + self.b_new).to(h.dtype)
        if self.mask_output:
            new = torch.full_like(new, -1e4)
        elif self.disabled:
            new = new + self._dis_mask.to(h.dtype)
        if self._new_lut is not None:  # replace mode: the new rows take over their reservoir columns (shape stays V)
            base.index_copy_(-1, self._new_ids_t, new)
            return base
        return torch.cat([base, new], dim=-1)

    @torch.inference_mode()
    def logits(self, inputs, cache=None):
        return self.logits_from_hidden(self.hidden(inputs, cache=cache))

    # ------------------------------------------------------------------ generation
    @torch.inference_mode()
    def generate(self, prompt: list[int], max_old_tokens: int, stop_ids=None) -> dict:
        stop_ids = self.stop_ids if stop_ids is None else stop_ids
        x = self._ids(prompt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.model(inputs_embeds=self._embed(x), use_cache=True)
        cache = out.cache
        z = self.logits_from_hidden(out.last_hidden_state[:, -1:])
        next_id = int(torch.argmax(z[0, -1].float(), dim=-1))
        torch.cuda.synchronize()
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
            xt = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            out = self.model.model(inputs_embeds=self._embed(xt), cache=cache, use_cache=True)
            z = self.logits_from_hidden(out.last_hidden_state[:, -1:])
            next_id = int(torch.argmax(z[0, -1].float(), dim=-1))
            torch.cuda.synchronize()
            t_decode += time.perf_counter() - t1
        expanded = self.expand(gen)
        text = self.old_decode(expanded)
        return {
            "gen_ids": gen, "expanded_old_ids": expanded, "text": text, "steps": len(gen),
            "n_old": len(expanded), "n_old_reenc": len(self.old_encode(text)), "finish": finish,
            "t_prefill_s": t_prefill, "t_decode_s": t_decode, "prompt_tokens": len(prompt), "max_old_tokens": max_old_tokens,
            "peak_vram_gb": round(self.vram_peak_gb(), 3),
        }
