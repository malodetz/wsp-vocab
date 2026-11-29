"""Patched model (SPEC §6): PatchedEngine(patch_dir, share=None) — one facade for all variants and both backends.

The on-disk checkpoint is never modified. The wrapper keeps the new rows *outside* the base model:
  input  : id < V  -> E[id]                (original embedding, read-only)
           id >= V -> E_in_new[id - V]     (m x d table, scope S0: E_in_new == U_new)
  output : logits = concat(h @ E^T, h @ U_new^T + b)      (h = final normalised hidden state)
Scope S2 (pointwise body edits): sparse deltas are applied to an in-memory copy of the affected
tensors when the engine is constructed; the number of changed values is recorded in the manifest.
Identity requirement (SPEC §6.1): with an empty patch the engine reproduces the base model's logits
(exact in bf16) and texts — verified by src/model/identity_test.py.

v2 P0: `PatchedEngine(...)` dispatches on WSP_BACKEND to src/backend/mlx_engine.MLXPatchedEngine (the v1 class,
moved verbatim) or src/backend/torch_engine.TorchPatchedEngine (PyTorch/CUDA). `share=<engine of the same backend>`
builds the module tree over the SAME tensors (one copy of the weights in memory; overlays only, P17).
"""
from __future__ import annotations

import json
from pathlib import Path

from src.model.base import BaseEngine, _impl_for


class PatchedEngine(BaseEngine):
    """Patched view of a model. With `share=<BaseEngine or PatchedEngine>` NO second copy of the weights is loaded:
    the module tree is rebuilt and pointed at the SHARED arrays/tensors, so active memory stays at one copy; only
    the overlays (new rows, bias, sparse body deltas on touched tensors) are additional (P17)."""

    def __new__(cls, patch_dir: Path | str, model_dir: Path | str | None = None, share=None):
        if cls is PatchedEngine:
            from src.backend import current_backend

            # The implementations subclass the BASE engine of their backend, not this facade, so Python would never
            # call __init__ on an instance created here: construct it explicitly (and exactly once).
            return _impl_for(current_backend(), "patched")(patch_dir, model_dir, share=share)
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("PatchedEngine is a facade; construct it directly (backend chosen by WSP_BACKEND)")

    # the attributes every implementation provides (documented here for the readers of kernel.py / probes.py):
    #   model, model_dir, tok, hf, patch_dir, manifest, patch (TokenPatch), scope, m, E, E_in_new, U_new, b_new,
    #   mask_output, disabled (set), new_ids, ptok (PatchedTokenizer), n_body_changed, body_paths
    # methods: prompt_ids, expand, old_decode, hidden, logits_from_hidden, logits, generate


def n_changed_values(patch_dir: Path | str) -> int:
    man = json.loads((Path(patch_dir) / "manifest.json").read_text())
    return int(man.get("n_changed", 0))
