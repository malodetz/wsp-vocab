"""Base model access (read-only) + the "old tokenizer" used for all token counting.

The checkpoint is never written to. All constants below were measured by src/model/facts.py (runs/e0_facts/facts.json)
on Qwen/Qwen3.5-4B @ HF revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a (v1 E0.1).

v2 P0 backend layer: `BaseEngine(...)` dispatches on WSP_BACKEND (mlx on Darwin by default, torch elsewhere) to
src/backend/mlx_engine.py (the v1 MLX code, moved verbatim) or src/backend/torch_engine.py (PyTorch/CUDA port).
Importing this module imports neither mlx nor torch.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen35-4b-bf16"   # v1 MLX-converted text backbone (macOS path, models/ is gitignored)
HF_REPO = "Qwen/Qwen3.5-4B"                       # v2 torch path: the original HF checkpoint (VLM; only the text backbone is loaded)
HF_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # = runs/e0_convert/base_sha256.txt; pinned so v1 numbers stay comparable

V = 248_320          # embedding rows (v1 add-rows mode: new tokens get IDs V, V+1, ...; v2 default: replace reservoir rows)
D = 2_560            # hidden size
USED_IDS = 248_070   # 248,044 BPE + 26 added tokens; IDs >= USED_IDS are padding rows
FIRST_ADDED_ID = 248_044            # IDs >= FIRST_ADDED_ID are added tokens (hard boundaries for the patch)
EOS_ID = 248_046                    # <|im_end|>
PAD_ID = 248_044                    # <|endoftext|>
STOP_IDS = {EOS_ID, PAD_ID}
REASONING_FLAG = "enable_thinking"  # chat-template flag verified at E0.2

# MLX weight path of the tied embedding inside the converted model (see facts.py 3.4.2); torch path: model.model.embed_tokens.weight
EMBED_PATH = "language_model.model.embed_tokens.weight"


def _impl_for(backend: str, kind: str):
    """backend -> implementation class. Imports happen here so that a host without mlx (or torch) can still import
    src.model.base for its constants."""
    if backend == "torch":
        from src.backend import torch_engine

        return torch_engine.TorchBaseEngine if kind == "base" else torch_engine.TorchPatchedEngine
    if backend == "mlx":
        from src.backend import mlx_engine

        return mlx_engine.MLXBaseEngine if kind == "base" else mlx_engine.MLXPatchedEngine
    raise ValueError(f"unknown backend {backend!r}")


class BaseEngine:
    """Original model + original tokenizer. Identity reference for every patched engine.

    Interface (identical on both backends):
        prompt_ids(messages) -> list[int]           chat template, enable_thinking=False
        old_encode(text) / old_decode(ids)          the ORIGINAL tokenizer (counting, decoding)
        logits(inputs, cache=None)                  (1, T, V) logits in the model dtype (bf16); inputs = model-side ids
        hidden(inputs, cache=None)                  final normalised hidden states (what the output matrix multiplies)
        expand(ids)                                 model-side ids -> old ids (identity here)
        generate(prompt, max_old_tokens, stop_ids)  greedy dict (gen_ids, text, steps, finish, timings, ...)
        model_dir, hf (tokenizers.Tokenizer), tok (the HF/MLX tokenizer with apply_chat_template)
    `BaseEngine(model_dir)` builds the implementation selected by WSP_BACKEND (src/backend/__init__.py)."""

    def __new__(cls, *args, **kwargs):
        if cls is BaseEngine:
            from src.backend import current_backend

            # create the implementation instance WITHOUT initialising it: Python then calls Impl.__init__ exactly once
            # (returning an already-initialised instance here would make Python call __init__ a second time -> two models)
            return super().__new__(_impl_for(current_backend(), "base"))
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("BaseEngine is a facade; construct it directly (backend chosen by WSP_BACKEND)")

    # ---- the interface every backend implements ------------------------------------------------
    def prompt_ids(self, messages: list[dict]) -> list[int]:
        raise NotImplementedError

    def old_encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def old_decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def logits(self, inputs, cache=None):
        raise NotImplementedError

    def hidden(self, inputs, cache=None):
        raise NotImplementedError

    def expand(self, ids: list[int]) -> list[int]:
        return list(ids)

    def generate(self, prompt: list[int], max_old_tokens: int, stop_ids=STOP_IDS) -> dict:
        raise NotImplementedError


def base_sha256() -> str:
    """sha256 of the v1 MLX-converted base weights (two shards); the torch path additionally records the HF revision."""
    for line in (ROOT / "runs" / "e0_convert" / "base_sha256.txt").read_text().splitlines():
        if line.startswith("base_sha256="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("base_sha256 not found")


def tokenizer_dir() -> Path:
    """Directory holding tokenizer.json. Same file on both backends (v1 fetched it from the same HF revision:
    sha256 5f9e4d49…): the MLX model directory on macOS, the pinned HF snapshot on the torch path."""
    from src.backend import current_backend

    if current_backend() == "mlx" and (MODEL_DIR / "tokenizer.json").exists():
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(HF_REPO, revision=HF_REVISION, local_files_only=True))
    except Exception:  # noqa: BLE001  (offline / not cached: fall back to the v1 directory if present)
        if (MODEL_DIR / "tokenizer.json").exists():
            return MODEL_DIR
        raise
