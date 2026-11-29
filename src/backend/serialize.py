"""Backend-neutral safetensors I/O (v2 P0): patch files written on one backend load on the other.

Standard safetensors files (header dtype BF16 / F32) — MLX writes them with mx.save_safetensors, torch with
safetensors.torch.save_file; both readers (mx.load, safetensors.safe_open) accept either file. Arrays are passed as
numpy (float32); bfloat16 keys are rounded here so the file content does not depend on the backend beyond the
bf16 rounding rule (round-to-nearest-even on both).
"""
from __future__ import annotations

from pathlib import Path

from src.backend import current_backend

BF16 = "bf16"


def save_arrays(path: Path | str, arrays: dict[str, "object"], dtypes: dict[str, str] | None = None) -> Path:
    """arrays: {name: numpy float32/array}; dtypes: {name: 'bf16' | 'f32'} (default f32)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtypes = dtypes or {}
    from src.backend import current_backend

    if current_backend() == "torch":
        import torch
        from safetensors.torch import save_file

        out = {}
        for k, a in arrays.items():
            t = torch.from_numpy(a) if hasattr(a, "__array__") and not isinstance(a, torch.Tensor) else a
            out[k] = t.to(torch.int32 if dtypes.get(k) == "i32" else torch.bfloat16 if dtypes.get(k) == BF16 else torch.float32).contiguous()
        save_file(out, str(path), metadata={"format": "pt"})
    else:
        import mlx.core as mx

        out = {k: mx.array(a).astype(mx.int32 if dtypes.get(k) == "i32" else mx.bfloat16 if dtypes.get(k) == BF16 else mx.float32) for k, a in arrays.items()}
        mx.save_safetensors(str(path), out)
    return path


def load_arrays(path: Path | str) -> dict[str, "object"]:
    """-> numpy float32 arrays (backend-independent view of a patch file; safetensors' numpy reader has no bf16)."""
    import numpy as np

    path = str(path)
    if not Path(path).exists():
        return {}
    if current_backend() == "torch":
        from safetensors import safe_open

        out = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                out[k] = t.numpy() if not t.is_floating_point() else t.float().numpy()  # int32 indices stay exact
        return out
    import mlx.core as mx

    return {k: np.array(v.astype(mx.float32)) for k, v in mx.load(path).items()}


def to_numpy(x) -> "object":
    """backend tensor (mlx or torch, any dtype) -> float32 numpy copy."""
    import numpy as np

    if hasattr(x, "detach"):  # torch
        return x.detach().float().cpu().numpy()
    import mlx.core as mx

    return np.array(x.astype(mx.float32))
