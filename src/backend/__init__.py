"""Backend selection (SPEC v2 §8, P0): one place that decides whether the model code runs on MLX (macOS) or torch/CUDA.

    WSP_BACKEND=torch|mlx   forces a backend (must be importable on the host)
    default                 mlx on Darwin (the v1/Mac path stays the default there), torch everywhere else

Module-level constants only; importing this package imports neither mlx nor torch.
"""
from __future__ import annotations

import os
import sys

BACKENDS = ("mlx", "torch")


def current_backend() -> str:
    b = os.environ.get("WSP_BACKEND", "").strip().lower()
    if b:
        if b not in BACKENDS:
            raise ValueError(f"WSP_BACKEND={b!r} is not one of {BACKENDS}")
        return b
    return "mlx" if sys.platform == "darwin" else "torch"
