"""Array-ops shim for code that must run on both backends (v2 P0/P1′: src/probes/probes.py, src/guard/kernel.py).

    from src.backend.ops import current_ops
    mx = current_ops()          # object with the mlx.core call shapes used in the code base
    mx.array(ids_list); mx.eval(a, b); mx.logsumexp(z, axis=-1, keepdims=True); mx.exp(p); mx.where(mask, a, b)
    mx.full(shape, v, dtype=...); mx.concatenate([a, b], axis=-1); mx.argmax(x, axis=-1); mx.max(x, axis=-1)
    mx.f32(x) / mx.bf16(x) / mx.cast(x, dtype)   (replaces .astype)
    mx.np(x)                                    (replaces np.array(tensor))
    mx.clear_cache(); mx.F32 / mx.BF16 (dtypes)
torch tensors live on the engine's device (cuda); mlx arrays as before.
"""
from __future__ import annotations


class MlxOps:
    F32 = BF16 = None  # set lazily

    def __init__(self):
        import mlx.core as mx

        self.mx = mx
        self.F32, self.BF16 = mx.float32, mx.bfloat16

    def array(self, x, dtype=None):
        import mlx.core as mx

        return mx.array(x) if dtype is None else mx.array(x).astype(dtype)

    def eval(self, *xs):
        import mlx.core as mx

        mx.eval(*xs)

    def logsumexp(self, x, axis=-1, keepdims=False):
        return self.mx.logsumexp(x, axis=axis, keepdims=keepdims)

    def exp(self, x):
        return self.mx.exp(x)

    def where(self, c, a, b):
        return self.mx.where(c, a, b)

    def zeros_like(self, x):
        return self.mx.zeros_like(x)

    def full(self, shape, v, dtype=None):
        return self.mx.full(shape, v, dtype=dtype or self.mx.float32)

    def concatenate(self, xs, axis=0):
        return self.mx.concatenate(xs, axis=axis)

    def argmax(self, x, axis=-1):
        return self.mx.argmax(x, axis=axis)

    def max(self, x, axis=-1):
        return self.mx.max(x, axis=axis)

    def f32(self, x):
        return x.astype(self.mx.float32)

    def bf16(self, x):
        return x.astype(self.mx.bfloat16)

    def cast(self, x, dtype):
        return x.astype(dtype)

    def np(self, x):
        import numpy as np

        return np.array(x)

    def clear_cache(self):
        self.mx.clear_cache()


class TorchOps:
    def __init__(self, device="cuda"):
        import torch

        self.torch, self.device, self.F32, self.BF16 = torch, device, torch.float32, torch.bfloat16

    def array(self, x, dtype=None):
        t = x if isinstance(x, self.torch.Tensor) else self.torch.as_tensor(x, device=self.device)
        return t.to(dtype) if dtype is not None else t

    def eval(self, *xs):
        self.torch.cuda.synchronize()

    def logsumexp(self, x, axis=-1, keepdims=False):
        return self.torch.logsumexp(x, dim=axis, keepdim=keepdims)

    def exp(self, x):
        return self.torch.exp(x)

    def where(self, c, a, b):
        return self.torch.where(c, a, b)

    def zeros_like(self, x):
        return self.torch.zeros_like(x)

    def full(self, shape, v, dtype=None):
        return self.torch.full(tuple(shape), float(v), dtype=dtype or self.torch.float32, device=self.device)

    def concatenate(self, xs, axis=0):
        return self.torch.cat(list(xs), dim=axis)

    def argmax(self, x, axis=-1):
        return self.torch.argmax(x, dim=axis)

    def max(self, x, axis=-1):
        return self.torch.max(x, dim=axis).values

    def f32(self, x):
        return x.float()

    def bf16(self, x):
        return x.to(self.torch.bfloat16)

    def cast(self, x, dtype):
        return x.to(dtype)

    def np(self, x):
        return x.detach().float().cpu().numpy()

    def clear_cache(self):
        self.torch.cuda.empty_cache()


_OPS = None


def current_ops():
    global _OPS
    if _OPS is None:
        from src.backend import current_backend

        _OPS = TorchOps() if current_backend() == "torch" else MlxOps()
    return _OPS
