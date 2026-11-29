"""P18/P19 forward accounting through the module proxies (light: fake module tree, no model)."""
import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import kernel as K  # noqa: E402
import pytest  # noqa: E402

mx = pytest.importorskip("mlx.core", reason="MLX-backend unit test (module proxies); runs on the macOS/MLX host")  # noqa: E402
import mlx.nn as nn  # noqa: E402


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.is_linear = True
        self.lin = nn.Linear(4, 4)

    def __call__(self, x, mask=None, cache=None):
        return self.lin(x)


class FakeInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 4)
        self.layers = [FakeLayer() for _ in range(3)]
        self.norm = nn.RMSNorm(4)

    def __call__(self, inputs=None, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        for l in self.layers:
            h = l(h)
        return self.norm(h)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = FakeInner()  # type: ignore[attr-defined]
        self.args = None

    def __call__(self, inputs, cache=None, input_embeddings=None):
        return self.language_model(inputs, cache, input_embeddings)


def bare(tmp_path):
    k = K.Kernel.__new__(K.Kernel)
    k.fwd = K.ForwardBudget(total=10)
    k._fwd_in_exec = 0
    k._proxy_reg = {}
    k._official_depth = 0
    k._manual_tokens = 0
    k._manual_tokens_this_call = 0
    k._layer_ids = set()
    return k


def test_official_forward_free_and_manual_layer_charged():
    k = bare(None)
    m = FakeModel()
    k._layer_ids = {id(l) for l in m.language_model.layers}
    k.base = type("Eng", (), {"model": m})()
    k._official_ids = {id(m), id(m.language_model)}
    p = k._proxy(m)
    ids = mx.array([[1, 2, 3]])
    _ = p(ids)  # official
    assert k.fwd.used == 0 and k._fwd_in_exec == 0
    h = m.language_model.embed_tokens(ids)
    _ = p.language_model.layers[0](h)  # manual layer call: 3 tokens -> 3/16384 units, no whole unit yet
    assert k.fwd.used == 0 and abs(k.fwd._frac - 3 / 16384) < 1e-9
    # a big manual pass: 16384 tokens -> exactly 1 unit
    big = mx.zeros((1, 16384, 4))
    _ = p.language_model.layers[1](big)
    assert k.fwd.used == 1 and k._fwd_in_exec == 1
    # injected embeddings through the official path are charged
    _ = p.language_model(mx.array([[1, 2]]), None, big[:, :8192, :])
    assert k.fwd.used == 1 and abs(k.fwd._frac - (8192 + 3) / 16384) < 1e-9, (k.fwd.used, k.fwd._frac)  # carries the 3-token residual
    # results of module-returning methods are proxied too (no leak of real modules)
    ch = p.language_model.layers[0].children()
    assert all(isinstance(v, K.ModuleProxy) for v in ch.values())
    lst = p.language_model.layers
    assert all(isinstance(v, K.ModuleProxy) for v in lst)
    # real object is not reachable through the proxy's own attributes
    with pytest.raises(AttributeError):
        getattr(p, "_proxy_reg")


def test_budget_exhaustion_raises_on_manual_pass():
    k = bare(None)
    k.fwd = K.ForwardBudget(total=1)
    m = FakeModel(); k._layer_ids = {id(l) for l in m.language_model.layers}; k.base = type("Eng", (), {"model": m})(); k._official_ids = {id(m), id(m.language_model)}; p = k._proxy(m)
    big = mx.zeros((1, 16384, 4))
    _ = p.language_model.layers[0](big)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        _ = p.language_model.layers[1](big)
    assert k.fwd.left == 0
