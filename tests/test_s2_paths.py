"""P24: list-aware tree helpers, tensor-path normalisation, and PatchedEngine body deltas on a fake module tree (CPU)."""
import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.tree_utils import tree_get, tree_set, resolve_tensor_path  # noqa: E402
import pytest  # noqa: E402

mx = pytest.importorskip("mlx.core", reason="MLX-backend unit test (fake MLX module tree); runs on the macOS/MLX host")  # noqa: E402
import mlx.nn as nn  # noqa: E402
from src.model.patched import PatchedEngine  # noqa: E402
from src.model import patched as P  # noqa: E402


def test_tree_set_handles_lists_and_shares_untoched_branches():
    t = {"a": {"b": [{"w": mx.zeros(2)}, {"w": mx.ones(2)}]}}
    t2 = tree_set(t, "a.b.1.w".split("."), mx.full((2,), 9.0))
    assert tree_get(t2, "a.b.1.w".split("."))[0] == 9 and tree_get(t, "a.b.1.w".split("."))[0] == 1
    assert t2["a"] is not t["a"] and t2["a"]["b"] is not t["a"]["b"] and t2["a"]["b"][0] is t["a"]["b"][0]  # untouched module shared


def test_resolve_tensor_path_accepts_short_forms():
    tree = {"language_model": {"model": {"layers": [{"ln": mx.zeros(2)}]}}}
    assert resolve_tensor_path(tree, "language_model.model.layers.0.ln") == "language_model.model.layers.0.ln"
    assert resolve_tensor_path(tree, "model.layers.0.ln") == "language_model.model.layers.0.ln"
    assert resolve_tensor_path(tree, "layers.0.ln") == "language_model.layers.0.ln" or resolve_tensor_path(tree, "layers.0.ln").endswith("layers.0.ln")
    with pytest.raises(ValueError, match="valid forms"):
        resolve_tensor_path(tree, "nope.weight")


def _fake_engine():
    class Eng(PatchedEngine):
        def __init__(self):  # bypass model loading
            self.manifest = {"body_deltas": [{"tensor": "language_model.model.layers.0.ln.weight", "n": 2}]}
            self.body_paths = []; self.n_body_changed = 0
            inner = nn.Module(); inner.ln = nn.RMSNorm(4)
            m = nn.Module(); m.layers = [inner]
            lm = nn.Module(); lm.model = m
            top = nn.Module(); top.language_model = lm
            self.model = top
    return Eng()


def test_patched_engine_body_deltas_on_list_tree():
    eng = _fake_engine()
    before = [float(x) for x in eng.model.language_model.model.layers[0].ln.weight]
    deltas = {"indices_0": mx.array([0, 1], dtype=mx.uint32), "values_0": mx.array([5.0, 6.0], dtype=mx.float32)}
    eng._apply_body_deltas(deltas)
    after = [float(x) for x in eng.model.language_model.model.layers[0].ln.weight]
    assert after[:2] == [5.0, 6.0] and eng.n_body_changed == 2 and eng.body_paths == ["language_model.model.layers.0.ln.weight"]
    assert before != after
