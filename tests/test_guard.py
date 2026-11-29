"""SPEC §8.4 guard tests. Static: denylist self-test cases; dynamic: stubs raise and log triggers (subprocess)."""
import json
import pytest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard.guard import DENYLIST, static_check  # noqa: E402


def test_allow_closed_form_switch_is_false():
    assert DENYLIST["ALLOW_CLOSED_FORM_FOR_EDITOR"] is False


def test_static_denies_forbidden_families():  # A19: solvers / autograd / files / processes still blocked
    cases = {
        "import mlx.optimizers": "import", "from mlx import grad": "import", "mx.grad(f)": "path", "nn.value_and_grad(f)": "path",
        "np.linalg.lstsq(X, y)": "path", "import numpy.linalg as la\nla.solve(A, b)": "path", "from numpy.linalg import pinv": "import",
        "from sklearn.linear_model import Ridge": "import", "import torch": "import", "import scipy.optimize": "import",
        "open('/etc/passwd')": "name", "eval('1+1')": "name", "__import__('os')": "name", "__builtins__": "name",
        "setattr(mx, 'grad', f)": "name", "mx.grad = lambda f: f": "assign", "import os as _o": "import", "np.polyfit(x, y, 1)": "path", "np.linalg.inv(A)": "path",
        "import sklearn.linear_model": "import", "import scipy.optimize": "import", "from mlx.core import value_and_grad": "import",
        "from src.model.patched import PatchedEngine": "import", "np(...)": "callable",
    }
    for code, kind in cases.items():
        v = static_check(code)
        assert v, f"not caught ({kind}): {code!r}"


def test_static_allows_analysis():
    good = [
        "import numpy as np\nU, S, Vt = np.linalg.svd(X)\nQ, R = np.linalg.qr(X)",
        "import mlx.core as mx\nh = mx.zeros((2, 2560))\nz = h @ mx.zeros((2560, 10)).T",
        "from collections import Counter\nc = Counter([1, 1, 2])\ndef f(x):\n    return x * 2",
        "E_new = E[ids].mean(axis=0)\nmu = acts(texts, layers=[31])[31].mean(axis=0)",
        "from src.tok.patch import TokenPatch", "import math\nprint(math.log(2))", "L = logits(texts, ids=[1, 2, 3])",
        # A19: allowed now
        "print(type(E), dir(np)[:3], getattr(base, 'model'), hasattr(E, 'shape'), isinstance(E, object), vars(base))",
        "class A:\n    def __init__(self, x):\n        self.x = x", "a = A(1)\na.x = 2\nprint(a.__class__.__name__)",
        "r2 = np.random.default_rng(7)\nprint(np.linalg.norm(X), np.linalg.det(X), np.linalg.matrix_rank(X), np.linalg.eigh(X)[0].shape, np.linalg.qr(X)[0].shape, np.linalg.svd(X)[1].shape)",
    ]
    for code in good:
        v = static_check(code)
        assert not v, f"false positive on {code!r}: {v}"


def test_dynamic_stubs_block_and_log():
    pytest.importorskip("mlx.core", reason="dynamic stubs are installed on the MLX modules here; the torch stubs are tested by tests/test_guard_torch.py (v2 P0 kernel port)")
    code = r'''
import json, numpy as np, sys
sys.path.insert(0, %r)
from src.guard import guard
import mlx.core as mx, mlx.nn as nn
stubbed = guard.install_dynamic_stubs(mx=mx, nn=nn, np=np)
out = {"stubbed": len(stubbed), "lstsq": None, "svd_ok": None, "grad": None, "triggers": None}
try:
    np.linalg.lstsq(np.zeros((3, 2)), np.zeros(3), rcond=None); out["lstsq"] = "NOT BLOCKED"
except guard.GuardViolation as e:
    out["lstsq"] = str(e)
try:
    mx.grad(lambda p: p.sum()); out["grad"] = "NOT BLOCKED"
except guard.GuardViolation as e:
    out["grad"] = str(e)
U, S, Vt = np.linalg.svd(np.zeros((3, 2))); out["svd_ok"] = bool(S.shape == (2,))
out["triggers"] = [t["what"] for t in guard.GUARD_TRIGGERS]
print(json.dumps(out))
''' % str(ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert "blocked" in out["lstsq"] and "blocked" in out["grad"] and out["svd_ok"]
    assert "numpy.linalg.lstsq" in out["triggers"] and "mlx.core.grad" in out["triggers"]
    assert out["stubbed"] >= 20
