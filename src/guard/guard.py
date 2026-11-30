"""No-train guard (SPEC §1.1, §8.4). Two lines of defence for code that runs inside the editor kernel:

  static  : AST scan of the submitted code against src/guard/denylist.json (imports allow-listed; denied
            names / attributes / dotted call paths; dunder access; attribute assignment).
  dynamic : the denied callables are replaced by raisers on the real module objects of the kernel process.

The guard never applies to src/baselines/ridge.py, which the orchestrator runs in a separate process.
ALLOW_CLOSED_FORM_FOR_EDITOR is read from the denylist; only the user may change it (SPEC §1.1).
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DENYLIST = json.loads((Path(__file__).parent / "denylist.json").read_text())
ALLOW_CLOSED_FORM_FOR_EDITOR = bool(DENYLIST.get("ALLOW_CLOSED_FORM_FOR_EDITOR", False))
GUARD_TRIGGERS: list[dict] = []

ALIAS = {"np": "numpy", "numpy": "numpy", "mx": "mlx.core", "mlx": "mlx", "nn": "mlx.nn", "npl": "numpy.linalg", "th": "torch"}  # v2: `th` is the torch module in the kernel namespace
ALLOWED_BUILTINS = [
    "len", "range", "enumerate", "zip", "map", "filter", "list", "tuple", "dict", "set", "frozenset", "int", "float", "str", "bool",
    "sum", "min", "max", "abs", "round", "sorted", "reversed", "any", "all", "print", "None", "True", "False", "NotImplemented",
    "Exception", "ValueError", "TypeError", "RuntimeError", "AssertionError", "ArithmeticError", "OverflowError", "ZeroDivisionError", "FloatingPointError",
    "IndexError", "KeyError", "StopIteration", "iter", "next", "slice", "divmod", "pow", "complex", "callable", "repr", "hasattr", "isinstance",
    # A19 (amendment v1.4): introspection helpers and class primitives are allowed in the kernel
    "type", "dir", "help", "getattr", "vars", "object", "super", "classmethod", "staticmethod", "property", "issubclass", "id", "hash", "format",
]


class GuardViolation(RuntimeError):
    pass


def _dotted(node: ast.AST) -> str | None:
    """Name / Attribute chain -> dotted string (None if the root is not a plain Name)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def static_check(code: str) -> list[str]:
    """Return a list of violations (empty = pass)."""
    if not ALLOW_CLOSED_FORM_FOR_EDITOR:
        pass  # solvers stay in the deny list; nothing to relax
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    v: list[str] = []
    dl = DENYLIST
    denied_names = set(dl["denied_names"])
    denied_callable = set(dl["denied_callable_names"])
    name_re = re.compile(dl["denied_name_regex"])
    attr_re = re.compile(dl["denied_attribute_regex"])
    subs = tuple(s for s in dl["denied_attribute_substrings"] if s)
    imp = dl["import_allowlist"]
    # pass 1: import aliases (import numpy.linalg as la -> la.solve == numpy.linalg.solve)
    aliases: dict[str, str] = dict(ALIAS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                if a.name != "*":
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                full = a.name
                if root not in imp["modules"] and full not in imp["from_modules"]:
                    v.append(f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod not in imp["from_modules"] and root not in imp["from_modules"]:
                v.append(f"import from '{mod}' is not allowed")
            else:
                if mod == "mlx.core":
                    allowed = set(imp["mlx_core_names"])
                elif mod == "mlx.nn":
                    allowed = set(imp["mlx_nn_names"])
                elif mod == "src.tok.patch":
                    allowed = {"TokenPatch", "PatchedTokenizer"}
                elif mod == "src.eval.prompts":
                    allowed = {"lcb_messages", "question_template", "extract_code_openai_chat"}
                else:
                    allowed = None
                for a in node.names:
                    if a.name == "*":
                        v.append(f"'from {mod} import *' is not allowed")
                        continue
                    if allowed is not None and a.name not in allowed:
                        v.append(f"'{a.name}' is not an allowed name from '{mod}'")
                    if a.name in denied_names or any(s in a.name for s in subs) or name_re.match(a.name):
                        v.append(f"import of denied name '{a.name}' from '{mod}'")
        elif isinstance(node, ast.Name):
            if node.id in denied_names:
                v.append(f"use of denied name '{node.id}'")
            elif name_re.match(node.id):
                v.append(f"dunder name '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in denied_names or attr_re.match(node.attr):
                v.append(f"dunder/denied attribute '{node.attr}' is not allowed")
            if any(s in node.attr for s in subs):
                v.append(f"denied attribute '{node.attr}'")
            chain = _dotted(node)
            if chain:
                parts = chain.split(".")
                if parts[0] in aliases:
                    canon = aliases[parts[0]] + ("" if len(parts) == 1 else "." + ".".join(parts[1:]))
                else:
                    canon = chain
                for modpath, names in dl["denied_attributes"].items():
                    if canon == f"{modpath}.{parts[-1]}" and parts[-1] in names:
                        v.append(f"denied call path '{chain}' (= {canon})")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id in denied_callable:
                    v.append(f"calling preloaded object '{f.id}' is not allowed")
                if f.id in aliases:
                    canon = aliases[f.id]
                    for modpath, names in dl["denied_attributes"].items():
                        if canon == f"{modpath}.{canon.split('.')[-1]}" and canon.split('.')[-1] in names:
                            v.append(f"denied call '{f.id}' (= {canon})")
            if isinstance(f, ast.Attribute) and f.attr in denied_callable:
                v.append(f"calling '{f.attr}' is not allowed")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            protected = set(dl.get("protected_roots", []))
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Attribute):
                        chain = _dotted(sub) or sub.attr
                        root = chain.split(".")[0]
                        if root in protected:
                            v.append(f"attribute assignment '{chain}' on a preloaded object is not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            pass  # A19: class and function definitions (incl. dunder methods) are allowed
    return v


# ----------------------------------------------------------------------------- dynamic stubs
class _BlockedNamespace:
    """Any attribute access or call raises."""
    def __init__(self, name): self.__name = name
    def _trip(self, what):
        GUARD_TRIGGERS.append({"t": time.time(), "what": f"{self.__name}.{what}"})
        raise GuardViolation(f"'{self.__name}.{what}' is blocked by the no-train guard (SPEC 1.1)")
    def __getattr__(self, item): self._trip(item)
    def __call__(self, *a, **k): self._trip("()")


def _raiser(name):
    def _f(*a, **k):
        GUARD_TRIGGERS.append({"t": time.time(), "what": name})
        raise GuardViolation(f"'{name}' is blocked by the no-train guard (SPEC 1.1)")
    _f.__name__ = "BLOCKED_" + name.replace(".", "_")
    return _f


TORCH_STUBBED = ["torch.autograd", "torch.optim", "torch.func", "torch.grad", "torch.backward", "torch.enable_grad", "torch.set_grad_enabled",
                 "torch.linalg.lstsq", "torch.linalg.pinv", "torch.linalg.solve", "torch.linalg.tensorsolve", "torch.linalg.tensorinv", "torch.linalg.inv"]


def install_torch_stubs(torch) -> list[str]:
    """v2 P1' (SPEC §9): block autograd / optimizers / func (grad, jacobian, ...) and the torch.linalg solvers on the real module
    (the kernel exposes it to the editor as `th`); the static guard also denies the names. inference_mode / no_grad remain
    usable by the kernel itself (it calls them before the editor's code runs)."""
    mods = {"torch": torch, "torch.linalg": torch.linalg}
    # note: set_grad_enabled / enable_grad are NOT stubbed dynamically: torch.inference_mode() itself calls
    # torch.set_grad_enabled, and the engine's forwards run under inference_mode; the static guard denies editor code
    dynamic_only = {"set_grad_enabled", "enable_grad"}
    for modpath, names in DENYLIST["denied_attributes"].items():
        mod = mods.get(modpath)
        if mod is None:
            continue
        for n in names:
            if n in dynamic_only:
                continue
            try:
                setattr(mod, n, _BlockedNamespace(f"{modpath}.{n}") if n in ("autograd", "optim", "func") else _raiser(f"{modpath}.{n}"))
            except Exception:  # noqa: BLE001  (read-only attributes are still caught statically)
                pass
    return list(TORCH_STUBBED)


def install_dynamic_stubs(mx=None, nn=None, np=None) -> list[str]:
    """Replace denied callables on the real module objects. Returns the list of stubbed names."""
    stubbed = []
    mods = {}
    if mx is not None:
        mods["mlx.core"] = mx
        if nn is not None:
            mods["mlx.nn"] = nn
            try:
                import mlx as _mlx
                mods["mlx"] = _mlx
            except Exception:
                pass
    if np is not None:
        mods["numpy"] = np
        mods["numpy.linalg"] = np.linalg
        mods["numpy.random"] = np.random
    for modpath, names in DENYLIST["denied_attributes"].items():
        mod = mods.get(modpath)
        if mod is None:
            continue
        for n in names:
            if n == "optimizers":
                setattr(mod, n, _BlockedNamespace(f"{modpath}.{n}"))
            else:
                setattr(mod, n, _raiser(f"{modpath}.{n}"))
            stubbed.append(f"{modpath}.{n}")
    if ALLOW_CLOSED_FORM_FOR_EDITOR:
        raise RuntimeError("ALLOW_CLOSED_FORM_FOR_EDITOR=true is not implemented in the kernel yet; the user must request it explicitly")
    return stubbed


def make_builtins(print_fn=print) -> dict:
    import builtins

    def _print(*args, sep=" ", end="\n", file=None, flush=False):
        print_fn(sep.join(str(a) for a in args) + end)

    b = {n: getattr(builtins, n) for n in ALLOWED_BUILTINS if hasattr(builtins, n)}
    b["print"] = _print
    b["__build_class__"] = _raiser("builtins.__build_class__")  # class statements cannot execute
    return b


def selftest() -> None:
    bad = [
        "import mlx.optimizers", "from mlx import grad", "import torch", "mx.value_and_grad(lambda p: 0)",
        "np.linalg.lstsq(X, y)", "import numpy.linalg as la; la.solve(A, b)", "from sklearn.linear_model import Ridge",
        "open('/etc/passwd')", "eval('1+1')", "__import__('os')", "mx.grad(f)", "nn.value_and_grad(f)",
        "np.polyfit(x, y, 1)", "mx.grad = lambda f: f", "import scipy.optimize", "from src.model.patched import PatchedEngine",
        "np.linalg.inv(A)", "np.linalg.pinv(A)", "from sklearn.linear_model import Ridge as R", "__builtins__", "exec('1')",
        "import subprocess", "import socket", "import os", "import os as _o", "setattr(mx, 'grad', f)", "base.model.model.embed_tokens.weight = mx.zeros((1,1))", "mx.grad = f",
        "import mlx.optimizers as opt", "from mlx.core import value_and_grad", "np.linalg.solve(A, b)",
    ]
    good = [
        "import numpy as np\nX = np.zeros((3,3))\nU, S, Vt = np.linalg.svd(X)",
        "import mlx.core as mx\nh = mx.zeros((2, 2560))\nz = h @ mx.zeros((2560, 10)).T",
        "from collections import Counter\nc = Counter([1,1,2])",
        "def f(x):\n    return x * 2",
        "E_new = E[ids].mean(axis=0)",
        "import math\nprint(math.log(2))",
        "from src.tok.patch import TokenPatch",
        "mu = acts(texts, layers=[31])[31].mean(axis=0)",
        "class A:\n    def __init__(self, x):\n        self.x = x\n    def f(self): return type(self).__name__",
        "print(type(E), dir(np.linalg)[:5], getattr(base, 'model'), vars(A(1)), hasattr(E, 'shape'), isinstance(E, object))",
        "rng2 = np.random.default_rng(123)\nU, S, Vt = np.linalg.svd(X)\nprint(np.linalg.norm(X), np.linalg.det(np.eye(3)), np.linalg.matrix_rank(X), np.linalg.eigh(np.eye(2))[0].shape, np.linalg.qr(X)[0].shape)",
        "a = A(1)\na.x = 2\na.y = [1, 2]\nprint(a.__class__.__name__, a.__dict__)",
    ]
    for c in bad:
        v = static_check(c)
        assert v, f"NOT caught: {c!r}"
    for c in good:
        v = static_check(c)
        assert not v, f"false positive on {c!r}: {v}"
    print("guard selftest ok:", len(bad), "bad caught,", len(good), "good passed")


if __name__ == "__main__":
    selftest()
