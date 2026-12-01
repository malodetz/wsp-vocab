"""v2 P1' (SPEC §9): the no-train guard on the torch backend — static denials and dynamic stubs (no GPU needed)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import guard  # noqa: E402


def test_static_denies_torch_training_and_solvers():
    cases = ["import torch", "th.optim.Adam(params)", "th.autograd.grad(f, x)", "th.autograd.backward(y)", "th.linalg.lstsq(A, b)", "th.linalg.solve(A, b)",
             "th.linalg.pinv(A)", "th.linalg.inv(A)", "x.requires_grad_(True)", "with th.enable_grad():\n    pass", "th.set_grad_enabled(True)",
             "th.func.jacobian(f, x)", "from torch import nn", "import torch.nn.functional as F"]
    for code in cases:
        v = guard.static_check(code)
        assert v, f"not caught: {code!r}"


def test_static_allows_torch_analysis():
    good = ["th.linalg.svd(A)", "th.linalg.qr(A)", "th.nn.functional.softmax(x, -1)", "h = th.zeros((2, 2048), dtype=th.bfloat16)", "th.topk(z, 5, dim=-1).values"]
    for code in good:
        v = guard.static_check(code)
        assert not v, f"false positive on {code!r}: {v}"


def test_dynamic_stubs_block_torch_namespaces():
    torch = pytest.importorskip("torch")
    # P56: the stubs replace attributes on the REAL torch module; restore them afterwards so later orchestrator-side tests
    # (closed-form reference arms, e.g. tests/test_plausibility_gate.py) are not blocked by a leaked editor sandbox.
    saved = {(m, n): getattr(m, n) for m in (torch, torch.linalg) for n in guard.DENYLIST["denied_attributes"].get("torch" if m is torch else "torch.linalg", []) if hasattr(m, n)}
    try:
        _run_dynamic_stub_test(torch)
    finally:
        for (m, n), v in saved.items():
            setattr(m, n, v)


def _run_dynamic_stub_test(torch):
    stubbed = guard.install_torch_stubs(torch)
    assert "torch.autograd" in stubbed and "torch.linalg.lstsq" in stubbed
    for call in (lambda: torch.autograd.grad(lambda x: x.sum(), torch.zeros(1)), lambda: torch.optim.Adam([torch.zeros(1)]), lambda: torch.linalg.lstsq(torch.zeros(3, 2), torch.zeros(3)), lambda: torch.func.jacobian(lambda x: x.sum(), torch.zeros(1))):
        with pytest.raises(guard.GuardViolation):
            call()
    # what the engine itself needs keeps working
    with torch.inference_mode():
        assert float((torch.ones(2, dtype=torch.bfloat16) @ torch.ones(2, 1, dtype=torch.bfloat16)).sum()) == 2.0
    assert torch.linalg.svd(torch.zeros(2, 2)).U.shape == (2, 2)
