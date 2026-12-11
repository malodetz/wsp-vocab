"""P7' Step 3: the closed-form edit rules of tools/edit_export_t3.py on small tensors (no checkpoint loaded)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import edit_export_t3 as E  # noqa: E402


def test_projection_beta1_removes_component_on_selected_columns_only():
    rng = np.random.default_rng(0)
    W = torch.tensor(rng.normal(size=(8, 20)), dtype=torch.float64)
    u = rng.normal(size=8); u /= np.linalg.norm(u)
    cols = np.arange(5)
    Wf, rep = E.apply_edit(W, u, 1.0, cols)
    proj_after = u @ Wf[:, cols].numpy()
    assert np.abs(proj_after).max() < 1e-6 and rep["mean_u_proj_after"] < 1e-6  # fp32 round-off (the edit is applied in fp32)
    assert torch.equal(Wf[:, 5:], W[:, 5:])  # untouched columns
    # beta = 3 overshoots: the component is flipped and scaled by (1 - 3) = -2
    Wf3, _ = E.apply_edit(W, u, 3.0, cols)
    assert np.allclose(u @ Wf3[:, cols].numpy(), -2.0 * (u @ W[:, cols].numpy()), atol=1e-5)


def test_bias_emulation_subtracts_alpha_times_mean():
    W = torch.zeros((4, 3), dtype=torch.float64)
    a = np.array([1.0, 0.0, 0.0, 0.0]); mu = np.array([2.0, -1.0, 0.5])
    Wf, rep = E.apply_bias(W, np.arange(3), a, mu)
    assert np.allclose(Wf[0].numpy(), [-2.0, 1.0, -0.5]) and rep["n_cols"] == 3
    with pytest.raises(AssertionError):
        E.apply_bias(W, np.arange(2), a, mu)


def test_export_with_edits_bias_only_has_no_u(tmp_path, monkeypatch):
    """E3 edits carry alpha_vec / col_means and no 'u' / 'beta' (P64: the exporter looked up 'u' before branching)."""
    man = {"edits": [{"tensor": "model.layers.17.feed_forward.w2.weight", "cols": [2], "alpha_vec": [0.0, 0.0], "col_means": [0.132]}]}
    src_t = tmp_path / "src"; (src_t / "target").mkdir(parents=True)
    W = torch.ones((2, 4), dtype=torch.bfloat16)
    from safetensors.torch import save_file
    save_file({"model.layers.17.feed_forward.w2.weight": W}, str(src_t / "target" / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    (src_t / "target" / "model.safetensors.index.json").write_text('{"weight_map": {"model.layers.17.feed_forward.w2.weight": "model-00001-of-00002.safetensors"}}')
    monkeypatch.setattr(E.X, "t3_model_dir", lambda which: str(src_t / "target"))
    monkeypatch.setattr(E.X, "export", lambda out, rows, untie=False, markov=True: {"ids": [], "disabled": [], "n_changed": 0, "tensors": {}, "untied": untie})
    (tmp_path / "out" / "target").mkdir(parents=True)
    import shutil
    shutil.copy(src_t / "target" / "model-00001-of-00002.safetensors", tmp_path / "out" / "target" / "model-00001-of-00002.safetensors")
    m = E.export_with_edits(tmp_path / "out", {"name": "E3", **man})
    from safetensors import safe_open
    with safe_open(str(tmp_path / "out" / "target" / "model-00001-of-00002.safetensors"), framework="pt") as f:
        W2 = f.get_tensor("model.layers.17.feed_forward.w2.weight")
    assert W2[0, 2].item() == pytest.approx(1.0) and m["p7_edit"]["edits"][0]["bias_only"] is True
