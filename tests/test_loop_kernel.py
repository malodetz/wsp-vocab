"""P8' Step 4 (D57): the CPU-only loop-edit kernel (src/guard/loop_kernel.py) without a sandbox and without a GPU — the patch
writer and its limits, the no-train guard on exec, the screen-check accounting (pending -> eval_screen -> charged), submit."""
from __future__ import annotations

import json
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.guard import guard  # noqa: E402
from src.guard import loop_kernel as LK  # noqa: E402


@pytest.fixture(scope="module")
def k():
    sid = f"test_loop_{int(time.time() * 1000)}"
    kern = LK.LoopKernel(Namespace(session=sid, check_budget=2, time_limit_min=30))
    yield kern
    shutil.rmtree(ROOT / "sessions" / sid, ignore_errors=True)


def cols_of(shape, c0=64):
    n_in = shape[1]
    return np.concatenate([np.arange(c0, c0 + 4) + j * n_in for j in range(shape[0])])  # 4 full columns = 4 x n_in... (row-major flat index of W[r, c] = r * n_in + c)


def test_catalogue_and_weights(k):
    assert "model.layers.17.feed_forward.w2.weight" in k.catalogue and "model.embed_tokens.weight" not in k.catalogue
    assert "lm_head.weight" not in " ".join(k.catalogue) and all(LK.TENSOR_RULE.match(n) for n in k.catalogue)
    W = k._weights("model.layers.17.feed_forward.w2.weight")
    assert W.shape == (2048, 10752) and W.dtype == np.float32
    with pytest.raises(guard.GuardViolation):
        k._weights("model.embed_tokens.weight")
    assert set(k.loop_info) == {"step1", "step2", "drafter"} and k.loop_info["drafter"]["target_layer_ids"] == [2, 9, 17, 21, 27]
    assert k.screen_info["reference_A0"]["n"] == 48 and k.screen_info["reference_A0"]["pass"] > 0


def test_write_patch_limit_scope_and_files(k):
    r = k.ns["write_patch"]("p_ok", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": [0, 1, 2], "values": [0.0, 1.0, -1.0]}])
    assert r["values_changed"] == 3 and (ROOT / "sessions" / k.session_id / "sandbox/p_ok/body_deltas.safetensors").exists()
    man = json.loads((Path(r["patch_dir"]) / "manifest.json").read_text())
    assert man["n_changed"] == 3 and man["body_deltas"][0]["tensor"].endswith("w2.weight") and man["value_limit"] == LK.VALUE_LIMIT == 600_000
    # the reference geometry (4 writers x 64 columns x 2,048 rows = 524,288 values) fits the limit; one value more does not
    n_in = k.catalogue["model.layers.17.feed_forward.w2.weight"][1]
    idx = np.arange(LK.VALUE_LIMIT) % (2048 * n_in)
    assert np.unique(idx).size == LK.VALUE_LIMIT
    k.ns["write_patch"]("p_limit", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": idx.tolist(), "values": [0.0] * LK.VALUE_LIMIT}])
    with pytest.raises(guard.GuardViolation, match="limit"):
        k.ns["write_patch"]("p_over", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": idx.tolist() + [999_999_999 % (2048 * n_in) if False else int(np.unique(idx).size)], "values": [0.0] * (LK.VALUE_LIMIT + 1)}])
    with pytest.raises(guard.GuardViolation, match="out-of-scope|catalogue"):
        k.ns["write_patch"]("p_emb", [{"tensor": "model.embed_tokens.weight", "indices": [0], "values": [0.0]}])
    with pytest.raises(guard.GuardViolation, match="duplicate"):
        k.ns["write_patch"]("p_dup", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": [5, 5], "values": [0.0, 1.0]}])
    with pytest.raises(guard.GuardViolation, match="out of range"):
        k.ns["write_patch"]("p_range", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": [2048 * 10752], "values": [0.0]}])
    with pytest.raises(guard.GuardViolation, match="inside the sandbox"):
        k.ns["write_patch"]("../escape", [{"tensor": "model.layers.17.feed_forward.w2.weight", "indices": [0], "values": [0.0]}])


def test_exec_guard_and_namespace(k):
    r = k.do_exec("import numpy as np\nW = weights('model.layers.18.conv.out_proj.weight')\nprint(W.shape, float(W[:, :3].sum()))\nprint(list(loop_info['step2']['u_L'])[:3])")
    assert r["ok"] and "(2048, 2048)" in r["stdout"] and "embed" in r["stdout"], r
    r = k.do_exec("import numpy as np\nx = np.linalg.lstsq(np.ones((3, 2)), np.ones(3), rcond=None)")
    assert not r["ok"] and "guard" in r["error"]
    r = k.do_exec("import os")
    assert not r["ok"] and "import" in r["error"]
    r = k.do_exec("open('/etc/passwd')")
    assert not r["ok"]
    r = k.do_exec("import numpy as np\nW = weights('model.layers.18.conv.out_proj.weight')\nW[:, 0] = 0.0\nprint('copies are detached: the checkpoint is read-only')")  # weights() returns a copy
    assert r["ok"]


def test_screen_check_accounting_and_submit(k):
    k.checks_left = k.check_budget = 1
    k.do_exec("p = write_patch('p1', edits=[{'tensor': 'model.layers.18.conv.out_proj.weight', 'indices': [0, 1], 'values': [0.0, 0.0]}])")
    bad = k.do_check("nope", "screen")
    assert not bad["ok"] and bad["checks_left"] == 1
    bad = k.do_check("p1", "probe")
    assert not bad["ok"] and "screen" in bad["error"]
    r = k.do_check("p1", "screen")
    assert r["ok"] and r["pending_eval"] and r["checks_left"] == 1 and (Path(r["check_dir"]) / "patch/body_deltas.safetensors").exists()
    assert not k.do_check("p1", "screen")["ok"]  # one pending check at a time
    # the orchestrator side scores it (tools/loop_screen.sh writes screen_score.json)
    sc = {"ok": True, "n": 48, "pass": 26, "forwards_per_solve": 4000.0, "loop_share_loopers": 0.2, "tau_pooled": 4.8, "truncated": 10, "reference": {"pass": 27}}
    (Path(r["check_dir"]) / "screen_score.json").write_text(json.dumps(sc))
    e = k.do_eval_screen(r["check_dir"])
    assert e["ok"] and e["checks_left"] == 0 and e["metrics"]["pass"] == 26 and e["destructive"] is False
    assert k.last_screen_ok_patch[0].endswith("patch")
    assert "budget exhausted" in k.do_check("p1", "screen")["error"]
    s = k.do_submit("p1")
    assert s["ok"] and (ROOT / "sessions" / k.session_id / "patch/manifest.json").exists() and s["body_values_changed"] == 2
    # a failed screen (no score file / ok:false) is never charged
    k.checks_left = 1
    r = k.do_check("p1", "screen")
    assert "NOT charged" in k.do_eval_screen(r["check_dir"])["error"] and k.checks_left == 1
    (Path(r["check_dir"]) / "screen_score.json").write_text(json.dumps({"ok": False, "error": "server failed"}))
    e = k.do_eval_screen(r["check_dir"])
    assert not e["ok"] and k.checks_left == 1
    # a destructive screen (pass < reference - 2) is charged but never auto-submitted
    r = k.do_check("p1", "screen")
    (Path(r["check_dir"]) / "screen_score.json").write_text(json.dumps({**sc, "pass": 24}))
    e = k.do_eval_screen(r["check_dir"])
    assert e["ok"] and e["destructive"] is True and k.last_screen_bad_patch is not None
    st = k.do_submit("p1", notes_path=None)
    assert st["ok"]
