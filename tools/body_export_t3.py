"""Export a T3 checkpoint pair (target + drafter) with an editor patch's pointwise body deltas applied (P8' Step 4, D57 of
REPORT §19). The patch format is the body_deltas format of src/guard/kernel.py / src/guard/loop_kernel.py.

  .venv/bin/python tools/body_export_t3.py --out models_v2/t3_export/<name> --patch <patch dir>

<patch dir>/manifest.json  {"body_deltas": [{"tensor": "model.layers.17.feed_forward.w2.weight", "n": k, ...}, ...], "n_changed": ...}
<patch dir>/body_deltas.safetensors   indices_<i> (int32, flat row-major indices into the tensor), values_<i> (float32)
Semantics = the kernel's: W.view(-1)[indices] = values, cast to the tensor's dtype (bf16), applied in order. Transformer-block
weights only (the embedding / head and the drafter are never touched by construction: loop_kernel refuses other tensors; the
exporter refuses them too). Writes <out>/target + <out>/drafter (empty tied export of tools/export_t3.py with the deltas
applied) and <out>/export_manifest.json with sha256 before / after per tensor.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import export_t3 as X  # noqa: E402
from src.backend.serialize import load_arrays  # noqa: E402
from src.model.base import t3_model_dir  # noqa: E402

TENSOR_RULE = re.compile(r"^model\.layers\.\d+\.[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*\.weight$")
VALUE_LIMIT = 600_000  # D57


def apply_body_deltas(W: torch.Tensor, idx: np.ndarray, vals: np.ndarray) -> torch.Tensor:
    """A copy of W with W.view(-1)[idx] = vals (order preserved; the caller guarantees unique indices)."""
    Wf = W.detach().clone()
    flat = Wf.view(-1)
    flat[torch.from_numpy(np.asarray(idx, dtype=np.int64).reshape(-1))] = torch.from_numpy(np.asarray(vals, dtype=np.float32).reshape(-1)).to(Wf.dtype)
    return Wf


def export_body_deltas(out: Path, patch_dir: Path) -> dict:
    man = json.loads((patch_dir / "manifest.json").read_text())
    metas = man["body_deltas"]
    arrays = load_arrays(patch_dir / "body_deltas.safetensors")
    by_tensor: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    total = 0
    for i, m in enumerate(metas):
        t = m["tensor"]
        assert TENSOR_RULE.match(t), f"out-of-scope tensor '{t}' (transformer-block weights only)"
        idx = np.asarray(arrays[f"indices_{i}"]).astype(np.int64).reshape(-1); vals = np.asarray(arrays[f"values_{i}"]).astype(np.float32).reshape(-1)
        assert len(idx) == len(vals) == int(m["n"]) and len(idx) > 0, f"entry {i} inconsistent"
        by_tensor.setdefault(t, []).append((idx, vals)); total += len(idx)
    assert total <= VALUE_LIMIT, f"{total} values > limit {VALUE_LIMIT}"
    src_t = Path(X.t3_model_dir("target"))
    manx = X.export(out, None, untie=False, markov=True)  # empty (tied) export of target + drafter; the drafter is untouched
    manx["p8_body_deltas"] = {"session": man.get("session_id"), "author": man.get("author"), "task": man.get("task"), "n_values": total, "edits": []}
    index = json.loads((src_t / "model.safetensors.index.json").read_text())["weight_map"]
    shard_of = {t: index[t] for t in by_tensor}
    for shard in sorted(set(shard_of.values())):
        sd = X_load(out / "target" / shard)
        changed = False
        for t, entries in by_tensor.items():
            if shard_of[t] != shard:
                continue
            W = sd[t]; before = X.sha(W)
            Wf = W
            n_sel = 0
            for idx, vals in entries:
                Wf = apply_body_deltas(Wf, idx, vals); n_sel += len(idx)
            sd[t] = Wf; changed = True
            manx["tensors"][t] = {"before": before, "after": X.sha(Wf), "n_changed_values": int(n_sel)}
            manx["p8_body_deltas"]["edits"].append({"tensor": t, "n_values": int(n_sel), "entries": len(entries), "shape": list(Wf.shape)})
        if changed:
            save_file(sd, str(out / "target" / shard), metadata={"format": "pt"})
    manx["n_changed"] = sum(v["n_changed_values"] for v in manx["tensors"].values())
    (out / "export_manifest.json").write_text(json.dumps(manx, indent=1))
    return manx


def X_load(path: Path) -> dict:
    from safetensors import safe_open

    sd = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    return sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch", required=True, help="patch directory with manifest.json + body_deltas.safetensors (loop_kernel.write_patch)")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out)
    t0 = time.time()
    man = export_body_deltas(out, (ROOT / a.patch) if not Path(a.patch).is_absolute() else Path(a.patch))
    X.sync_repo()  # P36 / P65: flush the repo filesystem only
    print(json.dumps({"out": str(out), "n_edits": len(man["p8_body_deltas"]["edits"]), "n_changed": man["n_changed"], "elapsed_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
