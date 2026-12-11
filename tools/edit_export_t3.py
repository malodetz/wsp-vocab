"""P7' (SPEC §8 amendment 2026-12-11, Step 3): export a T3 target checkpoint with closed-form loop-breaking edits applied
to writer matrices (body edits; the embedding / head / drafter are untouched -> the TIED export is used and the original
drafter checkpoint is served as is).

  .venv/bin/python tools/edit_export_t3.py --out models_v2/t3_export/<name> --edit <edit.json>

edit.json = {"name": ..., "edits": [{"tensor": "model.layers.15.feed_forward.w2.weight",
                                     "u": [D floats] | "u_file": "path.npy",         # unit direction in the OUTPUT space (residual)
                                     "beta": 3.0,                                        # W[:, c] <- W[:, c] - beta * u * (u . W[:, c])
                                     "cols": "all" | [channel indices] | {"top": 64, "score_file": ..., } (resolved by the caller; here: list or "all")
                                     "alpha_vec": optional [D floats]  # E3 bias emulation: W[:, c] <- W[:, c] - alpha_vec * mean_c (per column)
                                     "col_means": optional [len(cols) floats] # for E3: the per-channel means of the near-constant channels
                                    }, ...],
                  "note": ...}
Edit rule per selected column c (W is (out=D, in=n_chan), W[:, c] is what channel c writes into the residual):
  E1/E2 (projection):  W[:, c]  <- W[:, c] - beta * u * (u . W[:, c])          (beta = 1 removes the component along u)
  E3   (bias emulation, no projection): W[:, c] <- W[:, c] - alpha_vec * mean_c  (alpha_vec already carries the scale)
Both can be combined on the same tensor (projection first, then the bias term on the given near-constant channels).
Every tensor is edited in fp32 and cast back to bf16; the manifest records sha256 before/after, the number of changed
values, the cosine between u and the mean removed direction, and the relative Frobenius change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import export_t3 as X  # noqa: E402


def sync_repo() -> None:
    """P36 (flush the dirty page cache of the 5-6 GB export so MemAvailable is real for the watchdog) without P65: a global
    sync waits for every mounted filesystem, and on WSL2 the 9p Windows drives can block it for good."""
    import subprocess

    try:
        subprocess.run(["sync", "-f", str(ROOT)], check=False, timeout=120)
    except Exception:  # noqa: BLE001
        pass


def apply_edit(W: torch.Tensor, u: np.ndarray, beta: float, cols: np.ndarray, alpha_vec: np.ndarray | None = None, col_means: np.ndarray | None = None) -> tuple[torch.Tensor, dict]:
    """W (out, in) fp32. Returns the edited copy and a small report."""
    Wf = W.detach().clone()
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    assert np.isfinite(u).all() and abs(np.linalg.norm(u) - 1) < 1e-3, "u must be a finite unit vector in the output space"
    c = cols
    Wc = Wf[:, c].to(torch.float64).numpy()  # (out, k)
    proj = u @ Wc  # (k,)  = u . W[:, c]
    new = Wc - beta * np.outer(u, proj)
    rep = {"beta": beta, "n_cols": int(len(c)), "cols_min": int(c.min()), "cols_max": int(c.max()),
           "mean_abs_proj_before": float(np.abs(proj).mean()), "max_abs_proj_before": float(np.abs(proj).max()),
           "rel_frobenius_change": float(np.linalg.norm(new - Wc) / (np.linalg.norm(Wc) + 1e-12)),
           "col_norm_mean_before": float(np.linalg.norm(Wc, axis=0).mean()), "col_norm_mean_after": float(np.linalg.norm(new, axis=0).mean())}
    if alpha_vec is not None and col_means is not None:
        a = np.asarray(alpha_vec, dtype=np.float64).reshape(-1); mu = np.asarray(col_means, dtype=np.float64).reshape(-1)
        assert len(mu) == len(c), "col_means must have one value per selected column"
        bias_term = np.outer(a, mu)
        new = new - bias_term
        rep["bias_term_norm_mean"] = float(np.linalg.norm(bias_term, axis=0).mean())
        rep["alpha_norm"] = float(np.linalg.norm(a)); rep["col_means_absmean"] = float(np.abs(mu).mean())
    Wf[:, c] = torch.from_numpy(new.astype(np.float32)).to(Wf.dtype)
    rep["n_changed_values"] = int(Wf[:, c].numel())
    rep["mean_u_proj_after"] = float(np.abs(u @ Wf[:, c].to(torch.float64).numpy()).mean())
    return Wf, rep


def apply_bias(W: torch.Tensor, cols: np.ndarray, alpha_vec: np.ndarray, col_means: np.ndarray) -> tuple[torch.Tensor, dict]:
    """E3 (bias emulation): W[:, c] <- W[:, c] - alpha_vec * mean_c on the selected (near-constant) channels."""
    Wf = W.detach().clone()
    a = np.asarray(alpha_vec, dtype=np.float64).reshape(-1); mu = np.asarray(col_means, dtype=np.float64).reshape(-1)
    assert len(mu) == len(cols), "col_means must have one value per selected column"
    Wc0 = Wf[:, cols].to(torch.float64).numpy()
    Wc = Wc0 - np.outer(a, mu)
    Wf[:, cols] = torch.from_numpy(Wc.astype(np.float32)).to(Wf.dtype)
    rep = {"bias_only": True, "n_cols": int(len(cols)), "alpha_norm": float(np.linalg.norm(a)), "col_means_absmean": float(np.abs(mu).mean()),
           "bias_term_norm_mean": float(np.linalg.norm(np.outer(a, mu), axis=0).mean()),
           "rel_frobenius_change": float(np.linalg.norm(Wc - Wc0) / (np.linalg.norm(Wc0) + 1e-12))}
    return Wf, rep


def export_with_edits(out: Path, edit: dict) -> dict:
    src_t = Path(X.t3_model_dir("target"))
    man = X.export(out, None, untie=False, markov=True)  # empty (tied) export of target + drafter; the drafter is left untouched
    man["p7_edit"] = {"name": edit.get("name"), "note": edit.get("note"), "edits": []}
    by_tensor: dict[str, list[dict]] = {}
    for e in edit["edits"]:
        by_tensor.setdefault(e["tensor"], []).append(e)
    index = json.loads((src_t / "model.safetensors.index.json").read_text())["weight_map"]
    shard_of = {t: index[t] for t in by_tensor}
    for shard in sorted(set(shard_of.values())):
        sd = {}
        with safe_open(str(out / "target" / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        changed = False
        for t, es in by_tensor.items():
            if shard_of[t] != shard:
                continue
            W = sd[t]
            before = X.sha(W)
            Wf = W
            n_sel = 0
            for e in es:
                u = (np.load(ROOT / e["u_file"])["u"] if "u_file" in e else np.asarray(e["u"], dtype=np.float64)) if "beta" in e else None
                n_in = W.shape[1]
                cols = np.arange(n_in) if e.get("cols", "all") == "all" else np.asarray(e["cols"], dtype=np.int64)
                av = np.asarray(e["alpha_vec"], dtype=np.float64) if e.get("alpha_vec") is not None else None
                cm = np.asarray(e["col_means"], dtype=np.float64) if e.get("col_means") is not None else None
                if "beta" in e:  # E1 / E2 projection (optionally followed by the E3 bias term on the selected near-constant channels)
                    Wf, rep = apply_edit(Wf, u, float(e["beta"]), cols, av, cm)
                else:  # E3 alone: W[:, c] <- W[:, c] - alpha_vec * mean_c
                    Wf, rep = apply_bias(Wf, cols, av, cm)
                rep["tensor"] = t
                man["p7_edit"]["edits"].append(rep)
                n_sel += int(len(cols))
            sd[t] = Wf
            changed = True
            man["tensors"][t] = {"before": before, "after": X.sha(Wf), "n_changed_values": int(n_sel * Wf.shape[0])}
        if changed:
            save_file(sd, str(out / "target" / shard), metadata={"format": "pt"})
    man["n_changed"] = sum(v["n_changed_values"] for v in man["tensors"].values())
    (out / "export_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--edit", required=True, help="edit.json (see module docstring)")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    edit = json.loads(Path(args.edit).read_text())
    t0 = time.time()
    man = export_with_edits(out, edit)
    sync_repo()  # P36 / P65: flush the repo filesystem only; a global os.sync() hangs on WSL2 when a 9p (Windows drive) flush is stuck
    print(json.dumps({"out": str(out), "name": edit.get("name"), "n_edits": len(man["p7_edit"]["edits"]), "n_changed": man["n_changed"], "elapsed_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
