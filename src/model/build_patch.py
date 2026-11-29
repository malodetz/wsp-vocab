"""Initialisations of the new rows without an LLM (SPEC §6.3) and patch writing (SPEC §6.4).

  python src/model/build_patch.py --tokens <tokens.json> --init mean|exp|last-first --out patches/<name> [--scope S0|S1]

mean       (S0): e_a = mean_i E0[t_i]                      (tied: U_new = E_new, b = 0)
exp        (S1): input row weights ~ exp(2i), output row weights ~ exp(-2i), i = 1..k (AdaptiVocab)
last-first (S1): e_a = E0[t_k], u_a = E0[t_1]
"""
from __future__ import annotations
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))  # allow "src.*" imports when run as a script

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.backend.serialize import BF16, save_arrays, to_numpy
from src.model.base import BaseEngine, D, HF_REVISION, MODEL_DIR, V, base_sha256
from src.model.patched import PatchedEngine
from src.tok.patch import TokenPatch


def embedding_matrix_float32() -> np.ndarray:
    """E (V x D) float32 from the base engine of the active backend (MLX: models/qwen35-4b-bf16; torch: HF checkpoint)."""
    eng = BaseEngine()
    return to_numpy(eng.E)


def rows_mean(E: np.ndarray, seq: np.ndarray) -> np.ndarray:
    return E[seq].mean(axis=0)


def weights_exp(k: int, sign: float) -> np.ndarray:
    i = np.arange(1, k + 1, dtype=np.float64)
    w = np.exp(sign * 2.0 * i)
    return w / w.sum()


def write_patch(out: Path, patch: TokenPatch, E_in_new: np.ndarray, U_new: np.ndarray | None, b: np.ndarray | None, scope: str, author: str, session_id: str | None = None, extra: dict | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    m = patch.m
    arrays: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    if m > 0:
        if scope == "S0":
            arrays["E_new"] = np.asarray(E_in_new, dtype=np.float32)
            dtypes["E_new"] = BF16
        else:
            arrays["E_in_new"] = np.asarray(E_in_new, dtype=np.float32)
            dtypes["E_in_new"] = BF16
            if U_new is not None:
                arrays["U_new"] = np.asarray(U_new, dtype=np.float32)
                dtypes["U_new"] = BF16
            if b is not None:
                arrays["b"] = np.asarray(b, dtype=np.float32)
    if arrays:
        save_arrays(out / "delta.safetensors", arrays, dtypes)  # v2: backend-neutral (MLX or torch writer, same file format)
    patch.save(out / "tokens.json")
    n_changed = int(E_in_new.size) + (int(U_new.size) if U_new is not None and scope != "S0" else 0) + (int(len(b)) if b is not None and scope != "S0" else 0)
    import hashlib

    dsha = hashlib.sha256((out / "delta.safetensors").read_bytes()).hexdigest() if arrays else None
    manifest = {
        "base_sha256": base_sha256(), "tokenizer_patch_sha256": patch.sha256(), "scope": scope,
        "tensors": ["language_model.model.embed_tokens.weight (new rows only)"] + ([] if scope == "S0" else ["E_in_new", "U_new", "b"]),
        "indices": {"new_ids": sorted(patch.new_ids)}, "n_changed": n_changed, "author": author, "session_id": session_id,
        "delta_sha256": dsha, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "m": m, "d": D, "V": V,
    }
    if extra:
        manifest.update(extra)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--init", required=True, choices=["mean", "exp", "last-first", "empty"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scope", default=None)
    ap.add_argument("--mask-output", action="store_true", help="arm input-only: new tokens cannot be emitted")
    args = ap.parse_args()
    patch = TokenPatch.load(args.tokens)
    scope = args.scope or {"mean": "S0", "exp": "S1", "last-first": "S1", "empty": "S1"}[args.init]
    E = embedding_matrix_float32()
    m, k_max = patch.m, max((len(s) for s in patch.seq_of.values()), default=0)
    E_in = np.zeros((m, D), dtype=np.float32)
    U = np.zeros((m, D), dtype=np.float32)
    b = np.zeros((m,), dtype=np.float32)
    for j, nid in enumerate(sorted(patch.seq_of)):
        seq = np.array(patch.seq_of[nid])
        k = len(seq)
        if args.init == "mean":
            E_in[j] = rows_mean(E, seq)
            U[j] = E_in[j]
        elif args.init == "exp":
            E_in[j] = weights_exp(k, +1.0) @ E[seq]
            U[j] = weights_exp(k, -1.0) @ E[seq]
        elif args.init == "last-first":
            E_in[j] = E[seq[-1]]
            U[j] = E[seq[0]]
    out = write_patch(Path(args.out), patch, E_in, U if scope == "S1" else None, b if scope == "S1" else None, scope, author=f"orchestrator:init={args.init}", extra={"mask_output": True} if args.mask_output else None)
    # verify it loads
    eng = PatchedEngine(out)
    print(json.dumps({"out": str(out), "init": args.init, "scope": scope, "m": eng.m, "n_changed": eng.manifest["n_changed"], "delta_sha256": eng.manifest["delta_sha256"]}))


if __name__ == "__main__":
    main()
