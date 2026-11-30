"""Export a T3 checkpoint pair (target + drafter) with reservoir rows replaced, for SGLang to load (SPEC §6.2 fixed-V,
§8 amendment 2026-11-29 step 5: patched-checkpoint export -> SGLang round trip).

--untie (D18, scope S1u): config tie_word_embeddings=false and a separate lm_head.weight (copy of embed_tokens) whose
reservoir rows are the OUTPUT rows U_out of rows.npz; the input rows E_in go into model.embed_tokens.weight only.

  .venv/bin/python tools/export_t3.py --out models_v2/t3_export/<name> [--rows rows.npz]

rows.npz (orchestrator-produced, float32): ids (m,) reservoir rows (125018..127999, never 125017), E_in (m x 2048),
markov_w1 (m x 256), markov_w2 (m x 256), optional U_out (m x 2048; requires --untie; default = E_in). Without --rows the export carries every tensor through unchanged
(the empty patch): SGLang must then reproduce the original checkpoints' greedy tokens AND per-request NFE exactly.
Writes <out>/target/ (config, generation_config, tokenizer files, index, shards with model.embed_tokens.weight rows
replaced) and <out>/drafter/ (config.json + model.safetensors with markov_head.markov_w1/w2 rows replaced), plus
<out>/export_manifest.json (source revisions, ids, sha256 of the replaced tensors before/after, n_changed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from src.model.base import T3_DRAFTER_REVISION, T3_DRAFTER_REPO, T3_MASK_ID, T3_RESERVOIR, T3_TARGET_REPO, T3_TARGET_REVISION, t3_model_dir  # noqa: E402

TARGET_COPY = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json", "special_tokens_map.json"]


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def export(out: Path, rows: dict | None, untie: bool = False, markov: bool = True) -> dict:
    src_t, src_d = Path(t3_model_dir("target")), Path(t3_model_dir("drafter"))
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target": {"repo": T3_TARGET_REPO, "revision": T3_TARGET_REVISION}, "drafter": {"repo": T3_DRAFTER_REPO, "revision": T3_DRAFTER_REVISION}, "ids": [], "n_changed": 0, "tensors": {}, "untied": untie}
    ids = None
    if rows is not None:
        ids = np.asarray(rows["ids"], dtype=np.int64)
        assert ids.ndim == 1 and len(ids) > 0, "ids must be a non-empty 1-D array"
        lo, hi = T3_RESERVOIR
        assert ids.min() >= lo and ids.max() <= hi and T3_MASK_ID not in set(ids.tolist()), f"ids must lie in the reservoir {lo}..{hi} and never be the mask token {T3_MASK_ID}"
        assert len(set(ids.tolist())) == len(ids), "duplicate ids"
        assert np.isfinite(rows["E_in"]).all() and np.isfinite(rows["markov_w1"]).all() and np.isfinite(rows["markov_w2"]).all(), "non-finite rows"
        if "U_out" in rows:
            assert untie, "U_out needs --untie (a tied model has one row for both roles)"
            assert np.isfinite(rows["U_out"]).all(), "non-finite U_out"
        man["ids"] = ids.tolist()
    # ---- target
    tgt = out / "target"
    tgt.mkdir(parents=True, exist_ok=True)
    for f in TARGET_COPY:
        if (src_t / f).exists():
            shutil.copy2(src_t / f, tgt / f)
    if untie:  # D18: separate output matrix
        cfg = json.loads((tgt / "config.json").read_text())
        cfg["tie_word_embeddings"] = False
        (tgt / "config.json").write_text(json.dumps(cfg, indent=2))
    index = json.loads((src_t / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted(set(index.values())):
        sd = {}
        with safe_open(str(src_t / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        if ids is not None and "model.embed_tokens.weight" in sd:
            w = sd["model.embed_tokens.weight"]
            before = sha(w[ids])
            w = w.clone()
            w[ids] = torch.from_numpy(np.asarray(rows["E_in"], dtype=np.float32)).to(w.dtype)
            sd["model.embed_tokens.weight"] = w
            man["tensors"]["model.embed_tokens.weight"] = {"before": before, "after": sha(w[ids]), "n_changed_values": int(ids.size * w.shape[1])}
        save_file(sd, str(tgt / shard), metadata={"format": "pt"})
    if untie:
        # the head lives in the shard that holds the embedding (index-driven); append a separate lm_head.weight there
        head_shard = index["model.embed_tokens.weight"]
        with safe_open(str(src_t / head_shard), framework="pt", device="cpu") as f:
            head = f.get_tensor("model.embed_tokens.weight").clone()
        if ids is not None:
            u = rows["U_out"] if "U_out" in rows else rows["E_in"]
            head[ids] = torch.from_numpy(np.asarray(u, dtype=np.float32)).to(head.dtype)
            man["tensors"]["lm_head.weight"] = {"before": sha(f.get_tensor("model.embed_tokens.weight")[ids]) if False else None, "after": sha(head[ids]), "n_changed_values": int(ids.size * head.shape[1]), "note": "separate head (untied); rows = U_out"}
        allsd = {}
        with safe_open(str(tgt / head_shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                allsd[k] = f.get_tensor(k)
        allsd["lm_head.weight"] = head
        save_file(allsd, str(tgt / head_shard), metadata={"format": "pt"})
        index["lm_head.weight"] = head_shard
        (tgt / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in allsd.values())}, "weight_map": index}, indent=1))
    # ---- drafter
    dr = out / "drafter"
    dr.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_d / "config.json", dr / "config.json")
    sd = {}
    with safe_open(str(src_d / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    assert not any("embed" in k or "lm_head" in k for k in sd), "the drafter must not own an embedding/head"
    if ids is not None and markov:  # --no-markov: P5-lite control, Markov rows left as untouched padding
        for key, arr in (("markov_head.markov_w1.weight", "markov_w1"), ("markov_head.markov_w2.weight", "markov_w2")):
            w = sd[key]
            before = sha(w[ids])
            w = w.clone()
            w[ids] = torch.from_numpy(np.asarray(rows[arr], dtype=np.float32)).to(w.dtype)
            sd[key] = w
            man["tensors"][key] = {"before": before, "after": sha(w[ids]), "n_changed_values": int(ids.size * w.shape[1])}
    save_file(sd, str(dr / "model.safetensors"), metadata={"format": "pt"})
    man["n_changed"] = sum(v["n_changed_values"] for v in man["tensors"].values())
    (out / "export_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=None, help="npz with ids, E_in, markov_w1, markov_w2[, U_out] (fixed-V replacement); omitted = empty patch")
    ap.add_argument("--untie", action="store_true", help="D18: tie_word_embeddings=false + separate lm_head.weight (rows = U_out)")
    ap.add_argument("--no-markov", action="store_true", help="P5-lite control: leave markov_w1/w2 rows untouched (padding)")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    rows = dict(np.load(ROOT / args.rows)) if args.rows else None
    man = export(out, rows, untie=args.untie, markov=not args.no_markov)
    import os

    os.sync()  # P36: a 5.7 GB export left the dirty page cache full and tripped the RAM watchdog on the next GPU job
    print(json.dumps({"out": str(out), "m": len(man["ids"]), "n_changed": man["n_changed"], "tensors": list(man["tensors"])}))


if __name__ == "__main__":
    main()
