"""Export a T3 checkpoint pair (target + drafter) with reservoir rows replaced, for SGLang to load (SPEC §6.2 fixed-V,
§8 amendment 2026-11-29 step 5: patched-checkpoint export -> SGLang round trip).

--untie (D18, scope S1u): config tie_word_embeddings=false and a separate lm_head.weight (copy of embed_tokens) whose
reservoir rows are the OUTPUT rows U_out of rows.npz; the input rows E_in go into model.embed_tokens.weight only.

  .venv/bin/python tools/export_t3.py --out models_v2/t3_export/<name> [--rows rows.npz] [--untie] [--disabled 125018,125019 | tokens.json]

rows.npz (orchestrator-produced, float32): ids (m,) reservoir rows (125018..127999, never 125017), E_in (m x 2048),
markov_w1 (m x 256), markov_w2 (m x 256), optional U_out (m x 2048; requires --untie; default = E_in), optional
disabled (int array, a subset of ids; P5' step 0a). Without --rows the export carries every tensor through unchanged
(the empty patch): SGLang must then reproduce the original checkpoints' greedy tokens AND per-request NFE exactly.

`disabled` ids (D21 safe-filter principle, P5' step 0a): the input row E_in and the Markov rows are written, but the OUTPUT
row of lm_head keeps the ORIGINAL reservoir row (untrained padding; never the argmax in practice — the harnesses count it),
so the token can be read as input but is never produced. A non-zero `b` is REFUSED: the LFM2 head has no bias, nothing could
apply it (v1's `b` is not exportable on T3); an all-zero `b` is accepted and ignored.
Round trip of a disabled export: runs/p5_sanity20_disabled vs runs/p4_sanity20_untied_empty (identical ids and NFE).
Writes <out>/target/ (config, generation_config, tokenizer files, index, shards with model.embed_tokens.weight rows
replaced) and <out>/drafter/ (config.json + model.safetensors with markov_head.markov_w1/w2 rows replaced), plus
<out>/export_manifest.json (source revisions, ids, disabled, sha256 of the replaced tensors before/after, n_changed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
from src.model.base import T3_D, T3_DRAFTER_REVISION, T3_DRAFTER_REPO, T3_MASK_ID, T3_RESERVOIR, T3_TARGET_REPO, T3_TARGET_REVISION, t3_model_dir  # noqa: E402

TARGET_COPY = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json", "special_tokens_map.json"]
MARKOV_W = 256  # DSpark markov_rank (markov_w1/w2 are [128000, 256])


def sync_repo() -> None:
    """Flush the repo filesystem only (P36). A global os.sync() waits for every mounted filesystem and hangs for good on
    this WSL2 host when a 9p (Windows drive) flush is stuck (P65) — it blocked the E4 export and the test suite."""
    import subprocess

    try:
        subprocess.run(["sync", "-f", str(ROOT)], check=False, timeout=120)
    except Exception:  # noqa: BLE001
        pass


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def validate_rows(rows: dict, untie: bool) -> tuple[np.ndarray, np.ndarray]:
    """P5' step 0a: shape / range checks of a rows.npz -> (ids, disabled). Refuses a non-zero `b` (no exportable bias on T3)
    and `disabled` / `U_out` without --untie (a tied row cannot differ between the two roles)."""
    ids = np.asarray(rows["ids"], dtype=np.int64)
    assert ids.ndim == 1 and len(ids) > 0, "ids must be a non-empty 1-D array"
    lo, hi = T3_RESERVOIR
    assert ids.min() >= lo and ids.max() <= hi and T3_MASK_ID not in set(ids.tolist()), f"ids must lie in the reservoir {lo}..{hi} and never be the mask token {T3_MASK_ID}"
    assert len(set(ids.tolist())) == len(ids), "duplicate ids"
    m = ids.size
    for key, width in (("E_in", T3_D), ("U_out", T3_D), ("markov_w1", MARKOV_W), ("markov_w2", MARKOV_W)):
        if key in rows:
            arr = np.asarray(rows[key])
            assert arr.shape == (m, width), f"{key} must be (m x {width}), got {arr.shape}"
            assert np.isfinite(arr).all(), f"non-finite {key}"
    if "b" in rows:
        b = np.asarray(rows["b"], dtype=np.float64).reshape(-1)
        assert b.shape == (m,), f"b must be (m,), got {b.shape}"
        assert not np.any(b != 0), f"non-zero b cannot be exported (the LFM2 head has no bias; nothing would apply it): max |b| = {float(np.abs(b).max()):.3g}"
    if "U_out" in rows or "disabled" in rows:
        assert untie, "U_out / disabled need --untie (a tied model has one row for both roles)"
    disabled = np.asarray(rows["disabled"], dtype=np.int64).reshape(-1) if "disabled" in rows else np.zeros(0, dtype=np.int64)
    assert len(set(disabled.tolist())) == len(disabled), "duplicate disabled ids"
    assert set(disabled.tolist()) <= set(ids.tolist()), "disabled ids must be a subset of ids"
    return ids, disabled


def export(out: Path, rows: dict | None, untie: bool = False, markov: bool = True) -> dict:
    src_t, src_d = Path(t3_model_dir("target")), Path(t3_model_dir("drafter"))
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "target": {"repo": T3_TARGET_REPO, "revision": T3_TARGET_REVISION}, "drafter": {"repo": T3_DRAFTER_REPO, "revision": T3_DRAFTER_REVISION}, "ids": [], "disabled": [], "n_changed": 0, "tensors": {}, "untied": untie}
    ids = disabled = None
    act = None
    if rows is not None:
        ids, disabled = validate_rows(rows, untie)
        man["ids"] = ids.tolist()
        man["disabled"] = disabled.tolist()
        act = ~np.isin(ids, disabled) if disabled.size else np.ones(ids.size, dtype=bool)  # ids whose OUTPUT row is written
    # ---- target
    tgt = out / "target"
    if tgt.exists():  # P46: a previous export's files are read-only copies (HF cache mode) and cannot be overwritten in place
        shutil.rmtree(tgt)
    tgt.mkdir(parents=True, exist_ok=True)
    for f in TARGET_COPY:
        if (src_t / f).exists():
            shutil.copyfile(src_t / f, tgt / f)  # plain copy: writable, unlike the cache's read-only files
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
            w[ids] = torch.from_numpy(np.asarray(rows["E_in"], dtype=np.float32)).to(w.dtype)  # input rows: every id (disabled ones are readable)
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
            head[ids[act]] = torch.from_numpy(np.asarray(u[act], dtype=np.float32)).to(head.dtype)  # disabled ids keep the original reservoir row
            man["tensors"]["lm_head.weight"] = {"before": sha(head[ids[~act]]) if (~act).any() else None, "after": sha(head[ids[act]]) if act.any() else None, "n_changed_values": int(act.sum() * head.shape[1]),
                                                "note": "separate head (untied); rows = U_out; disabled ids keep the original reservoir row on the output side (never emitted)"}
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
    if dr.exists():
        shutil.rmtree(dr)
    dr.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_d / "config.json", dr / "config.json")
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
    ap.add_argument("--rows", default=None, help="npz with ids, E_in, markov_w1, markov_w2[, U_out][, disabled] (fixed-V replacement); omitted = empty patch")
    ap.add_argument("--untie", action="store_true", help="D18: tie_word_embeddings=false + separate lm_head.weight (rows = U_out)")
    ap.add_argument("--no-markov", action="store_true", help="P5-lite control: leave markov_w1/w2 rows untouched (padding)")
    ap.add_argument("--disabled", default=None, help="P5' step 0a: comma-separated reservoir ids, or a TokenPatch tokens.json with a 'disabled' list: OUTPUT rows keep the original reservoir row (input + Markov rows are written)")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    rows = dict(np.load(ROOT / args.rows)) if args.rows else None
    if rows is not None and args.disabled:
        if args.disabled.strip().endswith(".json") and Path(args.disabled).exists():
            dis = json.loads(Path(args.disabled).read_text()).get("disabled", [])
        else:
            dis = [int(x) for x in args.disabled.split(",") if x.strip()]
        dis = sorted(set(int(x) for x in dis) | set(np.asarray(rows.get("disabled", []), dtype=np.int64).tolist()))
        assert set(dis) <= set(int(x) for x in rows["ids"]), "--disabled ids must be in --rows ids"
        rows = {**rows, "disabled": np.asarray(dis, dtype=np.int64)}
    man = export(out, rows, untie=args.untie, markov=not args.no_markov)
    sync_repo()  # P36: a 5.7 GB export left the dirty page cache full and tripped the RAM watchdog on the next GPU job; P65: repo filesystem only
    print(json.dumps({"out": str(out), "m": len(man["ids"]), "n_disabled": len(man["disabled"]), "n_changed": man["n_changed"], "tensors": list(man["tensors"])}))


if __name__ == "__main__":
    main()
