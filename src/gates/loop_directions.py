"""P7' Step 2 (D42/D43 of SPEC §8 amendment 2026-12-11): loop directions in the residual stream and the writer columns
that carry them.

  .venv/bin/python src/gates/loop_directions.py collect --out runs/p7/dirs [--limit N]     (GPU; forward pass over SELECT FIT + HOLD docs)
  .venv/bin/python src/gates/loop_directions.py analyze --out runs/p7/dirs                   (CPU; u_l, AUC on HOLD, column scores)

No generation. One teacher-forced forward per document (prompt + generated ids, chunks <= 1,024 positions with full
context — the conv layers need the previous 2 tokens, attention the whole prefix; positions of chunk k are predicted from
the first k*chunk+3 tokens so every generated position sees the same left context as in the engine). Hooks:
  * output of every layer (residual after layer l, l = 0..29) + `embed` (after embedding_norm? no: the embedding output,
    before layer 0 — the kernel's convention) + `final` (after the final norm);
  * input of every writer matrix: `conv.out_proj` (its input = C_gate * conv_out, D channels), `self_attn.out_proj`
    (the concatenated heads, D channels), `feed_forward.w2` (silu(w1 h) * w3 h, 10,752 channels).
Position classes (generated positions only):
  L = positions >= onset of loopers;  P = the 2,048 tokens before onset of loopers;  H = positions of finished, passing,
  non-looping answers (SELECT has no pass labels -> finished clean answers of the SAME document set: every clean finished
  doc contributes its positions, matched to L/P by relative-position bins (position / n_gen in deciles) so the comparison
  is not confounded by "early vs late in the answer").
Streaming fp32 statistics per class: count, sum, sumsq per layer output and per writer input (channel-wise). On HOLD the
same pass stores the scalar projections needed for the AUC (see analyze: second pass would need the direction first, so
collect stores HOLD states per class at a stride in bf16: stride 8 on L/P, stride 16 on H).

Outputs: runs/p7/dirs/{collect.json, sums.npz, hold_L.bin, hold_P.bin, hold_H.bin, hold_meta.json, directions.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gates.common import load_select_greedy, load_split  # noqa: E402
from src.eval.loops import analyse_ids  # noqa: E402

CHUNK = 1_024
PRE_ONSET = 2_048
STRIDE = {"L": 8, "P": 8, "H": 16}
T3_EOS_ID = 124_900


def layer_types(cfg) -> list[str]:
    return list(cfg.layer_types)


def writer_specs(model) -> list[dict]:
    """Every writer matrix: (name, module, kind). kind in {conv, attn, mlp}."""
    out = []
    for i, layer in enumerate(model.model.layers):
        if getattr(layer, "is_attention_layer", False):
            out.append({"layer": i, "kind": "attn", "name": f"layers.{i}.self_attn.out_proj", "module": layer.self_attn.out_proj})
        else:
            out.append({"layer": i, "kind": "conv", "name": f"layers.{i}.conv.out_proj", "module": layer.conv.out_proj})
        out.append({"layer": i, "kind": "mlp", "name": f"layers.{i}.feed_forward.w2", "module": layer.feed_forward.w2})
    return out


def classify_docs(docs: list[dict], loop_of: dict) -> list[dict]:
    """Position classes per document: a looper contributes L (>= onset) and P (onset-2048..onset); a finished clean doc
    contributes H. Labels come from runs/p7/step1_loops.json (D42 detector on the stored gen ids)."""
    out = []
    for d in docs:
        info = loop_of.get(d["qid"])
        if info is None:
            continue
        if info["label"] == "loop" and info["onset"] is not None:
            onset = info["onset"]  # in generated-token index
            out.append({**d, "cls": "looper", "onset": onset})
        elif info["label"] == "clean" and not info["truncated"]:
            out.append({**d, "cls": "clean"})
        else:
            out.append({**d, "cls": "other"})
    return out


def collect(out: Path, limit: int = 0) -> dict:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    docs = load_select_greedy(ROOT / "runs/p5_select_greedy")
    split = load_split(ROOT / "runs/p5/split.json")
    split_of = {q: "FIT" for q in split["FIT"]}; split_of.update({q: "HOLD" for q in split["HOLD"]})
    loop_of = {p["question_id"]: p for name in ("SELECT-FIT", "SELECT-HOLD") for p in json.loads((ROOT / "runs/p7/step1_loops.json").read_text())[name]["per_answer"]}
    docs = classify_docs(docs, loop_of)
    if limit:  # smoke: short docs of each needed class (a FIT looper + a FIT clean doc), first in order
        pick, seen = [], set()
        for d in docs:
            key = (d["cls"], split_of[d["qid"]])
            if key in (("looper", "FIT"), ("clean", "FIT"), ("looper", "HOLD"), ("clean", "HOLD")) and key not in seen and d["n_gen"] < 6_000:
                pick.append(d); seen.add(key)
            if len(pick) >= limit:
                break
        docs = pick
    from src.gates.common import engine

    base = engine()
    dev = base.device
    model = base.model
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    D = cfg.hidden_size
    writers = writer_specs(model)
    classes = ("L", "P", "H")
    Z = lambda n: np.zeros(n, dtype=np.float64)  # noqa: E731
    acc = {c: {"n": 0, "layer_sum": np.zeros((n_layers + 2, D), dtype=np.float64), "layer_sumsq": np.zeros((n_layers + 2, D), dtype=np.float64),
               "w_sum": [Z(w["module"].weight.shape[1]) for w in writers], "w_sumsq": [Z(w["module"].weight.shape[1]) for w in writers]} for c in classes}
    allacc = {"n": 0, "w_sum": [Z(w["module"].weight.shape[1]) for w in writers], "w_sumsq": [Z(w["module"].weight.shape[1]) for w in writers]}
    hooks = []
    cap = {"lay": [], "win": [], "w_idx": []}

    def final_hook(m, i, o):
        cap["lay"].append(o.last_hidden_state[0])

    def win_hook(wi):
        def h(m, inp):
            cap["win"].append(inp[0][0]); cap["w_idx"].append(wi)
        return h

    hooks.append(model.model.embed_tokens.register_forward_hook(lambda m, i, o: cap["lay"].append(o[0])))
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(lambda m, i, o: cap["lay"].append((o[0] if isinstance(o, tuple) else o)[0])))
    hooks.append(model.model.register_forward_hook(final_hook))
    for wi, w in enumerate(writers):
        hooks.append(w["module"].register_forward_pre_hook(win_hook(wi)))
    hold_files = {c: open(out / f"hold_{c}.bin", "wb") for c in classes}
    hold_n = {c: 0 for c in classes}
    hold_cnt = {c: 0 for c in classes}  # per-doc running count of class positions (stride bookkeeping)
    t0 = time.time()
    per_doc = []

    def drain(pc_t, off):
        """Accumulate the statistics of one forward. The hooks captured positions l0..b (with left context); the chunk's own
        positions are the last `off`. cap['lay'] = n_layers + 2 tensors (l0..b, D) in layer_names order, cap['win'] = per-writer (l0..b, n_chan)."""
        lay = torch.stack([t[-off:] for t in cap["lay"]], 0).float()  # (L+2, off, D)
        wins = {}
        for wi, t in zip(cap["w_idx"], cap["win"]):
            wins[wi] = t[-off:]
        for ci, c in enumerate(classes):
            m = pc_t == (ci + 1)
            n = int(m.sum())
            if n == 0:
                continue
            sel = lay[:, m, :]
            acc[c]["n"] += n
            acc[c]["layer_sum"] += sel.sum(1).double().cpu().numpy()
            acc[c]["layer_sumsq"] += (sel ** 2).sum(1).double().cpu().numpy()
        gm = pc_t > 0
        allacc["n"] += int(gm.sum())
        for wi in range(len(writers)):
            s = wins[wi].float()
            for ci, c in enumerate(classes):
                m = pc_t == (ci + 1)
                if not bool(m.any()):
                    continue
                sc = s[m]
                acc[c]["w_sum"][wi] += sc.sum(0).double().cpu().numpy()
                acc[c]["w_sumsq"][wi] += (sc ** 2).sum(0).double().cpu().numpy()
            sa = s[gm]
            allacc["w_sum"][wi] += sa.sum(0).double().cpu().numpy()
            allacc["w_sumsq"][wi] += (sa ** 2).sum(0).double().cpu().numpy()
        return lay

    for di, d in enumerate(docs):
        ids = [int(t) for t in d["ids"]]
        T = len(ids)
        plen = d["prompt_len"]
        cls = d["cls"]
        split = split_of[d["qid"]]
        # class of each sequence position; the state at sequence index plen + j is read after generated token j
        pos_cls = np.zeros(T, dtype=np.int8)  # 0 none, 1 L, 2 P, 3 H
        end = T - 1 if ids[-1] == T3_EOS_ID else T
        if cls == "looper":
            on = d["onset"]
            pos_cls[plen + on : end] = 1
            pos_cls[plen + max(0, on - PRE_ONSET) : plen + on] = 2
        elif cls == "clean":
            pos_cls[plen:end] = 3
        n_gen_pos = int((pos_cls > 0).sum())
        n_chunks = 0
        for a in range(0, T, CHUNK):
            b = min(a + CHUNK, T)
            l0 = max(0, a - 3)  # the conv layers need the 2 previous tokens
            x = torch.tensor([ids[l0:b]], dtype=torch.long, device=dev)
            cap["lay"].clear(); cap["win"].clear(); cap["w_idx"].clear()
            with torch.inference_mode():
                model.model(input_ids=x, use_cache=False)
            off = b - a
            lay = drain(torch.from_numpy(pos_cls[a:b]).to(dev), off)
            if split == "HOLD":  # store states at a per-class stride for the AUC
                for ci, c in enumerate(classes):
                    ii = np.nonzero(pos_cls[a:b] == (ci + 1))[0]
                    if len(ii):
                        g = ii + hold_cnt[c]  # global index within this doc's class
                        keep = ii[g % STRIDE[c] == 0]
                        hold_cnt[c] += len(ii)
                        if len(keep):
                            arr = lay[:, keep, :].permute(1, 0, 2).to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
                            hold_files[c].write(arr.tobytes()); hold_n[c] += len(keep)
            del lay
            n_chunks += 1
        per_doc.append({"qid": d["qid"], "split": split, "cls": cls, "n_gen": d["n_gen"], "onset": d.get("onset"), "n_pos": n_gen_pos, "chunks": n_chunks})
        if (di + 1) % 20 == 0 or di == len(docs) - 1:
            print(f"[{time.time() - t0:.0f}s] {di + 1}/{len(docs)} docs; n L/P/H = {acc['L']['n']}/{acc['P']['n']}/{acc['H']['n']}; hold {hold_n}; peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    for h in hooks:
        h.remove()
    for f in hold_files.values():
        f.close()
    sums = {"n_L": acc["L"]["n"], "n_P": acc["P"]["n"], "n_H": acc["H"]["n"], "all_n": allacc["n"]}
    for c in classes:
        sums[f"layer_sum_{c}"] = acc[c]["layer_sum"]; sums[f"layer_sumsq_{c}"] = acc[c]["layer_sumsq"]
    for wi in range(len(writers)):
        sums[f"w_sum_{wi}"] = np.stack([acc[c]["w_sum"][wi] for c in classes]); sums[f"w_sumsq_{wi}"] = np.stack([acc[c]["w_sumsq"][wi] for c in classes])
        sums[f"all_w_sum_{wi}"] = allacc["w_sum"][wi]; sums[f"all_w_sumsq_{wi}"] = allacc["w_sumsq"][wi]
    np.savez(out / "sums.npz", **sums)
    meta = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_docs": len(docs), "docs": per_doc, "n_layers": n_layers, "D": D, "CHUNK": CHUNK, "PRE_ONSET": PRE_ONSET,
            "writers": [{"name": w["name"], "kind": w["kind"], "layer": w["layer"], "n_chan": int(w["module"].weight.shape[1])} for w in writers],
            "layer_names": ["embed", *[f"layer.{i}" for i in range(n_layers)], "final"], "hold_stride": STRIDE, "hold_n": hold_n, "all_n": allacc["n"],
            "peak_vram_gb": round(base.vram_peak_gb(), 3), "elapsed_s": round(time.time() - t0, 1), "smoke": bool(limit)}
    (out / "collect.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("n_docs", "hold_n", "all_n", "elapsed_s", "peak_vram_gb")}), {c: acc[c]["n"] for c in classes})
    return meta


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC of a 1-D score for label 1 vs 0 (rank-based with average ties), numpy only."""
    s = np.asarray(scores, dtype=np.float64); y = np.asarray(labels).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def analyze(out: Path) -> dict:
    import torch

    sums = np.load(out / "sums.npz")
    meta = json.loads((out / "collect.json").read_text())
    NL, D = meta["n_layers"] + 2, meta["D"]
    names = meta["layer_names"]
    mean = {c: sums[f"layer_sum_{c}"] / max(sums[f"n_{c}"], 1) for c in "LPH"}
    var = {c: np.maximum(sums[f"layer_sumsq_{c}"] / max(sums[f"n_{c}"], 1) - mean[c] ** 2, 0) for c in "LPH"}
    # directions: u_l = normalise(mean_L - mean_H) and u_l^P = normalise(mean_P - mean_H)
    uL = mean["L"] - mean["H"]; uL /= np.linalg.norm(uL, axis=1, keepdims=True) + 1e-12
    uP = mean["P"] - mean["H"]; uP /= np.linalg.norm(uP, axis=1, keepdims=True) + 1e-12
    cos = (uL * uP).sum(1)
    # norm of the difference relative to the class-internal spread (separability in units of sd)
    pooled_sd = np.sqrt((var["L"] + var["H"]) / 2)
    sep = np.linalg.norm(mean["L"] - mean["H"], axis=1) / (pooled_sd.mean(axis=1) * np.sqrt(D) / np.sqrt(D))  # ||diff|| / mean-sd (per-coordinate)
    # HOLD AUC: project stored states (bf16 stored as uint16 bit patterns) on u; decoded in blocks
    def proj_block(mm, li, u):
        n = mm.shape[0]
        out = np.empty(n, dtype=np.float32)
        ut = torch.from_numpy(u.astype(np.float32))
        for a in range(0, n, 4096):
            blk = torch.from_numpy(np.ascontiguousarray(mm[a : a + 4096, li, :])).view(torch.bfloat16).float()
            out[a : a + len(blk)] = (blk @ ut).numpy()
        return out

    hold = {}
    for c in "LPH":
        n = meta["hold_n"][c]
        hold[c] = np.memmap(out / f"hold_{c}.bin", dtype=np.uint16, mode="r", shape=(n, NL, D)) if n else None
    res = {"meta": {k: meta[k] for k in ("n_docs", "all_n", "hold_n", "elapsed_s", "peak_vram_gb", "smoke")}, "n_FIT": {"L": int(sums["n_L"]), "P": int(sums["n_P"]), "H": int(sums["n_H"])}, "layers": []}
    rows = []
    for li, name in enumerate(names):
        row = {"layer": name, "cos_L_P": float(cos[li]), "sep_over_sd": float(sep[li])}
        if hold["L"] is not None and hold["H"] is not None and hold["L"].shape[0] and hold["H"].shape[0]:
            sL = proj_block(hold["L"], li, uL[li]); sH = proj_block(hold["H"], li, uL[li])
            row["auc_L_H"] = auc(np.concatenate([sL, sH]), np.concatenate([np.ones(len(sL)), np.zeros(len(sH))]))
            sP = proj_block(hold["P"], li, uP[li]); sH2 = proj_block(hold["H"], li, uP[li])
            row["auc_P_H"] = auc(np.concatenate([sP, sH2]), np.concatenate([np.ones(len(sP)), np.zeros(len(sH2))]))
            # effect size on HOLD: (mean_L - mean_H) / pooled sd of the projection
            row["d_L_H"] = float((sL.mean() - sH.mean()) / (0.5 * (sL.std() + sH.std()) + 1e-12)); row["d_P_H"] = float((sP.mean() - sH2.mean()) / (0.5 * (sP.std() + sH2.std()) + 1e-12))
            row["hold_L_H_mean"] = [float(sL.mean()), float(sH.mean())]; row["hold_P_H_mean"] = [float(sP.mean()), float(sH2.mean())]
        rows.append(row)
        print(json.dumps(row))
    res["layers"] = rows
    # writer columns: score |u^T W[:, c]| * scale_c on L (and P); near-constant channels CV < 0.1 over all positions
    from safetensors import safe_open

    from src.model.base import t3_model_dir
    sd = {}
    for shard in sorted(Path(t3_model_dir()).glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
    wrows = []
    for wi, w in enumerate(meta["writers"]):
        W = sd[f"model.{w['name']}.weight"].float().numpy()  # (out=D, in=n_chan)
        li = {"conv": w["layer"] + 1, "attn": w["layer"] + 1, "mlp": w["layer"] + 1}[w["kind"]]  # the writer writes into the residual AFTER layer l: direction = u_{l+1}? use u at the layer output (index layer+1 in names: 'layer.l')
        # the direction the column writes along is compared with u of the OUTPUT residual of this layer: names index = layer + 1 ('layer.l')
        u_out = uL[w["layer"] + 1]
        scale_L = np.sqrt(sums[f"w_sumsq_{wi}"][0] / max(sums["n_L"], 1)); scale_P = np.sqrt(sums[f"w_sumsq_{wi}"][1] / max(sums["n_P"], 1))
        proj = (u_out @ W)  # (n_chan,)  = u^T W[:, c]
        scoreL = np.abs(proj) * scale_L; scoreP = np.abs(proj) * scale_P
        mu = sums[f"all_w_sum_{wi}"] / max(sums["all_n"], 1); sdv = np.sqrt(np.maximum(sums[f"all_w_sumsq_{wi}"] / max(sums["all_n"], 1) - mu ** 2, 0))
        cv = sdv / (np.abs(mu) + 1e-6)
        near_const = np.nonzero(cv < 0.1)[0]
        # the "bias" a near-constant channel provides along u: W[:, c] . u * mean_c
        order = np.argsort(-scoreL)
        top64 = order[:64]
        wrow = {"name": w["name"], "kind": w["kind"], "layer": w["layer"], "n_chan": int(W.shape[1]),
                "col_norm_mean": float(np.linalg.norm(W, axis=0).mean()), "top64_L": top64.tolist(), "top64_score_L": scoreL[top64].tolist(), "top64_score_P": scoreP[top64].tolist(),
                "top64_share_L": float(scoreL[top64].sum() / (scoreL.sum() + 1e-12)), "all_share_L": 1.0,
                "sum_score_L": float(scoreL.sum()), "sum_score_P": float(scoreP.sum()),
                "n_near_const": int(len(near_const)), "near_const": [{"chan": int(c), "mean": float(mu[c]), "cv": float(cv[c]), "u_proj": float(proj[c]), "bias_along_u": float(proj[c] * mu[c])} for c in near_const[np.argsort(-np.abs(proj[near_const] * mu[near_const]))][:20]]}
        wrows.append(wrow)
        print(json.dumps({k: wrow[k] for k in ("name", "n_chan", "sum_score_L", "sum_score_P", "top64_share_L", "n_near_const")}))
    res["writers"] = wrows
    # ranking of layers for E1: writer-input layers by HOLD AUC of the residual they write into
    res["u_L"] = uL.tolist(); res["u_P"] = uP.tolist()
    (out / "directions.json").write_text(json.dumps(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "analyze"])
    ap.add_argument("--out", default="runs/p7/dirs")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / args.out
    if args.cmd == "collect":
        collect(out, args.limit)
    else:
        analyze(out)


if __name__ == "__main__":
    main()
