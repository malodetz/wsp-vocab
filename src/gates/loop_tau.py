"""P8' Step 1 (D54 of REPORT §19): the τ-preserving column choice of the E1 loop-breaking edit, and the offline probe of
what an edit does to the hidden states the DSpark drafter reads.

  .venv/bin/python src/gates/loop_tau.py collect [--limit N]            (GPU) HOLD-only teacher-forced pass: per-class (L / P / H)
                                                                        first and second moments of every writer-input channel
  .venv/bin/python src/gates/loop_tau.py select [--lambda 1] [--top 64]  (CPU)  E1-τ arm: per writer of layers 17 + 18 the top-64 columns by
                                                                        loop score s_c = |u^T W[:, c]| RMS_L(x_c) minus drafter penalty p_c = |u^T W[:, c]| RMS_H(x_c)
  .venv/bin/python src/gates/loop_tau.py arms                            (CPU)  the β = 0.5 / 0.75 top-64 arms (same columns as the P7' E1 arms)
  .venv/bin/python src/gates/loop_tau.py probe [--arm <arm.json>] [--limit N] [--name NAME]   (GPU) the (edited) model on the HOLD documents:
                                                                        change of the drafter's tap inputs vs the stored unedited states (runs/p7/dirs/hold_*.bin)

Drafter tap layers: DSpark `target_layer_ids [2, 9, 17, 21, 27]`; SGLang captures the INPUT of layer L = residual after
layer L-1, i.e. the residual after layers 1, 8, 16, 20, 26. In the collect's layer stack (embed = index 0, output of layer
l = index l + 1) these are indices 2, 9, 17, 21, 27 — the same numbers. An edit of the writers of layers 17–18 sits between
the tap after 16 and the taps after 20 / 26.

Arms are written in the format of src/gates/loop_arms.py / tools/edit_export_t3.py (tensor, u, beta, cols, layer).
No generation; closed-form statistics only (orchestrator reference arm).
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
from src.gates.loop_arms import u_at, writers_of_layer  # noqa: E402
from src.gates.loop_directions import CHUNK, PRE_ONSET, STRIDE, T3_EOS_ID, classify_docs, writer_specs  # noqa: E402

DIRS = ROOT / "runs/p7/dirs"
OUT = ROOT / "runs/p8/tau"
ARMS = ROOT / "runs/p8/arms"
TAPS = [2, 9, 17, 21, 27]
LAYERS = (17, 18)
CLASSES = "LPH"


def hold_docs(limit: int = 0) -> list[dict]:
    """The SELECT-HOLD documents in the processing order of the P7' collect (looper -> L/P positions, clean -> H positions)."""
    docs = load_select_greedy(ROOT / "runs/p5_select_greedy")
    hold = set(load_split(ROOT / "runs/p5/split.json")["HOLD"])
    loop_of = {p["question_id"]: p for name in ("SELECT-FIT", "SELECT-HOLD") for p in json.loads((ROOT / "runs/p7/step1_loops.json").read_text())[name]["per_answer"]}
    docs = [d for d in classify_docs(docs, loop_of) if d["qid"] in hold]
    if limit:  # smoke: one short looper + one short clean document
        pick, seen = [], set()
        for d in docs:
            if d["cls"] in ("looper", "clean") and d["n_gen"] < 6_000 and d["cls"] not in seen:
                pick.append(d); seen.add(d["cls"])
            if len(pick) >= limit:
                break
        docs = pick
    return docs


def pos_classes(d: dict) -> np.ndarray:
    """Class of every sequence position (0 none, 1 L, 2 P, 3 H) — the rule of loop_directions.collect."""
    ids = d["ids"]; T = len(ids); plen = d["prompt_len"]
    pc = np.zeros(T, dtype=np.int8)
    end = T - 1 if ids[-1] == T3_EOS_ID else T
    if d["cls"] == "looper":
        on = d["onset"]; pc[plen + on : end] = 1; pc[plen + max(0, on - PRE_ONSET) : plen + on] = 2
    elif d["cls"] == "clean":
        pc[plen:end] = 3
    return pc


def chunks_of(T: int):
    for a in range(0, T, CHUNK):
        b = min(a + CHUNK, T)
        yield a, b, max(0, a - 3)


def collect(limit: int = 0) -> dict:
    import torch

    from src.gates.common import engine

    OUT.mkdir(parents=True, exist_ok=True)
    docs = hold_docs(limit)
    base = engine(); model = base.model; dev = base.device
    writers = writer_specs(model)
    nchan = [int(w["module"].weight.shape[1]) for w in writers]
    Z = lambda: [np.zeros(n, dtype=np.float64) for n in nchan]  # noqa: E731
    acc = {c: {"n": 0, "sum": Z(), "sumsq": Z()} for c in CLASSES}
    cap: list = []
    hooks = [w["module"].register_forward_pre_hook(lambda m, inp, wi=wi: cap.append((wi, inp[0][0]))) for wi, w in enumerate(writers)]
    t0 = time.time()
    for di, d in enumerate(docs):
        ids = [int(t) for t in d["ids"]]; T = len(ids); pc = pos_classes(d)
        for a, b, l0 in chunks_of(T):
            cap.clear()
            with torch.inference_mode():
                model.model(input_ids=torch.tensor([ids[l0:b]], dtype=torch.long, device=dev), use_cache=False)
            off = b - a; m = torch.from_numpy(pc[a:b]).to(dev)
            for wi, t in cap:
                s = t[-off:].float()
                for ci, c in enumerate(CLASSES):
                    mm = m == (ci + 1)
                    if not bool(mm.any()):
                        continue
                    sc = s[mm]
                    acc[c]["n"] += int(mm.sum()); acc[c]["sum"][wi] += sc.sum(0).double().cpu().numpy(); acc[c]["sumsq"][wi] += (sc ** 2).sum(0).double().cpu().numpy()
        if (di + 1) % 20 == 0 or di == len(docs) - 1:
            print(f"[{time.time() - t0:.0f}s] {di + 1}/{len(docs)} docs; n L/P/H = {acc['L']['n']}/{acc['P']['n']}/{acc['H']['n']}; peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    for h in hooks:
        h.remove()
    sums = {f"n_{c}": acc[c]["n"] for c in CLASSES}
    for wi in range(len(writers)):
        sums[f"w_sum_{wi}"] = np.stack([acc[c]["sum"][wi] for c in CLASSES]); sums[f"w_sumsq_{wi}"] = np.stack([acc[c]["sumsq"][wi] for c in CLASSES])
    tag = "smoke" if limit else "hold"
    np.savez(OUT / f"{tag}_sums.npz", **sums)
    meta = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "split": "HOLD", "smoke": bool(limit), "n_docs": len(docs), "docs": [{"qid": d["qid"], "cls": d["cls"], "n_gen": d["n_gen"], "onset": d.get("onset")} for d in docs],
            "n_L": acc["L"]["n"], "n_P": acc["P"]["n"], "n_H": acc["H"]["n"], "writers": [{"name": w["name"], "kind": w["kind"], "layer": w["layer"]} for w in writers], "n_chan": nchan,
            "elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(base.vram_peak_gb(), 3)}
    (OUT / f"{tag}_sums.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("n_docs", "n_L", "n_P", "n_H", "elapsed_s", "peak_vram_gb", "smoke")}))
    return meta


def load_weights() -> dict:
    from safetensors import safe_open

    from src.model.base import t3_model_dir

    sd = {}
    for shard in sorted(Path(t3_model_dir()).glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if any(k.startswith(f"model.layers.{l}.") for l in LAYERS):
                    sd[k] = f.get_tensor(k)
    return sd


def column_scores(sums, wi: int, proj: np.ndarray) -> dict:
    """s_c, p_c and the RMS of the channel per class from the HOLD channel moments."""
    rms = {c: np.sqrt(sums[f"w_sumsq_{wi}"][i] / max(int(sums[f"n_{c}"]), 1)) for i, c in enumerate(CLASSES)}
    return {"s": proj * rms["L"], "p": proj * rms["H"], "rms": rms}


def select(lam: float = 1.0, top: int = 64, sums_file: str | None = None, out_dir: Path = ARMS, res_file: Path | None = None) -> dict:
    sums = np.load(sums_file or (OUT / "hold_sums.npz"))
    directions = json.loads((DIRS / "directions.json").read_text()); meta = json.loads((DIRS / "collect.json").read_text())
    Wrow = {w["name"]: w for w in directions["writers"]}
    wi_of = {w["name"]: i for i, w in enumerate(meta["writers"])}
    sd = load_weights()
    out_dir.mkdir(parents=True, exist_ok=True)
    edits, rep = [], []
    for layer in LAYERS:
        u = u_at(directions, layer)
        for w in writers_of_layer(layer, meta):
            Wm = sd[f"model.{w['name']}.weight"].float().numpy().astype(np.float64)  # (D, n_chan)
            proj = np.abs(u @ Wm)
            sc = column_scores(sums, wi_of[w["name"]], proj)
            rank = sc["s"] - lam * sc["p"]
            cols = np.argsort(-rank, kind="stable")[:top]
            ref = np.asarray(Wrow[w["name"]]["top64_L"], dtype=np.int64)
            by_s = np.argsort(-sc["s"], kind="stable")[:top]
            tau_mass = {c: float((proj * sc["rms"][c])[cols].sum()) for c in CLASSES}       # first-order size of the change along u per class (the E1-τ set)
            ref_mass = {c: float((proj * sc["rms"][c])[ref].sum()) for c in CLASSES}        # the same for the P7' top-64 set
            edits.append({"tensor": f"model.{w['name']}.weight", "u": u.tolist(), "beta": 1.0, "cols": cols.tolist(), "layer": layer})
            rep.append({"tensor": f"model.{w['name']}.weight", "layer": layer, "n_chan": int(Wm.shape[1]), "overlap_with_top64_L": int(len(set(cols.tolist()) & set(ref.tolist()))),
                        "overlap_hold_top64s_with_top64_L": int(len(set(by_s.tolist()) & set(ref.tolist()))),
                        "tau_set_mass": tau_mass, "top64_set_mass": ref_mass, "ratio_H_over_L": {"tau_set": tau_mass["H"] / max(tau_mass["L"], 1e-12), "top64_set": ref_mass["H"] / max(ref_mass["L"], 1e-12)},
                        "top_col_s_p_tau": [[float(sc["s"][c]), float(sc["p"][c])] for c in cols[:5]], "top_col_s_p_top64": [[float(sc["s"][c]), float(sc["p"][c])] for c in ref[:5]]})
    arm = {"name": "E1_b1_tau64", "arm": "E1-tau", "edits": edits, "desc": f"rank-1 projection, layers {LAYERS}, beta 1, per writer the {top} columns by loop score |u^T W[:,c]| RMS_L(x_c) minus {lam} x drafter penalty |u^T W[:,c]| RMS_H(x_c), both on SELECT-HOLD (D54)"}
    (out_dir / "E1_b1_tau64.json").write_text(json.dumps(arm, indent=1))
    res = {"lambda": lam, "top": top, "arm": "E1_b1_tau64", "writers": rep}
    (res_file or (OUT / "select.json")).write_text(json.dumps(res, indent=1))
    return res


def build_beta_arms(out_dir: Path = ARMS) -> dict:
    directions = json.loads((DIRS / "directions.json").read_text()); meta = json.loads((DIRS / "collect.json").read_text())
    Wrow = {w["name"]: w for w in directions["writers"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    built = {}
    for beta, name in ((0.5, "E1_b0p5_top64"), (0.75, "E1_b0p75_top64")):
        edits = [{"tensor": f"model.{w['name']}.weight", "u": u_at(directions, layer).tolist(), "beta": beta, "cols": list(Wrow[w["name"]]["top64_L"]), "layer": layer}
                 for layer in LAYERS for w in writers_of_layer(layer, meta)]
        (out_dir / f"{name}.json").write_text(json.dumps({"name": name, "arm": "E1", "edits": edits, "desc": f"rank-1 projection, layers {LAYERS}, beta {beta}, the P7' top-64 columns (cols by Step 2 score)"}, indent=1))
        built[name] = {"arm": "E1", "beta": beta, "n_edits": len(edits)}
    # the reference arm of P7' is not copied; its edit file stays runs/p7/arms/E1_b1_top64.json (export models_v2/t3_export/p7_E1_b1_top64)
    p = out_dir / "arms.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(built); p.write_text(json.dumps(old, indent=1))
    return built


def apply_edits(model, edits: list[dict]) -> list[dict]:
    """Apply edit.json entries to the live (bf16) model in place, with the exporter's arithmetic (fp32, then back to bf16)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import edit_export_t3 as X

    reps = []
    for e in edits:
        m = model.get_submodule(e["tensor"].removesuffix(".weight"))
        dev, W = m.weight.device, m.weight.data.cpu()
        n_in = W.shape[1]
        cols = np.arange(n_in) if e.get("cols", "all") == "all" else np.asarray(e["cols"], dtype=np.int64)
        Wf, rep = X.apply_edit(W, np.asarray(e["u"], dtype=np.float64), float(e["beta"]), cols)  # the exporter's arithmetic (CPU, fp32 -> bf16)
        m.weight.data.copy_(Wf.to(dev)); rep["tensor"] = e["tensor"]; reps.append(rep)
    return reps


def probe(arm_file: str | None, limit: int = 0, name: str | None = None) -> dict:
    """Forward the (optionally edited) model over the HOLD documents and compare the drafter's tap inputs at the stored
    (strided) positions with the P7' dumps. Pairing: the dumps were written in this exact order (document order, chunk order,
    class order L / P / H, stride counters per document)."""
    import torch

    from src.gates.common import engine

    OUT.mkdir(parents=True, exist_ok=True)
    docs = hold_docs(limit)
    meta = json.loads((DIRS / "collect.json").read_text()); NL, D = meta["n_layers"] + 2, meta["D"]
    directions = json.loads((DIRS / "directions.json").read_text())
    u_tap = {t: torch.from_numpy(np.asarray(directions["u_L"][t], dtype=np.float32)) for t in TAPS}
    base = engine(); model = base.model; dev = base.device
    edits = json.loads(Path(arm_file).read_text())["edits"] if arm_file else []
    erep = apply_edits(model, edits)
    hooks, cap = [], []
    for t in TAPS:  # tap t = residual AFTER layer t-1 = output of layer t-1 (index t in the collect's stack)
        layer = model.model.layers[t - 1]
        hooks.append(layer.register_forward_hook(lambda m, i, o, t=t: cap.append((t, (o[0] if isinstance(o, tuple) else o)[0]))))
    n_h = meta["hold_n"]
    dumps = {c: np.memmap(DIRS / f"hold_{c}.bin", dtype=np.uint16, mode="r", shape=(n_h[c], NL, D)) if n_h[c] else None for c in CLASSES}
    cur = {c: 0 for c in CLASSES}; cnt = {c: 0 for c in CLASSES}
    acc = {(t, c): {"n": 0, "d2": 0.0, "h1": np.zeros(D, dtype=np.float64), "h2": 0.0, "u_ref": 0.0, "u_new": 0.0, "max_abs": 0.0} for t in TAPS for c in CLASSES}
    t0 = time.time()
    for di, d in enumerate(docs):
        ids = [int(t) for t in d["ids"]]; T = len(ids); pc = pos_classes(d)
        for a, b, l0 in chunks_of(T):
            cap.clear()
            with torch.inference_mode():
                model.model(input_ids=torch.tensor([ids[l0:b]], dtype=torch.long, device=dev), use_cache=False)
            new = {t: x[-(b - a):].float() for t, x in cap}
            for ci, c in enumerate(CLASSES):
                ii = np.nonzero(pc[a:b] == (ci + 1))[0]
                if not len(ii):
                    continue
                g = ii + cnt[c]; keep = ii[g % STRIDE[c] == 0]; cnt[c] += len(ii)
                if not len(keep):
                    continue
                k = len(keep)
                ref = torch.from_numpy(np.ascontiguousarray(dumps[c][cur[c] : cur[c] + k][:, TAPS, :])).view(torch.bfloat16).float()  # (k, 5, D)
                assert ref.shape[0] == k, (ref.shape, k)
                newt = torch.stack([new[t][torch.from_numpy(keep).to(dev)] for t in TAPS], 1).cpu()  # (k, 5, D)
                for ti, t in enumerate(TAPS):
                    r_, n_ = ref[:, ti], newt[:, ti]; A = acc[(t, c)]
                    A["n"] += k; A["d2"] += float(((n_ - r_) ** 2).sum()); A["h2"] += float((r_ ** 2).sum()); A["h1"] += r_.double().sum(0).numpy()
                    A["u_ref"] += float((r_ @ u_tap[t]).sum()); A["u_new"] += float((n_ @ u_tap[t]).sum()); A["max_abs"] = max(A["max_abs"], float((n_ - r_).abs().max()))
                cur[c] += k
        if (di + 1) % 20 == 0 or di == len(docs) - 1:
            print(f"[{time.time() - t0:.0f}s] {di + 1}/{len(docs)} docs; rows L/P/H = {cur['L']}/{cur['P']}/{cur['H']}; peak VRAM {base.vram_peak_gb():.2f} GB", flush=True)
    for h in hooks:
        h.remove()
    rows = []
    for t in TAPS:
        for c in CLASSES:
            A = acc[(t, c)]
            if A["n"] == 0:
                continue
            k = A["n"] * D
            var = np.maximum(A["h2"] / A["n"] - (A["h1"] / A["n"]) ** 2, 0.0)  # per-coordinate variance of the reference state over the class positions
            sd = float(np.sqrt(var).mean())  # mean per-coordinate sd = the natural variation of the drafter's input on this class
            rows.append({"tap": t, "residual_after_layer": t - 1, "class": c, "n": A["n"], "rms_delta": (A["d2"] / k) ** 0.5, "sd_ref": sd, "delta_over_ref_sd": ((A["d2"] / k) ** 0.5) / max(sd, 1e-12),
                         "mean_proj_u_ref": A["u_ref"] / A["n"], "mean_proj_u_new": A["u_new"] / A["n"], "max_abs": A["max_abs"]})
    res = {"arm": arm_file, "name": name or ("unedited" if not arm_file else Path(arm_file).stem), "smoke": bool(limit), "n_docs": len(docs), "rows_used": cur, "expected_rows": n_h,
           "edits": [{k: r[k] for k in ("tensor", "beta", "n_cols", "rel_frobenius_change")} for r in erep], "taps": TAPS, "elapsed_s": round(time.time() - t0, 1), "table": rows}
    tag = "smoke" if limit else "full"
    (OUT / f"probe_{res['name']}_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"arm": res["name"], "rows_used": cur, "expected": n_h, "max_abs": max((r["max_abs"] for r in rows), default=0.0)}))
    for r in rows:
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "select", "arms", "probe"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lambda", dest="lam", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--sums", default=None, help="select: channel-moment file (default runs/p8/tau/hold_sums.npz)")
    ap.add_argument("--out-dir", default=None, help="select: arm output directory (default runs/p8/arms)")
    ap.add_argument("--res-file", default=None, help="select: result json (default runs/p8/tau/select.json)")
    ap.add_argument("--arm", default=None, help="probe: edit.json of an arm (default: the unedited model = pairing check)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.limit)
    elif args.cmd == "select":
        r = select(args.lam, args.top, args.sums, ROOT / args.out_dir if args.out_dir else ARMS, ROOT / args.res_file if args.res_file else None)
        for w in r["writers"]:
            print(json.dumps({k: (v if not isinstance(v, float) else round(v, 5)) for k, v in w.items() if k not in ("top_col_s_p_tau", "top_col_s_p_top64")}))
    elif args.cmd == "arms":
        print(json.dumps(build_beta_arms()))
    else:
        probe(args.arm, args.limit, args.name)


if __name__ == "__main__":
    main()
