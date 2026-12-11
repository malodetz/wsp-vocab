"""P7' Step 3 (SPEC §8 amendment 2026-12-11): build the edit.json of every screening arm from the Step 2 directions.

  .venv/bin/python src/gates/loop_arms.py build --dirs runs/p7/dirs --out runs/p7/arms [--arm NAME ...]

Arms (orchestrator reference, closed form; u_l = normalise(mean_L - mean_H) of the residual AFTER layer l — the space the
writers of layer l write into; both writers of the layer are edited: self_attn.out_proj (attention layers) / conv.out_proj
(conv layers) and feed_forward.w2):
  E1  rank-1 projection on the 2 best layers (17, 18 by HOLD AUC after the P62 fix; the first, buggy analysis said 27, 17): W[:, c] <- W[:, c] - beta u (u . W[:, c]),
      beta in {1, 3, 6} x cols {all, top64}  -> 6 arms (each arm edits both writers of both layers)
  E2  the same with beta = 3, all columns, on a band of 4 consecutive layers centred on 17 (16, 17, 18, 19)
  E3  bias emulation: on the writers with live near-constant channels (layers.17.feed_forward.w2 chan 10397 mean 0.132;
      layers.19.feed_forward.w2 chan 1680 mean -0.155) add -alpha u along those channels, alpha = gap / mean so that the
      constant step along u equals the L-H projection gap at that layer (alpha_vec = -u * gap / mean_c per column)
  E4  control: random unit direction (seed 0) with the same column sets / beta as E1-beta3-top64 on the 2 best layers.
Also: A0 (no edit) is the screen's reference run (the original checkpoints).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BEST_LAYERS = (17, 18)  # D47: highest HOLD AUC of the corrected Step 2 analysis (0.817, 0.804)
BETA = (1.0, 3.0, 6.0)
BAND = (16, 17, 18, 19)  # D47: 4 consecutive layers centred on the best layer
E3_SITES = [("model.layers.17.feed_forward.w2.weight", 17, 10397), ("model.layers.19.feed_forward.w2.weight", 19, 1680)]


def writers_of_layer(layer: int, meta: dict) -> list[dict]:
    return [w for w in meta["writers"] if w["layer"] == layer]


def u_at(directions: dict, layer: int) -> np.ndarray:
    """u_l of the residual after layer l (index layer + 1 in layer_names: embed, layer.0, ..., layer.29, final)."""
    return np.asarray(directions["u_L"][layer + 1], dtype=np.float64)


def build(dirs: Path, out: Path, arms: list[str] | None = None) -> dict:
    directions = json.loads((dirs / "directions.json").read_text())
    meta = json.loads((dirs / "collect.json").read_text())
    W = {w["name"]: w for w in directions["writers"]}
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    built = {}

    def proj_edit(tensor: str, layer: int, beta: float, cols: str, random_u: bool = False) -> dict:
        u = u_at(directions, layer)
        if random_u:
            u = rng.normal(size=u.shape); u /= np.linalg.norm(u)
        wkey = tensor.replace("model.", "").replace(".weight", "")
        c = "all" if cols == "all" else W[wkey]["top64_L"]
        return {"tensor": tensor, "u": u.tolist(), "beta": beta, "cols": c, "layer": layer}

    def arm_edits(layers, beta, cols, random_u=False):
        return [proj_edit(f"model.{w['name']}.weight", layer, beta, cols, random_u) for layer in layers for w in writers_of_layer(layer, meta)]

    spec = {}
    for beta in BETA:
        for cols in ("all", "top64"):
            name = f"E1_b{int(beta)}_{cols}"
            spec[name] = {"arm": "E1", "edits": arm_edits(BEST_LAYERS, beta, cols), "desc": f"rank-1 projection, layers {BEST_LAYERS}, beta {beta}, cols {cols}"}
    spec["E2_band_b3_all"] = {"arm": "E2", "edits": arm_edits(BAND, 3.0, "all"), "desc": f"rank-1 projection, band {BAND}, beta 3, all columns"}
    # E3: constant step along u through live near-constant channels: alpha_vec = -u * (gap / mean_c)
    e3 = []
    for tensor, layer, chan in E3_SITES:
        w = W[tensor.replace("model.", "").replace(".weight", "")]
        nc = next((x for x in w["near_const"] if x["chan"] == chan), None)
        if nc is None:
            continue
        u = u_at(directions, layer)
        gap = directions["layers"][layer + 1]["hold_L_H_mean"][0] - directions["layers"][layer + 1]["hold_L_H_mean"][1]  # mean_L - mean_H of h.u on HOLD (< 0)
        alpha = -gap / nc["mean"]  # the step along u equals -gap (moves L towards H)
        e3.append({"tensor": tensor, "cols": [chan], "alpha_vec": (-u * alpha).tolist(), "col_means": [nc["mean"]], "layer": layer, "gap": gap, "alpha": alpha})
    spec["E3_bias"] = {"arm": "E3", "edits": e3, "desc": "bias emulation on live near-constant channels (17.w2 c10397, 19.w2 c1680); step along u = -(gap L-H)"}
    spec["E4_control_b3_top64"] = {"arm": "E4", "edits": arm_edits(BEST_LAYERS, 3.0, "top64", random_u=True), "desc": "random direction, same layers/columns/beta as E1_b3_top64"}
    for name, s in spec.items():
        if arms and name not in arms:
            continue
        (out / f"{name}.json").write_text(json.dumps({"name": name, **s}, indent=1))
        built[name] = {"arm": s["arm"], "n_edits": len(s["edits"]), "tensors": sorted({e["tensor"] for e in s["edits"]})}
    (out / "arms.json").write_text(json.dumps(built, indent=1))
    return built


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--dirs", default="runs/p7/dirs")
    ap.add_argument("--out", default="runs/p7/arms")
    ap.add_argument("--arm", action="append")
    args = ap.parse_args()
    b = build(ROOT / args.dirs, ROOT / args.out, args.arm)
    for k, v in b.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
