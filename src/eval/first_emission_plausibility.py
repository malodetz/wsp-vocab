"""P5b' D39(b) — plausibility of the FIRST merged emission of every answer of a patched run (production temperature T = 0.2).

  .venv/bin/python src/eval/first_emission_plausibility.py --run-id p5b_R1pp_dev_edit --patch <tokens.json> [--T 0.2]

The first emission is the only one guaranteed to lie on a context of ORIGINAL ids (prompt + generated ids before it), so its
plausibility is exact teacher forcing: p_T(t1..tk | h) = prod_j P_T(t_j | h_{c+j-1}) with c = len(context), the base model's
tempered distribution (bf16 head, fp32 softmax). Writes runs/<run>/first_emission_plausibility.json (per answer raw + summary:
share of first emissions with p_T >= 0.01 — the D39(b) bar is >= 0.95).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gates.common import engine  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


@torch.inference_mode()
def run(run_id: str, patch_path: Path, T: float, out: Path | None = None) -> dict:
    rdir = ROOT / "runs" / run_id
    patch = TokenPatch.load(patch_path)
    raw = {json.loads(l)["question_id"]: json.loads(l)["prompt_token_ids"] for l in (rdir / "raw_responses.jsonl").read_text().splitlines() if l.strip()}
    rows = [json.loads(l) for l in (rdir / "outputs.jsonl").read_text().splitlines() if l.strip()]
    base = engine()
    E, dev = base.E, base.device
    t0 = time.time()
    per = []
    for r in rows:
        gen = r.get("gen_ids") or []
        first = next((i for i, t in enumerate(gen) if t in patch.seq_of), None)
        if first is None:
            per.append({"question_id": r["question_id"], "first_emission": None}); continue
        a = int(gen[first]); seq = list(patch.seq_of[a])
        ctx = raw[r["question_id"]] + [int(t) for t in gen[:first]]
        ids = torch.tensor([ctx + seq], dtype=torch.long, device=dev)
        h = base.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        c = len(ctx)
        hs = h[c - 1 : c - 1 + len(seq)]                         # positions predicting t1 .. tk
        z = (hs @ E.T).float() / T
        lp = z - torch.logsumexp(z, dim=-1, keepdim=True)
        logp = [float(lp[j, seq[j]]) for j in range(len(seq))]
        per.append({"question_id": r["question_id"], "first_emission": {"new_id": a, "tok_index": first, "seq": seq, "logp_T": logp, "p_T": float(np.exp(sum(logp)))}})
        del h
    with_e = [p for p in per if p["first_emission"]]
    pts = sorted(p["first_emission"]["p_T"] for p in with_e)
    summ = {"run_id": run_id, "patch": str(patch_path), "T": T, "n_answers": len(per), "n_first_emissions": len(with_e),
            "share_p_ge_0.01": (sum(1 for x in pts if x >= 0.01) / len(pts)) if pts else None, "share_p_ge_0.01_bar_D39b": 0.95,
            "p_T_quantiles_10_25_50_75_90": [pts[int(q * (len(pts) - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if pts else None,
            "per_token": {}, "elapsed_s": round(time.time() - t0, 1)}
    for p in with_e:
        a = str(p["first_emission"]["new_id"]); d = summ["per_token"].setdefault(a, {"n": 0, "n_ge_0.01": 0})
        d["n"] += 1; d["n_ge_0.01"] += int(p["first_emission"]["p_T"] >= 0.01)
    res = {"summary": summ, "per_answer": per}
    (out or rdir / "first_emission_plausibility.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--T", type=float, default=0.2)
    args = ap.parse_args()
    run(args.run_id, ROOT / args.patch, args.T)


if __name__ == "__main__":
    main()
