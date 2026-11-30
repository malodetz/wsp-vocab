"""Assemble a rows.npz for tools/export_t3.py from gate outputs (P5'):

  .venv/bin/python tools/rows_t3.py --ids <ids.txt | tokens.json | npz> --E_in <npz> [--U_out <npz>] [--disable-all | --disabled a,b,c | --disabled-from tokens.json]
                              --out <rows.npz> [--markov last-first|none]

E_in rows come from the input gate (rows_E_in_<variant>.npz: ids, E_in), U_out from the output gate (rows_U_kept.npz: ids, U_out);
ids = the surviving set (ids of a TokenPatch tokens.json, or an npz with an 'ids' array, or a text file). Markov rows (S-D,
SPEC §6.2): markov_w1[a] := w1[t_k], markov_w2[a] := w2[t_1] (drafter @458ceda, read-only). `b` is never written (no bias on T3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tok.patch import TokenPatch  # noqa: E402


def load_ids(p: str) -> tuple[list[int], dict[int, tuple]]:
    path = Path(p)
    if path.suffix == ".json":
        tp = TokenPatch.load(path)
        return sorted(tp.seq_of), dict(tp.seq_of)
    if path.suffix == ".npz":
        ids = [int(a) for a in np.load(path)["ids"]]
        tok = ROOT / "runs/p3/TS3-2982/tokens.json"
        seqs = dict(TokenPatch.load(tok).seq_of)
        return sorted(ids), {a: seqs[a] for a in ids}
    ids = sorted(int(x) for x in path.read_text().replace(",", "\n").split() if x.strip())
    seqs = dict(TokenPatch.load(ROOT / "runs/p3/TS3-2982/tokens.json").seq_of)
    return ids, {a: seqs[a] for a in ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--E_in", required=True)
    ap.add_argument("--U_out", default=None)
    ap.add_argument("--disable-all", action="store_true", help="every id: output row = original reservoir row (input-role test export)")
    ap.add_argument("--disabled", default=None, help="comma-separated ids to disable")
    ap.add_argument("--disabled-from", default=None, help="tokens.json whose 'disabled' list names the ids to disable")
    ap.add_argument("--markov", default="last-first", choices=["last-first", "none"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids, seqs = load_ids(args.ids)
    e = np.load(ROOT / args.E_in if not Path(args.E_in).is_absolute() else args.E_in)
    e_map = {int(a): e["E_in"][i] for i, a in enumerate(e["ids"])}
    E_in = np.stack([e_map[a] for a in ids]).astype(np.float32)
    rows = {"ids": np.asarray(ids, dtype=np.int64), "E_in": E_in}
    if args.U_out:
        u = np.load(ROOT / args.U_out if not Path(args.U_out).is_absolute() else args.U_out)
        u_map = {int(a): u["U_out"][i] for i, a in enumerate(u["ids"])}
        missing = [a for a in ids if a not in u_map]
        assert not missing, f"U_out rows missing for {missing[:5]} ({len(missing)} ids)"
        rows["U_out"] = np.stack([u_map[a] for a in ids]).astype(np.float32)
    if args.markov == "last-first":
        from src.guard.kernel import DrafterView

        dv = DrafterView()
        rows["markov_w1"] = np.stack([dv.markov_w1[seqs[a][-1]] for a in ids]).astype(np.float32)
        rows["markov_w2"] = np.stack([dv.markov_w2[seqs[a][0]] for a in ids]).astype(np.float32)
    dis = set()
    if args.disable_all:
        dis |= set(ids)
    if args.disabled:
        dis |= {int(x) for x in args.disabled.split(",") if x.strip()}
    if args.disabled_from:
        dis |= {int(x) for x in TokenPatch.load(args.disabled_from).disabled}
    assert dis <= set(ids), "disabled ids must belong to the set"
    rows["disabled"] = np.asarray(sorted(dis), dtype=np.int64)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **rows)
    print(json.dumps({"out": str(out), "m": len(ids), "n_disabled": len(dis), "has_U_out": "U_out" in rows, "markov": args.markov, "E_in_row_norm_mean": float(np.linalg.norm(E_in, axis=1).mean())}))


if __name__ == "__main__":
    main()
