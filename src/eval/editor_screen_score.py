"""P8' Step 4 (D57, REPORT §19): the screen check of an S2 loop-edit editor session (SELECT-FIT subset, SGLang + DSpark).

  python src/eval/editor_screen_score.py make [--n 24] [--baseline p7_screen_A0_greedy]
      -> runs/p8/editor_screen.json (the first n loopers + the first n clean answers of runs/p7/screen_set.json, cap 24,576)
         runs/p8/editor_screen_ref.json (the baseline's numbers on that subset = what the editor must not fall below)
  python src/eval/editor_screen_score.py score --run-id <rid> [--out <check_dir>/screen_score.json]

Score of a run on the subset: pass, target forwards per solve (sum spec_verify_ct / passes), tau, truncation, loop share on
the looper half (D42 labels on the generated ids) and the pass counts of both halves, next to the A0 reference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.loops import analyse_ids  # noqa: E402
from src.eval.metrics import load_eval  # noqa: E402

SUBSET = ROOT / "runs/p8/editor_screen.json"
REF = ROOT / "runs/p8/editor_screen_ref.json"


def make(n: int = 24, baseline: str = "p7_screen_A0_greedy") -> dict:
    ss = json.loads((ROOT / "runs/p7/screen_set.json").read_text())
    sub = {"loopers": ss["loopers"][:n], "nonloopers": ss["nonloopers"][:n], "cap": 24576, "baseline": baseline,
           "rule": f"P8' D57: the first {n} loopers and the first {n} clean answers of the P7' screen (runs/p7/screen_set.json order); A0 configuration, cap 24,576, greedy, DSpark"}
    SUBSET.parent.mkdir(parents=True, exist_ok=True)
    SUBSET.write_text(json.dumps(sub, indent=1))
    ref = score(baseline, sub)
    REF.write_text(json.dumps(ref, indent=1))
    return {"subset": sub, "reference": {k: v for k, v in ref.items() if k != "per_problem"}}


def score(run_id: str, sub: dict | None = None) -> dict:
    sub = sub or json.loads(SUBSET.read_text())
    d = ROOT / "runs" / run_id
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (d / "outputs.jsonl").read_text().splitlines() if l.strip()}
    qids = list(sub["loopers"]) + list(sub["nonloopers"])
    missing = [q for q in qids if q not in rows]
    try:
        ev = load_eval(run_id)
    except FileNotFoundError:
        ev = {}
    ungraded = [q for q in qids if q not in ev]
    loopers = set(sub["loopers"])
    per = []
    for q in qids:
        if q not in rows:
            continue
        r = rows[q]
        g = r.get("gen_ids")
        if g is None:
            from transformers import AutoTokenizer

            from src.model.base import t3_model_dir
            g = AutoTokenizer.from_pretrained(t3_model_dir()).encode(r["text"], add_special_tokens=False)
        a = analyse_ids(g)
        per.append({**a, "question_id": q, "half": "looper" if q in loopers else "nonlooper", "pass": ev.get(q), "nfe": r["nfe"]["nfe_tgt"], "tokens": r["out_tokens"], "truncated": r["truncated"], "tau": r["nfe"]["tau"]})

    def half(h):
        xs = [p for p in per if p["half"] == h]
        return {"n": len(xs), "pass": sum(1 for p in xs if p["pass"]), "n_graded": sum(1 for p in xs if p["pass"] is not None), "loop_share_mean": (sum(p["loop_share"] for p in xs) / len(xs)) if xs else None,
                "n_loop_label": sum(p["label"] == "loop" for p in xs), "truncated": sum(p["truncated"] for p in xs), "nfe": sum(p["nfe"] for p in xs), "tokens": sum(p["tokens"] for p in xs)}
    nfe = sum(p["nfe"] for p in per); tok = sum(p["tokens"] for p in per); ps = sum(1 for p in per if p["pass"])
    taus = [p["tau"] for p in per if p["tau"]]
    out = {"run": run_id, "ok": not missing and not ungraded, "n": len(per), "n_expected": len(qids), "missing": missing, "ungraded": ungraded,
           "pass": ps, "pass@1": ps / max(len(per), 1), "nfe_total": nfe, "forwards_per_solve": (nfe / ps) if ps else None, "tokens_total": tok, "tokens_per_solve": (tok / ps) if ps else None,
           "tau_mean": (sum(taus) / len(taus)) if taus else None, "tau_pooled": (tok / nfe) if nfe else None, "truncated": sum(p["truncated"] for p in per),
           "loop_label": sum(p["label"] == "loop" for p in per), "loop_share_overall": sum(p["loop_share"] * p["n_gen"] for p in per) / max(tok, 1),
           "loopers": half("looper"), "nonloopers": half("nonlooper"), "per_problem": per}
    out["loop_share_loopers"] = out["loopers"]["loop_share_mean"]
    if not ungraded and (ROOT / "runs/p8/editor_screen_ref.json").exists() and run_id != sub.get("baseline"):
        ref = json.loads(REF.read_text())
        out["reference"] = {k: ref.get(k) for k in ("run", "n", "pass", "pass@1", "forwards_per_solve", "tau_mean", "tau_pooled", "truncated", "loop_label", "loop_share_loopers", "loopers", "nonloopers")}
        out["vs_reference"] = {"pass_delta": ps - ref["pass"], "forwards_per_solve_ratio": (out["forwards_per_solve"] / ref["forwards_per_solve"]) if (out["forwards_per_solve"] and ref.get("forwards_per_solve")) else None,
                               "loop_share_loopers_rel": (out["loop_share_loopers"] / ref["loop_share_loopers"]) if (out["loop_share_loopers"] is not None and ref.get("loop_share_loopers")) else None,
                               "tau_delta": (out["tau_mean"] - ref["tau_mean"]) if (out["tau_mean"] is not None and ref.get("tau_mean") is not None) else None}
    if missing or ungraded:
        out["error"] = f"incomplete run: {len(missing)} missing, {len(ungraded)} ungraded of {len(qids)}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--baseline", default="p7_screen_A0_greedy")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "make":
        r = make(a.n, a.baseline)
        print(json.dumps(r["subset"]["loopers"][:3] + ["..."], indent=0)); print(json.dumps(r["reference"], indent=1))
    else:
        s = score(a.run_id)
        if a.out:
            Path(a.out).write_text(json.dumps(s, indent=1))
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_problem",)}, indent=1))


if __name__ == "__main__":
    main()
