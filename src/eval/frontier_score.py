"""P8' Step 2 (D52, REPORT §19): the pass@1-vs-forwards frontier under a thinking budget on DEV-EDIT and the D52 decision.

  python src/eval/frontier_score.py [--part dev_edit|dev_val] [--select runs/p8/step1_select.json] [--json out.json]

Points: A0 and E* at B in {none, 8192, 12288, 16384} (a missing run is reported as absent, never substituted). Per point:
pass count / pass@1, fixed / broken vs A0 without budget (paired), forwards per solve = sum(spec_verify_ct over all problems) /
passes, total target forwards, forced continuations (= continuation prefill forwards, reported separately), tau pooled,
truncation, tokens, decode tok/s. D52: (a) for some B: pass(E*+B) >= pass(A0+B) + 5 AND fps(E*+B) <= 1.05 x fps(A0+B);
(b) some E* point: pass >= pass(A1b-8192) + 5 at fps <= 1.15 x fps(A1b-8192), or pass >= pass(A0) at fps <= 0.90 x fps(A1b-8192).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import bootstrap_ci, load_eval, mcnemar_exact  # noqa: E402

BUDGETS = (8192, 12288, 16384)
P7_ARM_RUNS = {  # the default E* (P7' arm E1 beta = 1 top-64): its DEV-EDIT points exist
    "p7_screen_E1_b1_top64_greedy": {"none": "p7_dev_edit_E1_b1_top64", 8192: "p7_dev_edit_E1_b1_top64_a1b8192"},
}
A0_RUNS = {"dev_edit": {"none": "lfm2_a0_dev_edit_ctx32k", 8192: "p7_dev_edit_A1b8192_only", 12288: "p8_front_A0_b12288", 16384: "p8_front_A0_b16384"},
           "dev_val": {"none": "lfm2_a0_dev_val_ctx32k", 8192: "lfm2_a1b8192_dev_val_ctx32k"}}


def point(run_id: str, qids: list[str] | None, base_rows: dict, base_ev: dict) -> dict | None:
    d = ROOT / "runs" / run_id
    if not (d / "outputs.jsonl").exists() or not (d / "metrics_eval.json").exists() and not (d / "custom_outputs_codegeneration_output_eval_all.json").exists():
        return None
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (d / "outputs.jsonl").read_text().splitlines() if l.strip()}
    ev = load_eval(run_id)
    qs = [q for q in (qids or rows) if q in rows and q in ev]
    if base_rows:
        qs = [q for q in qs if q in base_rows and q in base_ev]
    fwd = sum(rows[q]["nfe"]["nfe_tgt"] for q in qs); tok = sum(rows[q]["out_tokens"] for q in qs); ps = sum(1 for q in qs if ev[q])
    xs = [ev[q] for q in qs]; ms = [base_ev[q] for q in qs] if base_ev else xs
    pt, lo, hi = bootstrap_ci(xs, ms)
    fixed = sum(1 for q in qs if ev[q] and base_ev and not base_ev[q]); broken = sum(1 for q in qs if base_ev and base_ev[q] and not ev[q])
    m = json.loads((d / "metrics.json").read_text())
    return {"run": run_id, "n": len(qs), "pass": ps, "pass@1": ps / max(len(qs), 1), "forwards_total": fwd, "forwards_per_solve": (fwd / ps) if ps else None, "tokens_total": tok,
            "tau_pooled": (tok / fwd) if fwd else None, "truncated": sum(1 for q in qs if rows[q]["truncated"]),
            "forced_continuations": sum(1 for q in qs if len(rows[q]["nfe"].get("phases") or []) > 1), "retractions": sum(int(rows[q]["nfe"].get("num_retractions") or 0) for q in qs),
            "vs_A0_none": {"delta_pp": 100 * pt, "ci95": [100 * lo, 100 * hi], "fixed": fixed, "broken": broken, "mcnemar_p": mcnemar_exact(fixed, broken)} if base_ev else None,
            "decode_tok_per_s": m["nfe"].get("decode_tokens_per_s"), "engine_wall_s": m["nfe"].get("engine_wall_s"), "cross_check_ok": m["nfe"].get("cross_check_ok")}


def frontier(part: str, e_star: str, extra: dict | None = None) -> dict:
    a0 = A0_RUNS[part]
    arm = e_star.replace("p7_screen_", "").replace("p8_screen_", "").replace("_greedy", "")  # the P7' default arm and the P8' arms share the run-id pattern for the new budgets
    e_runs = {b: f"p8_front_{arm}_b{b}" for b in BUDGETS}
    e_runs.update(P7_ARM_RUNS.get(e_star, {}))  # ... while its no-budget and 8k points are the P7' runs
    if extra:
        e_runs.update(extra)
    base_rows = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs" / a0["none"] / "outputs.jsonl").read_text().splitlines() if l.strip()}
    base_ev = load_eval(a0["none"])
    qids = list(base_rows)
    pts = {"A0": {}, "E*": {}}
    for b in (None, *BUDGETS):
        rid = a0.get("none" if b is None else b)
        if rid and point(rid, qids, base_rows, base_ev):
            pts["A0"][str(b)] = point(rid, qids, base_rows, base_ev)
        rid = e_runs.get("none" if b is None else b)
        if rid:
            p = point(rid, qids, base_rows, base_ev)
            if p:
                pts["E*"][str(b)] = p
    # D52
    a1b = pts["A0"].get("8192")
    d52 = {"a": [], "b": [], "a_ok": False, "b_ok": False}
    if a1b and a1b["forwards_per_solve"]:
        for b in BUDGETS:
            e, a = pts["E*"].get(str(b)), pts["A0"].get(str(b))
            if e and a and a["forwards_per_solve"] and e["forwards_per_solve"]:
                c1 = e["pass"] >= a["pass"] + 5; c2 = e["forwards_per_solve"] <= 1.05 * a["forwards_per_solve"]
                d52["a"].append({"B": b, "pass_E": e["pass"], "pass_A0": a["pass"], "pass_gain_ok": c1, "fps_E": e["forwards_per_solve"], "fps_A0": a["forwards_per_solve"], "fps_ok": c2, "ok": bool(c1 and c2)})
        for b, e in pts["E*"].items():
            dom = e["pass"] >= a1b["pass"] + 5 and e["forwards_per_solve"] <= 1.15 * a1b["forwards_per_solve"]
            match = e["pass"] >= pts["A0"]["None"]["pass"] and e["forwards_per_solve"] <= 0.90 * a1b["forwards_per_solve"]
            d52["b"].append({"B": b, "pass_E": e["pass"], "fps_E": e["forwards_per_solve"], "dominates_A1b8192": bool(dom), "matches_A0_at_0.90x_A1b": bool(match), "ok": bool(dom or match)})
        d52["a_ok"] = any(x["ok"] for x in d52["a"]); d52["b_ok"] = any(x["ok"] for x in d52["b"])
    d52["success"] = bool(d52["a_ok"] and d52["b_ok"])
    return {"part": part, "E_star": e_star, "points": pts, "d52": d52}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev_edit")
    ap.add_argument("--select", default="runs/p8/step1_select.json")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    sel = json.loads((ROOT / args.select).read_text()) if (ROOT / args.select).exists() else {"E_star": "p7_screen_E1_b1_top64_greedy"}
    res = frontier(args.part, sel["E_star"])
    res["E_star_label"] = {"E1_b1_top64": "E* = E1 β=1 top-64 (layers 17+18), P7′ arm", "E1_b0p5_top64": "E* = E1 β=0.5 top-64 (layers 17+18)"}.get(sel["E_star"].replace("p7_screen_", "").replace("p8_screen_", "").replace("_greedy", ""), sel["E_star"])
    for arm in ("A0", "E*"):
        for b, p in res["points"][arm].items():
            print(arm, b, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items() if k not in ("run",)}))
    print("D52", json.dumps(res["d52"], indent=1))
    out = ROOT / "runs/p8" / f"frontier_{args.part}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
