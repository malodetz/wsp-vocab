"""P8' Step 3 (D56, REPORT §19): confirmation of D52 on DEV-VAL (seen once, by the orchestrator only).

  python src/eval/confirm_score.py [--b-star B] [--json out.json] [--smoke-rides a0=<rid>,e=<rid>,a0none=<rid>,a1b=<rid>]

Inputs: the DEV-EDIT frontier (runs/p8/frontier_dev_edit.json) for the margins, the DEV-VAL runs p8_front_A0_b<B*>_dev_val and
p8_front_<arm>_b<B*>_dev_val, and the DEV-VAL references A0 (lfm2_a0_dev_val_ctx32k) and A1b-8192 (lfm2_a1b8192_dev_val_ctx32k).
B* = the smallest B whose DEV-EDIT point satisfies D52 (a). Confirmed iff
 (a') pass(E*+B*) - pass(A0+B*) on DEV-VAL has the sign of the DEV-EDIT margin and |margin| >= half of it, at forwards/solve <= 1.05 x (A0+B*);
 (b') the D52 (b) clause that held on DEV-EDIT holds on DEV-VAL with the margin halved the same way (dominates A1b-8192: margin over the
     DEV-VAL A1b-8192 reference >= half the DEV-EDIT margin at forwards/solve <= 1.15 x A1b-8192; or A0-match: pass >= A0 at <= 0.90 x A1b-8192,
     margin over A0 >= half the DEV-EDIT margin over A0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.frontier_score import point  # noqa: E402
from src.eval.metrics import load_eval  # noqa: E402

VAL = {"a0none": "lfm2_a0_dev_val_ctx32k", "a1b": "lfm2_a1b8192_dev_val_ctx32k"}


def b_star_of(fe: dict) -> int | None:
    oks = [x["B"] for x in fe["d52"]["a"] if x["ok"]]
    return min(oks) if oks else None


def confirm(fe: dict, b: int, rides: dict | None = None) -> dict:
    arm = fe["E_star"].replace("p7_screen_", "").replace("p8_screen_", "").replace("_greedy", "")
    r = {"a0": f"p8_front_A0_b{b}_dev_val", "e": f"p8_front_{arm}_b{b}_dev_val", **VAL}
    r.update(rides or {})
    base = ROOT / "runs" / r["a0none"]
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (base / "outputs.jsonl").read_text().splitlines() if l.strip()}
    ev = load_eval(r["a0none"])
    P = {k: point(v, list(rows), rows, ev) for k, v in r.items()}
    out = {"b_star": b, "runs": r, "points": P}
    if any(v is None for v in P.values()):
        out["error"] = "missing run(s): " + ",".join(k for k, v in P.items() if v is None)
        return out
    de_e, de_a = fe["points"]["E*"][str(b)], fe["points"]["A0"][str(b)]
    de_a0, de_a1b = fe["points"]["A0"]["None"], fe["points"]["A0"]["8192"]
    a, e, a0, a1b = P["a0"], P["e"], P["a0none"], P["a1b"]
    m_de = de_e["pass@1"] - de_a["pass@1"]; m_dv = e["pass@1"] - a["pass@1"]
    a_ok = {"sign_ok": (m_dv > 0) if m_de > 0 else (m_dv < 0), "margin_dev_edit_pp": 100 * m_de, "margin_dev_val_pp": 100 * m_dv, "half_margin_ok": abs(m_dv) >= 0.5 * abs(m_de),
            "fps_ok": e["forwards_per_solve"] <= 1.05 * a["forwards_per_solve"], "fps_e": e["forwards_per_solve"], "fps_a0": a["forwards_per_solve"]}
    a_ok["ok"] = bool(a_ok["sign_ok"] and a_ok["half_margin_ok"] and a_ok["fps_ok"])
    de_dom = de_e["pass@1"] - de_a1b["pass@1"]; dv_dom = e["pass@1"] - a1b["pass@1"]
    de_match = de_e["pass@1"] - de_a0["pass@1"]; dv_match = e["pass@1"] - a0["pass@1"]
    dom = {"dev_edit_held": de_e["pass"] >= de_a1b["pass"] + 5 and de_e["forwards_per_solve"] <= 1.15 * de_a1b["forwards_per_solve"],
           "margin_dev_edit_pp": 100 * de_dom, "margin_dev_val_pp": 100 * dv_dom, "half_margin_ok": (dv_dom > 0) and (dv_dom >= 0.5 * de_dom), "fps_ok": e["forwards_per_solve"] <= 1.15 * a1b["forwards_per_solve"]}
    dom["ok"] = bool(dom["dev_edit_held"] and dom["half_margin_ok"] and dom["fps_ok"])
    match = {"dev_edit_held": de_e["pass"] >= de_a0["pass"] and de_e["forwards_per_solve"] <= 0.90 * de_a1b["forwards_per_solve"],
             "margin_dev_edit_pp": 100 * de_match, "margin_dev_val_pp": 100 * dv_match, "half_margin_ok": (e["pass@1"] >= a0["pass@1"]) and (dv_match >= 0.5 * de_match), "fps_ok": e["forwards_per_solve"] <= 0.90 * a1b["forwards_per_solve"]}
    match["ok"] = bool(match["dev_edit_held"] and match["half_margin_ok"] and match["fps_ok"])
    out.update({"a": a_ok, "b": {"dominates": dom, "a0_match": match, "ok": dom["ok"] or match["ok"]}})
    out["confirmed"] = bool(a_ok["ok"] and out["b"]["ok"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-star", type=int, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--smoke-rides", default=None, help="test only: override run ids a0=<rid>,e=<rid>,a0none=<rid>,a1b=<rid>")
    args = ap.parse_args()
    fe = json.loads((ROOT / "runs/p8/frontier_dev_edit.json").read_text())
    b = args.b_star or b_star_of(fe)
    rides = dict(x.split("=") for x in args.smoke_rides.split(",")) if args.smoke_rides else None
    b = b or 12288
    out = confirm(fe, b, rides)
    out["points"] = {k: (None if v is None else {kk: vv for kk, vv in v.items() if kk != "vs_A0_none"}) for k, v in out.get("points", {}).items()}
    print(json.dumps(out, indent=1))
    (ROOT / "runs/p8/confirm_dev_val.json").write_text(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
