"""P8' Step 4 (D57, REPORT §19): acceptance of an editor's edit against E* on DEV-EDIT at budget B*.

  python src/eval/step4_score.py --run-id p8_front_ed_<session>_b<B> [--b B]

Reads the run (outputs.jsonl + stock evaluator output) and the DEV-EDIT frontier (runs/p8/frontier_dev_edit.json) for the E*+B
point. Accepted iff pass >= pass(E*+B) - 2 problems AND forwards/solve < forwards/solve(E*+B). Writes runs/<run>/step4_score.json.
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


def score(run_id: str, b: int | None = None) -> dict:
    cfg = json.loads((ROOT / "runs" / run_id / "config.json").read_text())
    b = b or int(cfg["thinking_budget_B"])
    fe = json.loads((ROOT / "runs/p8/frontier_dev_edit.json").read_text())
    e = fe["points"]["E*"].get(str(b)); a = fe["points"]["A0"].get(str(b))
    base = ROOT / "runs" / fe["points"]["A0"]["None"]["run"]
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (base / "outputs.jsonl").read_text().splitlines() if l.strip()}
    p = point(run_id, list(rows), rows, load_eval(fe["points"]["A0"]["None"]["run"]))
    out = {"run": run_id, "B": b, "editor_point": p, "E_star_point": e, "A0_point": a}
    if p and e and e.get("forwards_per_solve"):
        c1 = p["pass"] >= e["pass"] - 2; c2 = p["forwards_per_solve"] is not None and p["forwards_per_solve"] < e["forwards_per_solve"]
        out.update({"pass_ok": c1, "forwards_ok": c2, "accepted": bool(c1 and c2), "pass_delta_vs_E_star": p["pass"] - e["pass"], "fps_ratio_vs_E_star": (p["forwards_per_solve"] / e["forwards_per_solve"]) if p["forwards_per_solve"] else None,
                    "rule": "D57: pass >= pass(E*+B*) - 2 AND forwards/solve < forwards/solve(E*+B*)"})
    else:
        out["error"] = "missing E*+B point or run"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--b", type=int, default=None)
    a = ap.parse_args()
    out = score(a.run_id, a.b)
    print(json.dumps(out, indent=1))
    (ROOT / "runs" / a.run_id / "step4_score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
