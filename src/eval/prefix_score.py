"""D31 verdict of the P5' step 3 generation test (after src/eval/evaluate.sh ran on runs/<run-id>/{base,merged}):

  bash src/eval/evaluate.sh $PWD/runs/p5_prefix40/base 8 6 ; bash src/eval/evaluate.sh $PWD/runs/p5_prefix40/merged 8 6
  .venv/bin/python src/eval/prefix_score.py p5_prefix40
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_NAME = "custom_outputs_codegeneration_output_eval_all.json"


def main() -> None:
    run = sys.argv[1]
    rdir = ROOT / "runs" / run
    comp = json.loads((rdir / "compare.json").read_text())
    graded = {}
    for mode in ("base", "merged"):
        p = rdir / mode / EVAL_NAME
        graded[mode] = {x["question_id"]: bool(x["graded_list"][0]) if x["graded_list"] else False for x in json.loads(p.read_text())} if p.exists() else None
    qids = [c["question_id"] for c in comp["per_problem"]]
    pb = sum(graded["base"][q] for q in qids) / len(qids) if graded["base"] else None
    pm = sum(graded["merged"][q] for q in qids) / len(qids) if graded["merged"] else None
    for c in comp["per_problem"]:
        c["pass_base"] = graded["base"][c["question_id"]] if graded["base"] else None
        c["pass_merged"] = graded["merged"][c["question_id"]] if graded["merged"] else None
    ok_p = (pm is not None and pb is not None and pm >= pb - 0.10)
    ok_r = comp["rep8_median_merged"] <= comp["rep8_median_base"] + 0.05
    comp.update({"pass@1_base": pb, "pass@1_merged": pm, "n_pass_base": sum(graded["base"][q] for q in qids) if graded["base"] else None, "n_pass_merged": sum(graded["merged"][q] for q in qids) if graded["merged"] else None,
                 "pass_ok": ok_p, "rep8_ok": ok_r, "d31_pass": bool(ok_p and ok_r)})
    (rdir / "compare.json").write_text(json.dumps(comp, indent=1))
    print(json.dumps({k: comp[k] for k in ("n", "pass@1_base", "pass@1_merged", "n_pass_base", "n_pass_merged", "first_div_tokens_median", "identical_continuation", "rep8_median_base", "rep8_median_merged", "truncated_base", "truncated_merged", "pass_ok", "rep8_ok", "d31_pass")}))


if __name__ == "__main__":
    main()
