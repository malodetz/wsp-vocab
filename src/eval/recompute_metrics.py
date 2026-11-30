"""P5' step 0b/0c: recompute the emission and cross-check metrics of FINISHED SGLang runs from their stored outputs.jsonl
(no GPU): adds the corrected D21 fields (first-emission precision, legacy spurious_rate_of_emitted flagged as such, the
patch-aware cross-check) to runs/<run>/metrics.json. Nothing else in metrics.json is touched.

  .venv/bin/python src/eval/recompute_metrics.py <run_id> [<run_id> ...] [--output-gate <gate.json>]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.emissions import classify, first_divergence, offline_false_emission, spans_from_gen_ids, summarize  # noqa: E402
from src.eval.sglang_run import cross_check_ok, cross_check_row  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def recompute(run_id: str, output_gate: str | None = None) -> dict:
    rdir = ROOT / "runs" / run_id
    cfg = json.loads((rdir / "config.json").read_text())
    metrics = json.loads((rdir / "metrics.json").read_text())
    rows = [json.loads(l) for l in (rdir / "outputs.jsonl").read_text().splitlines() if l.strip()]
    xc = [cross_check_row(r) for r in rows]
    metrics["nfe"]["cross_check_first5"] = xc[:5]
    metrics["nfe"]["cross_check_ok"] = cross_check_ok(xc)
    metrics["nfe"]["cross_check_rule"] = "P5' step 0c (patch-aware, recomputed): completion_tokens == len(output_ids) [+1 at EOS] for every request and spec_verify_ct <= completion_tokens"
    metrics["nfe"]["canonical_reencode_gap_first5"] = [x["canonical_reencode_gap"] for x in xc[:5]]
    pfile = (cfg.get("patch") or {}).get("file")
    if pfile and (ROOT / pfile).exists():
        from tokenizers import Tokenizer

        from src.model.base import t3_model_dir

        patch = TokenPatch.load(ROOT / pfile)
        hf = Tokenizer.from_file(str(Path(t3_model_dir()) / "tokenizer.json"))
        m0_id = (cfg.get("patch") or {}).get("m0_run") or f"lfm2_a0_{cfg['part']}_ctx32k"
        m0 = {}
        for l in (ROOT / "runs" / m0_id / "outputs.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l); m0[r["question_id"]] = r["text"]
        per_answer = []
        for r in rows:
            if r["question_id"] in m0 and r.get("gen_ids"):
                em = classify(spans_from_gen_ids(r["gen_ids"], patch, hf)[1], m0[r["question_id"]], first_divergence(r["text"], m0[r["question_id"]]))
                per_answer.append({"broken": False, "passes": False, "emissions": em})
        toktext = {nid: hf.decode(patch.expand([nid]), skip_special_tokens=False) for nid in patch.seq_of}
        _, tot = summarize(per_answer, patch, toktext)
        emitted = sum(r.get("n_merged_emitted", 0) for r in rows)
        fe = tot["first_emission"]
        mt = metrics.setdefault("merged_tokens", {})
        mt.update({"first_emission_precision": fe["first_emission_precision"], "answers_with_emission": fe["n_answers_with_emission"], "first_correct": fe["first_correct"], "first_spurious": fe["first_spurious"], "per_token_first_spurious": fe["per_token_first_spurious"],
                   "spurious_rate_of_emitted_note": "LEGACY (P4' D21): spurious / all emitted merged tokens (the 'after' sink is in the denominator); not a criterion since P5'"})
        off = None
        if output_gate:
            og = offline_false_emission(ROOT / output_gate, tokens_sha256=(cfg.get("patch") or {}).get("sha256"))
            mt["offline_false_emission"] = og
            off = og.get("false_emission_rate")
        metrics["d21"] = {"rule": "D21 (P5' corrected, D27): pass@1 vs A0 >= -3 pp AND steps per solve < A0 AND first-emission precision >= 0.99 AND offline teacher-forced false-emission rate <= 0.01 (when an output gate is given); legacy spurious_rate_of_emitted is reported only",
                          "first_emission_precision": fe["first_emission_precision"], "first_emission_ok": (fe["first_emission_precision"] is not None and fe["first_emission_precision"] >= 0.99), "offline_false_emission_rate": off, "offline_false_emission_ok": (off <= 0.01) if off is not None else None}
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"run": run_id, "cross_check_ok": metrics["nfe"]["cross_check_ok"], "first_emission_precision": metrics.get("d21", {}).get("first_emission_precision"), "first_spurious": (metrics.get("merged_tokens") or {}).get("first_spurious"), "legacy_spurious_rate_of_emitted": (metrics.get("merged_tokens") or {}).get("spurious_rate_of_emitted")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--output-gate", default=None)
    args = ap.parse_args()
    for r in args.runs:
        print(json.dumps(recompute(r, args.output_gate)))


if __name__ == "__main__":
    main()
