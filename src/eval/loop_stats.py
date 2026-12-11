"""P7' Step 1: loop statistics of the greedy SELECT corpus (FIT / HOLD) and the A0 DEV runs; rounds spent after onset.

  python src/eval/loop_stats.py --out runs/p7/step1_loops.json

Rounds after onset: exact for the 106 HOLD problems from the P5b' round trace (runs/p5b_roundtrace/rounds.jsonl: per-round
commit lengths); everywhere else approximated as tokens_after / tau_answer (tau = completion_tokens / spec_verify_ct).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.loops import analyse_ids, loop_period, summarize, unit_kind  # noqa: E402
from src.eval.metrics import load_eval  # noqa: E402


def q(xs, f):
    xs = sorted(xs)
    return float(xs[min(len(xs) - 1, int(f * len(xs)))]) if xs else None


def rounds_after_onset_trace(qid: str, onset: int, trace: dict) -> int | None:
    r = trace.get(qid)
    if r is None:
        return None
    cum, k = 0, 0
    for c in r["rounds"]:
        if cum >= onset:
            return len(r["rounds"]) - k
        cum += c
        k += 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/p7/step1_loops.json")
    args = ap.parse_args()
    split = json.loads((ROOT / "runs/p5/split.json").read_text())
    fit, hold = set(split["FIT"]), set(split["HOLD"])
    trace = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/p5b_roundtrace/rounds.jsonl").read_text().splitlines() if l.strip()}
    out = {}
    corpora = [("SELECT-FIT", ROOT / "runs/p5_select_greedy/outputs.jsonl", fit, None), ("SELECT-HOLD", ROOT / "runs/p5_select_greedy/outputs.jsonl", hold, None),
               ("DEV-EDIT", ROOT / "runs/lfm2_a0_dev_edit_ctx32k/outputs.jsonl", None, "lfm2_a0_dev_edit_ctx32k"), ("DEV-VAL", ROOT / "runs/lfm2_a0_dev_val_ctx32k/outputs.jsonl", None, "lfm2_a0_dev_val_ctx32k")]
    for name, path, only, ev_id in corpora:
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if only is not None:
            rows = [r for r in rows if r["question_id"] in only]
        ev = load_eval(ev_id) if ev_id else None
        per = []
        for r in rows:
            g = r.get("gen_ids")
            if g is None:
                from transformers import AutoTokenizer

                from src.model.base import t3_model_dir
                tok = AutoTokenizer.from_pretrained(t3_model_dir())
                g = tok.encode(r["text"], add_special_tokens=False)
            a = analyse_ids(g)
            tau = (r.get("nfe") or {}).get("tau")
            nfe = (r.get("nfe") or {}).get("nfe_tgt")
            passes = ev[r["question_id"]] if ev else None
            rounds_after = rounds_after_onset_trace(r["question_id"], a["onset"], trace) if (a["onset"] is not None and name == "SELECT-HOLD") else (
                (a["loop_share"] * r["out_tokens"] / tau) if (a["onset"] is not None and tau) else None)
            per.append({"question_id": r["question_id"], "finish": r["finish"], "truncated": r["truncated"], "pass": passes, "n_gen": a["n_gen"], "out_tokens": r["out_tokens"],
                        "onset": a["onset"], "loop_share": a["loop_share"], "label": a["label"], "max_rep": a["max_rep"],
                        "period": loop_period(g, a["onset"]) if a["onset"] is not None else None, "unit": unit_kind(loop_period(g, a["onset"])) if a["onset"] is not None else None,
                        "nfe_tgt": nfe, "tau": tau, "rounds_after_onset": rounds_after, "rounds_after_exact": (name == "SELECT-HOLD" and a["onset"] is not None and r["question_id"] in trace)})
        toks = sum(p["n_gen"] for p in per)
        after = sum(p["loop_share"] * p["n_gen"] for p in per)
        nfe = sum(p["nfe_tgt"] or 0 for p in per)
        r_after = [p["rounds_after_onset"] for p in per if p["rounds_after_onset"] is not None]
        loopers = [p for p in per if p["label"] == "loop"]
        nonl = [p for p in per if p["label"] != "loop"]
        trunc = [p for p in per if p["truncated"]]
        onsets = [p["onset"] for p in loopers]
        periods = [p["period"] for p in loopers if p["period"]]
        res = {
            "n": len(per), "tokens": toks, "nfe_total": nfe, "n_loop": len(loopers), "n_borderline": sum(p["label"] == "borderline" for p in per), "n_clean": sum(p["label"] == "clean" for p in per),
            "loop_token_share": after / toks, "looper_share": len(loopers) / len(per),
            "truncated": len(trunc), "truncated_share": len(trunc) / len(per), "truncated_loop": sum(p["label"] == "loop" for p in trunc), "truncated_tokens_share": sum(p["n_gen"] for p in trunc) / toks,
            "tokens_share_truncated_and_loop": sum(p["n_gen"] for p in trunc if p["label"] == "loop") / toks,
            "onset_median": statistics.median(onsets) if onsets else None, "onset_p90": q(onsets, 0.9), "onset_p10": q(onsets, 0.1), "onset_max": max(onsets) if onsets else None,
            "loop_share_of_loopers_mean": statistics.mean(p["loop_share"] for p in loopers) if loopers else None,
            "rounds_after_onset_total": sum(r_after) if r_after else None, "rounds_share_after_onset": (sum(r_after) / nfe) if r_after and nfe else None,
            "rounds_after_method": "exact (P5b' round trace)" if name == "SELECT-HOLD" else "tokens_after / tau_answer",
            "pass_loop": (sum(p["pass"] for p in loopers) / len(loopers)) if (ev and loopers) else None, "pass_nonloop": (sum(p["pass"] for p in nonl) / len(nonl)) if (ev and nonl) else None,
            "pass_clean": (sum(p["pass"] for p in per if p["label"] == "clean") / max(sum(p["label"] == "clean" for p in per), 1)) if ev else None,
            "n_pass_loop": sum(1 for p in loopers if p["pass"]) if ev else None, "n_pass_nonloop": sum(1 for p in nonl if p["pass"]) if ev else None,
            "loop_unit_kinds": {k: sum(1 for p in loopers if p["unit"] == k) for k in set(p["unit"] for p in loopers)},
            "period_median": statistics.median(periods) if periods else None, "period_p10": q(periods, 0.1), "period_p90": q(periods, 0.9),
            "pass_overall": (sum(p["pass"] for p in per) / len(per)) if ev else None,
            "nfe_per_solve": (nfe / sum(1 for p in per if p["pass"])) if (ev and sum(1 for p in per if p["pass"])) else None,
            "truncated_pass": sum(1 for p in trunc if ev and p["pass"]),
        }
        out[name] = {"summary": res, "per_answer": per}
        print(name, json.dumps(res))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
