"""Print the report-line numbers of one finished arm run (DEV-VAL or TEST): pass@1/Δ/CI, savings (all + A7 eos subset), diagnostics, side effects, use."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
run = sys.argv[1]
rd = ROOT / "runs" / run
e = json.loads((rd / "metrics_eval.json").read_text()) if (rd / "metrics_eval.json").exists() else {}
p = json.loads((rd / "probes" / "probes.json").read_text()) if (rd / "probes" / "probes.json").exists() else {}
m = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
s = json.loads((rd / "side_effects.json").read_text()) if (rd / "side_effects.json").exists() else {}
u = s.get("use") or {}
es = e.get("eos_subset") or {}
r = lambda x: None if x is None else round(x, 4)
out = {
 "run": run, "part": (rd/"config.json").exists() and json.loads((rd/"config.json").read_text()).get("part"),
 "pass@1": r(e.get("pass@1")), "pass@1_M0": r(e.get("pass@1_baseline")), "delta": r(e.get("delta_pass@1")), "ci": [r(e.get("ci95_lo")), r(e.get("ci95_hi"))], "fixed/broken": [e.get("fixed"), e.get("broken")], "p": e.get("mcnemar_p"), "verdict": e.get("verdict_delta"),
 "saving_out": r(e.get("saving_out")), "saving_vs_M0": r(e.get("saving_vs_M0")), "saving_in": r(e.get("saving_in")),
 "eos_subset": {"n": es.get("n_subset"), "out_mean_arm": r(es.get("out_tokens_mean_arm")), "out_mean_M0": r(es.get("out_tokens_mean_M0")), "saving_out": r(es.get("saving_out")), "saving_vs_M0": r(es.get("saving_vs_M0"))},
 "gen": {"out_tokens_mean": r(m.get("out_tokens_mean")), "truncated": r(m.get("truncated_share")), "empty_code": r(m.get("empty_code_share")), "syntax_ok": r(m.get("syntax_ok_share")), "new_ids_emitted": m.get("n_new_ids_emitted_total")},
 "probes": {"n": p.get("n_probes"), "greedy0": p.get("n_probes_greedy0"), "calib_out": r(p.get("calib_out_mean")), "emit_recall": r(p.get("emit_recall")), "emit_fp": r(p.get("emit_fp")), "KL_in_first": r(p.get("KL_in_first_mean")), "KL_in_next8": r(p.get("KL_in_next8_mean")), "top1_first": r(p.get("top1_in_first")), "drift": p.get("drift_old_KL_mean")},
 "per_token": {v["text"]: {"recall": r(v["emit_recall"]), "calib": r(v["calib_out_mean"]), "KL_in": r(v["KL_in_first_mean"])} for v in p.get("per_token", {}).values()},
 "side": {"control_nll_delta": r(s.get("control_nll_delta")), "rows_untouched": s.get("embed_rows_untouched"), "masked_equiv": (s.get("masked_noinput_vs_m0") or {}).get("max_abs_logit_diff_masked_noinput"), "n_changed": s.get("n_changed")},
 "use": {"use_rate": r(u.get("use_rate")), "occurrences": u.get("sequence_occurrences"), "emitted": u.get("new_tokens_emitted"), "syntax_err": r(u.get("syntax_error_share"))},
}
print(json.dumps(out, ensure_ascii=False))
