"""P5b' D39 — metrics of an R1'' rung against A0 (DEV-EDIT), with the D38 plausibility numbers.

  .venv/bin/python src/eval/rung_d39.py --run-id p5b_R1pp_dev_edit --baseline lfm2_a0_dev_edit_ctx32k --gate runs/p5b/plaus/gate/plausibility_gate.json --dspark | --no-drafter

Requires: the stock evaluation of both runs (src/eval/evaluate.sh) and src/eval/metrics.py <run> <baseline> (metrics_eval.json);
for the DSpark variant also src/eval/first_emission_plausibility.py on the run. Reported (D39 b): Δpass@1 vs A0 (>= -3 pp),
target forwards per solve vs A0 (steps/solve), DSpark accept length (τ) vs A0, first-emission plausibility (share with
p_T >= 0.01, >= 0.95), offline harmful rate of the exported rows on HOLD (<= 0.01; D38 per-token numbers, pooled over the
exported tokens: harmful / emissions incl. the conservative off-t1 count). D39 (a) no-drafter rung: pass@1 and tokens per solve.
Writes runs/<run>/d39.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import load_eval  # noqa: E402


def _per_problem(run_id: str) -> dict:
    rows = [json.loads(l) for l in (ROOT / "runs" / run_id / "outputs.jsonl").read_text().splitlines() if l.strip()]
    return {r["question_id"]: r for r in rows}


def summarize(run_id: str, base_id: str, gate: Path | None, drafter: bool) -> dict:
    me = json.loads((ROOT / "runs" / run_id / "metrics_eval.json").read_text())
    x, m = load_eval(run_id), load_eval(base_id)
    common = sorted(set(x) & set(m))
    xr, mr = _per_problem(run_id), _per_problem(base_id)
    solved = [q for q in common if x[q]]
    res = {"run": run_id, "baseline": base_id, "drafter": drafter, "n": len(common), "pass@1": me["pass@1"], "pass@1_baseline": me["pass@1_baseline"], "delta_pass@1": me["delta_pass@1"], "ci95": [me["ci95_lo"], me["ci95_hi"]], "fixed": me["fixed"], "broken": me["broken"], "n_solved": len(solved)}
    tok_x = sum(xr[q]["out_tokens"] for q in common); tok_m = sum(mr[q]["out_tokens"] for q in common)
    res["tokens_per_solve"] = tok_x / max(len(solved), 1); res["tokens_per_solve_baseline"] = tok_m / max(sum(1 for q in common if m[q]), 1)
    res["tokens_total"] = tok_x; res["tokens_total_baseline"] = tok_m
    if drafter:
        nfe_x = sum(xr[q]["nfe"]["nfe_tgt"] for q in common); nfe_m = sum(mr[q]["nfe"]["nfe_tgt"] for q in common)
        res["target_forwards_per_solve"] = nfe_x / max(len(solved), 1); res["target_forwards_per_solve_baseline"] = nfe_m / max(sum(1 for q in common if m[q]), 1)
        res["target_forwards_total"] = nfe_x; res["target_forwards_total_baseline"] = nfe_m
        res["tau_pooled"] = tok_x / nfe_x; res["tau_pooled_baseline"] = tok_m / nfe_m
        res["tau_mean"] = sum(xr[q]["nfe"]["tau"] for q in common if xr[q]["nfe"]["tau"]) / max(sum(1 for q in common if xr[q]["nfe"]["tau"]), 1)
        res["tau_mean_baseline"] = sum(mr[q]["nfe"]["tau"] for q in common if mr[q]["nfe"]["tau"]) / max(sum(1 for q in common if mr[q]["nfe"]["tau"]), 1)
        fp = ROOT / "runs" / run_id / "first_emission_plausibility.json"
        if fp.exists():
            fe = json.loads(fp.read_text())["summary"]
            res["first_emission_plausibility"] = {k: fe[k] for k in ("n_answers", "n_first_emissions", "share_p_ge_0.01", "p_T_quantiles_10_25_50_75_90", "per_token")}
    mg = json.loads((ROOT / "runs" / run_id / "metrics.json").read_text())
    res["merged_tokens"] = {k: (mg.get("merged_tokens") or {}).get(k) for k in ("emitted", "opportunities", "use_rate_pooled", "first_emission_precision", "answers_with_emission")}
    res["truncated_share"] = mg.get("truncated_share"); res["truncated_share_baseline"] = json.loads((ROOT / "runs" / base_id / "metrics.json").read_text()).get("truncated_share")
    if gate and gate.exists():
        g = json.loads(gate.read_text())
        patch_ids = set((json.loads((ROOT / "runs" / run_id / "config.json").read_text()).get("patch") or {}).get("disabled") or []) | set(int(a) for a in _patch_ids(run_id))
        per = {int(t["new_id"]): t for t in g["per_token"]}
        rows = [per[a] for a in patch_ids if a in per and t_has_hold(per[a])]
        em = sum(r["hold"]["emissions"] for r in rows); hm = sum(r["hold"]["harmful"] for r in rows); fp_own = sum(r["hold"]["fp_own"] for r in rows); fp_ext = sum(r["hold"]["fp_ext"] for r in rows)
        res["offline_harmful_rate_HOLD"] = {"exported_tokens": len(rows), "tokens_in_gate": len(rows), "emissions": em, "harmful": hm, "harmful_rate": (hm / em) if em else None, "false_emission_rate_incl_harmless": ((fp_own + fp_ext) / em) if em else None,
                                            "per_token": {str(r["new_id"]): {"rate": r["hold"]["rate"], "recall": r["hold"]["recall"], "emissions": r["hold"]["emissions"]} for r in rows}}
    checks = {"delta_pass@1_ge_-3pp": res["delta_pass@1"] >= -0.03}
    if drafter:
        checks["steps_per_solve_lt_A0"] = res["target_forwards_per_solve"] < res["target_forwards_per_solve_baseline"]
        checks["first_emission_plausibility_ge_0.95"] = (res.get("first_emission_plausibility") or {}).get("share_p_ge_0.01") is not None and res["first_emission_plausibility"]["share_p_ge_0.01"] >= 0.95
    if res.get("offline_harmful_rate_HOLD") and res["offline_harmful_rate_HOLD"]["harmful_rate"] is not None:
        checks["offline_harmful_rate_le_0.01"] = res["offline_harmful_rate_HOLD"]["harmful_rate"] <= 0.01
    res["checks_D39"] = checks; res["promote"] = all(checks.values()) and len(checks) >= (4 if drafter else 2)
    (ROOT / "runs" / run_id / "d39.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("offline_harmful_rate_HOLD",)}, default=float))
    return res


def t_has_hold(t: dict) -> bool:
    return isinstance(t.get("hold"), dict) and "emissions" in t["hold"]


def _patch_ids(run_id: str) -> list[int]:
    cfg = json.loads((ROOT / "runs" / run_id / "config.json").read_text())
    p = cfg.get("patch") or {}
    f = p.get("file")
    if not f or not (ROOT / f).exists():
        return []
    d = json.loads((ROOT / f).read_text())
    return list(d.get("seq_of", {}).keys())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--baseline", default="lfm2_a0_dev_edit_ctx32k")
    ap.add_argument("--gate", default="runs/p5b/plaus/gate/plausibility_gate.json")
    ap.add_argument("--dspark", action="store_true")
    ap.add_argument("--no-drafter", action="store_true")
    args = ap.parse_args()
    summarize(args.run_id, args.baseline, ROOT / args.gate if args.gate else None, bool(args.dspark))


if __name__ == "__main__":
    main()
