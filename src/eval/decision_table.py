"""A26 (amendment v1.4): the Decision-point table — M0, stat-v2, stat-v2-safe, ed-glm-2, ed-astra, ed-fable on TS-std-8.
   python src/eval/decision_table.py [--sessions ed-glm-2 ed-astra-1 ed-fable-1] [--runs m0_dev_val statv2_dev_val statv2safe_dev_val ...]
Columns: pass@1 on DEV-VAL-fast (97 eos problems) with 95% CI, fixed/broken, use_rate, tokens per answer, KL_in, top1_in,
emit_recall, emit_fp (DEV-VAL probes), tokens disabled, body values changed, F used, flags, USD. Plus per-token breakdowns
for each editor patch and the mechanism claimed in its NOTES.md.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def boot_ci(passed, n, B=10000, seed=0):
    import random
    rng = random.Random(seed)
    ds = []
    for _ in range(B):
        ds.append(sum(rng.random() < passed / n for _ in range(n)) / n)
    ds.sort()
    return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def arm_row(label, run_id, session_id=None):
    rd = ROOT / "runs" / run_id
    row = {"arm": label, "run": run_id, "session": session_id}
    e = load(rd / "metrics_eval.json")
    cfg = load(rd / "config.json") or {}
    if e:
        n = e["n"]
        passed = round(e["pass@1"] * n)
        lo, hi = boot_ci(passed, n) if n else (None, None)
        row.update({"n": n, "pass@1": round(e["pass@1"], 4), "pass@1_CI": [round(lo, 4), round(hi, 4)], "pass@1_M0_same_subset": round(e.get("pass@1_baseline", 0), 4),
                    "delta": round(e.get("delta_pass@1", 0), 4), "delta_CI": [round(e.get("ci95_lo", 0), 4), round(e.get("ci95_hi", 0), 4)], "fixed/broken": f"{e.get('fixed')}/{e.get('broken')}",
                    "saving_out": round(e.get("saving_out") or 0, 4), "saving_vs_M0": round(e.get("saving_vs_M0") or 0, 4), "tokens_per_answer": round(e.get("out_tokens_mean_arm") or 0, 1),
                    "tokens_per_answer_M0": round(e.get("out_tokens_mean_M0") or 0, 1), "verdict": e.get("verdict_delta"), "subset": e.get("label")})
    m = load(rd / "metrics.json")
    if m:
        row["truncated"] = round(m.get("truncated_share") or 0, 3)
        row["syntax_err"] = None
    p = load(rd / "probes" / "probes.json")
    if p:
        row.update({"KL_in": round(p.get("KL_in_first_mean") or 0, 3), "top1_in": round(p.get("top1_in_first") or 0, 3), "emit_recall": round(p.get("emit_recall") or 0, 3) if p.get("emit_recall") is not None else None,
                    "emit_fp": round(p.get("emit_fp") or 0, 5), "calib_out": round(p.get("calib_out_mean") or 0, 3), "drift": p.get("drift_old_KL_mean"),
                    "per_token": {v["text"]: {k: (round(v[k], 3) if isinstance(v.get(k), float) else v.get(k)) for k in ("n_probes", "emit_recall", "KL_in_first_mean", "top1_in_first", "calib_out_mean")} for v in p.get("per_token", {}).values()}})
    s = load(rd / "side_effects.json")
    if s:
        row["control_nll_delta"] = round(s.get("control_nll_delta") or 0, 4)
        u = s.get("use") or {}
        row["use_rate"] = round(u["use_rate"], 3) if u.get("use_rate") is not None else None
        row["syntax_err"] = round((u.get("syntax_error_share") or 0), 3)
    # patch manifest (disabled / body)
    eng = cfg.get("engine", "")
    pdir = None
    if eng.startswith("patch:"):
        pdir = ROOT / eng.split(":", 1)[1]
    elif session_id:
        pdir = ROOT / "sessions" / session_id / "patch"
    man = load(pdir / "manifest.json") if pdir and (pdir / "manifest.json").exists() else None
    if man:
        row["tokens_disabled"] = len(man.get("disabled_ids", []))
        row["body_values_changed"] = sum(x.get("n", 0) for x in man.get("body_deltas", []))
    # two-class emission split + free-running false-emission rate (user request 2026-11-29)
    fe = (m or {}).get("free_running_false_emission") if m else None
    fe_all = load(ROOT / "runs" / "false_emissions.json") or {}
    if fe and not fe.get("attributed_harm_window30") and fe_all.get(run_id, {}).get("attributed_harm_window30"):
        fe = {**fe, "attributed_harm_window30": fe_all[run_id]["attributed_harm_window30"]}  # split from the analysis run
    if not fe:
        fe = fe_all.get(run_id)
    if fe and fe.get("overall"):
        o = fe["overall"]; h = fe.get("attributed_harm_window30") or {}
        row.update({"emissions": o.get("emissions"), "FER": round(o["false_emission_rate"], 3) if o.get("false_emission_rate") is not None else None,
                    "correct": o.get("correct"), "spurious": o.get("spurious"), "answers_with_spurious": o.get("answers_with_spurious"),
                    "harm_a_input_role": h.get("a_correct_input_role"), "harm_b_output_role": h.get("b_spurious_output_role"), "harm_share_b": round(h["share_b"], 2) if h.get("share_b") is not None else None,
                    "FER_positions": "exact" if (fe.get("positions") or "").startswith("exact") else "reconstructed"})
    if session_id:
        st = load(ROOT / "sessions" / session_id / "status.json") or {}
        row.update({"F_used": st.get("f_used"), "automated_sweeps": st.get("automated_sweeps"), "checks": st.get("checks"), "turns": st.get("turns"), "USD": round(st.get("usd") or 0, 4),
                    "flags": "; ".join(filter(None, ["auto_submitted" if st.get("auto_submitted") else None, "explicit_submit" if st.get("explicit_submit") else None, "side_effects" if st.get("state") == "completed" and (load(ROOT / "sessions" / session_id / "patch" / "manifest.json") or {}).get("side_effects") else None, st.get("state") if st.get("state") != "completed" else None, "automated_sweep" if st.get("automated_sweeps") else None])),
                    "forward_label": st.get("forward_search_label"), "model": (load(ROOT / "sessions" / session_id / "config.json") or {}).get("editor_model")})
        notes = ROOT / "sessions" / session_id / "NOTES.md"
        row["notes_head"] = notes.read_text()[:1500] if notes.exists() else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report_assets/decision_table.json")
    args = ap.parse_args()
    rows = [arm_row("M0 (TS-std-8 reference, DEV-VAL-fast subset)", "m0_dev_val"), arm_row("stat-v2", "statv2_dev_val"), arm_row("stat-v2-safe", "statv2safe_dev_val")]
    # M0 on the 97-problem eos subset (A10): recompute from the full DEV-VAL run
    m0 = rows[0]
    try:
        recs = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/m0_dev_val/outputs.jsonl").read_text().splitlines() if l.strip()}
        ev = {r["question_id"]: bool(r["graded_list"][0]) for r in json.loads((ROOT / "runs/m0_dev_val/custom_outputs_codegeneration_output_eval_all.json").read_text())}
        sub = [q for q, r in recs.items() if r.get("finish") == "eos"]
        passed = sum(ev.get(q, False) for q in sub)
        lo, hi = boot_ci(passed, len(sub))
        m0.update({"n": len(sub), "pass@1": round(passed / len(sub), 4), "pass@1_CI": [round(lo, 4), round(hi, 4)], "fixed/broken": "0/0 (reference)", "tokens_per_answer": round(sum(recs[q]["out_tokens"] for q in sub) / len(sub), 1), "tokens_per_answer_M0": round(sum(recs[q]["out_tokens"] for q in sub) / len(sub), 1), "delta": 0.0, "delta_CI": [0.0, 0.0], "verdict": "reference", "subset": "DEV-VAL-fast", "use_rate": None, "KL_in": 0.0, "top1_in": 1.0, "emit_recall": None, "emit_fp": 0.0})
    except Exception as e:
        m0["error"] = str(e)
    for sid, lab in (("ed-glm-2", "ed-glm-2"), ("ed-astra-2", "ed-astra"), ("ed-fable-2", "ed-fable")):  # aborted sessions (astra-1, fable-1) have no comparison run
        if (ROOT / "sessions" / sid / "status.json").exists():
            run_id = {"ed-glm-2": "ed-glm-2_dev_val", "ed-astra-2": "ed-astra-2_dev_val", "ed-fable-2": "ed-fable-2_dev_val"}[sid]
            rows.append(arm_row(lab, run_id if (ROOT / "runs" / run_id).exists() else f"zz_missing_{sid}", session_id=sid))
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    cols = ["arm", "n", "pass@1", "pass@1_CI", "fixed/broken", "use_rate", "tokens_per_answer", "KL_in", "top1_in", "emit_recall", "emit_fp", "tokens_disabled", "body_values_changed", "F_used", "flags", "USD", "emissions", "correct", "spurious", "FER", "answers_with_spurious", "harm_a_input_role", "harm_b_output_role", "harm_share_b"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    for r in rows:
        if r.get("per_token"):
            print(f"\n{r['arm']} per token (DEV-VAL probes): " + "; ".join(f"{k}: recall={v['emit_recall']} KL_in={v['KL_in_first_mean']} top1={v['top1_in_first']}" for k, v in r["per_token"].items()))
    # bounds (user request 2026-11-29): best no-LLM arm (stat-v2-safe) vs best editor patch, on pass@1 and use_rate
    def ok(r): return r.get("pass@1") is not None
    editors = [r for r in rows if r.get("session") and ok(r)]
    best_ed_p1 = max(editors, key=lambda r: r["pass@1"]) if editors else None
    best_ed_ur = max((r for r in editors if r.get("use_rate") is not None), key=lambda r: r["use_rate"]) if editors else None
    safe = next((r for r in rows if r["arm"] == "stat-v2-safe"), None)
    if safe and ok(safe):
        m0row = next((r for r in rows if r["arm"].startswith("M0")), {})
        print("\nBOUNDS on DEV-VAL-fast (97 problems; M0 on the same subset: pass@1 %s, CI %s, %s tokens/answer):" % (m0row.get("pass@1"), m0row.get("pass@1_CI"), m0row.get("tokens_per_answer")))
        print(f"  pass@1:  best no-LLM arm stat-v2-safe = {safe['pass@1']} (CI {safe['pass@1_CI']}); best editor patch = {best_ed_p1['arm'] if best_ed_p1 else '-'} {best_ed_p1['pass@1'] if best_ed_p1 else '-'} (CI {best_ed_p1['pass@1_CI'] if best_ed_p1 else '-'})")
        print(f"  use_rate: stat-v2-safe = {safe.get('use_rate')}; best editor patch = {best_ed_ur['arm'] if best_ed_ur else '-'} {best_ed_ur.get('use_rate') if best_ed_ur else '-'}  (A23 success needs emit_recall >= 0.14 and use_rate >= 0.30)")
        for r in rows:
            if ok(r) and r["arm"] != "M0 (TS-std-8 reference, DEV-VAL-fast subset)":
                succ = (r.get("emit_recall") or 0) >= 0.14 and (r.get("use_rate") or 0) >= 0.30
                print(f"  A23 {r['arm']}: emit_recall={r.get('emit_recall')} use_rate={r.get('use_rate')} -> {'success candidate' if succ else 'suppressed emission'}")


if __name__ == "__main__":
    main()
