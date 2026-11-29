"""E9 — summary table and mandatory plots (SPEC §12) from run artefacts.

  python src/eval/summarize.py --out report_assets

Arms are discovered from runs/<run_id>/config.json (field "arm", falling back to run_id) and joined with
runs/<run_id>/metrics.json (generation), metrics_eval.json (pass@1, paired vs m0_test or m0_dev_val),
probes.json (diagnostics), side_effects.json. Missing pieces are shown as "-".
Plots: potential vs realised saving by arm; delta pass@1 with 95% CI by arm; emit_recall vs emit_fp
(arm ridge with a distinct marker); KL_in by arm; per editor session the DEV-EDIT check metric against the
check number with the stat and ridge levels (from sessions/<id>/checks/*/probes.json or mini metrics).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FITTING = {"ridge": "yes, closed form"}


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def collect() -> list[dict]:
    rows = []
    for rd in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if not rd.is_dir():
            continue
        cfg = load_json(rd / "config.json")
        if not cfg or "part" not in cfg:
            continue
        arm = cfg.get("arm") or rd.name
        row = {"run": rd.name, "arm": arm, "part": cfg["part"] + (" (DEV-VAL-fast)" if cfg.get("label") == "DEV-VAL-fast" else ""), "fitting": FITTING.get(arm, "no"), "patch_sha256": cfg.get("patch_sha256")}
        g = load_json(rd / "metrics.json")
        if g:
            row.update({"out_tokens_total": g.get("out_tokens_total"), "out_tokens_mean": g.get("out_tokens_mean"), "in_tokens_total": g.get("in_tokens_total"), "truncated": g.get("truncated_share"), "syntax_ok": g.get("syntax_ok_share"), "n_new_ids_emitted": g.get("n_new_ids_emitted_total"), "wall_s": g.get("wall_s_total")})
        e = load_json(rd / "metrics_eval.json")
        if e:
            row.update({"pass@1": e.get("pass@1"), "pass@1_baseline": e.get("pass@1_baseline"), "delta_pass@1": e.get("delta_pass@1"), "ci_lo": e.get("ci95_lo"), "ci_hi": e.get("ci95_hi"), "fixed": e.get("fixed"), "broken": e.get("broken"), "mcnemar_p": e.get("mcnemar_p"), "saving_vs_M0": e.get("saving_vs_M0"), "saving_out": e.get("saving_out"), "verdict": e.get("verdict_delta")})
            es = e.get("eos_subset") or {}
            row.update({"eos_n": es.get("n_subset"), "eos_out_mean": es.get("out_tokens_mean_arm"), "eos_saving_out": es.get("saving_out"), "eos_saving_vs_M0": es.get("saving_vs_M0")})
        se = load_json(rd / "side_effects.json")
        if se:
            row.update({"control_nll_delta": se.get("control_nll_delta"), "n_changed": se.get("n_changed"), "use_rate": (se.get("use") or {}).get("use_rate")})
        pr = None
        for cand in (rd / "probes" / "probes.json", rd / "probes.json"):
            pr = load_json(cand)
            if pr:
                break
        if pr:
            row.update({"calib_out": pr.get("calib_out_mean"), "emit_recall": pr.get("emit_recall"), "emit_fp": pr.get("emit_fp"), "KL_in": pr.get("KL_in_first_mean"), "KL_in_next8": pr.get("KL_in_next8_mean"), "top1_in": pr.get("top1_in_first"), "drift": pr.get("drift_old_KL_mean")})
        rows.append(row)
    return rows


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(rows: list[dict]) -> str:
    cols = ["arm", "run", "part", "fitting", "pass@1", "delta_pass@1", "ci_lo", "ci_hi", "saving_vs_M0", "saving_out", "eos_n", "eos_out_mean", "eos_saving_out", "eos_saving_vs_M0", "out_tokens_mean", "truncated", "KL_in", "calib_out", "emit_recall", "emit_fp", "use_rate", "control_nll_delta", "n_changed"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def plots(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    dev = [r for r in rows if r["part"] == "dev_val" and r.get("pass@1") is not None]
    test = [r for r in rows if r["part"] == "test" and r.get("pass@1") is not None]
    # 1. potential vs realised saving (DEV-VAL)
    pot = load_json(RUNS / "e1_saving" / "metrics.json") or {}
    arms = [r["arm"] for r in dev if r.get("out_tokens_mean") is not None]
    if arms:
        m0 = next((r for r in dev if r["arm"] in ("m0", "M0") or r["run"].startswith("m0_")), None)
        fig, ax = plt.subplots(figsize=(9, 4))
        xs = range(len(arms))
        realised = [1 - r["out_tokens_total"] / m0["out_tokens_total"] if m0 and m0.get("out_tokens_total") else 0 for r in dev if r["arm"] in arms]
        ax.bar([x - 0.2 for x in xs], [0.0] * len(arms), width=0.4, label="potential (E1)")
        ax.bar([x + 0.2 for x in xs], realised, width=0.4, label="realised saving_vs_M0")
        ax.set_xticks(list(xs)); ax.set_xticklabels(arms, rotation=30); ax.set_ylabel("output-token saving"); ax.legend(); ax.set_title("Potential vs realised output saving (DEV-VAL)")
        fig.tight_layout(); fig.savefig(out / "saving_potential_vs_realised.png", dpi=130); plt.close(fig)
    # 2. delta pass@1 with CI
    sel = test or dev
    sel = [r for r in sel if r.get("delta_pass@1") is not None]
    if sel:
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, r in enumerate(sel):
            ax.errorbar(i, r["delta_pass@1"], yerr=[[r["delta_pass@1"] - r["ci_lo"]], [r["ci_hi"] - r["delta_pass@1"]]], fmt="o", color="red" if r["fitting"] != "no" else "tab:blue", capsize=4)
            ax.text(i, r["ci_hi"], r["arm"], ha="center", va="bottom", rotation=30, fontsize=8)
        ax.axhline(0, color="gray"); ax.axhline(-0.03, color="gray", ls="--", label="-3 pp criterion"); ax.set_ylabel("Δpass@1 vs M0 (95% bootstrap CI)"); ax.legend()
        fig.tight_layout(); fig.savefig(out / "delta_pass1_ci.png", dpi=130); plt.close(fig)
    # 3. emit_recall vs emit_fp (ridge distinct marker)
    pr = [r for r in rows if r.get("emit_recall") is not None and r.get("emit_fp") is not None and (r["part"] == "dev_val" or r["arm"] in ("stat", "ridge"))]
    if pr:
        fig, ax = plt.subplots(figsize=(6, 5))
        for r in pr:
            ax.scatter(r["emit_fp"], r["emit_recall"], marker="*" if r["arm"] == "ridge" else "o", s=120 if r["arm"] == "ridge" else 50)
            ax.annotate(r["arm"], (r["emit_fp"], r["emit_recall"]), fontsize=8)
        ax.set_xlabel("emit_fp"); ax.set_ylabel("emit_recall"); ax.set_title("Output role: recall vs false emissions (DEV-VAL)")
        fig.tight_layout(); fig.savefig(out / "emit_recall_vs_fp.png", dpi=130); plt.close(fig)
    # 4. KL_in by arm
    kl = [r for r in rows if r.get("KL_in") is not None and r["part"] == "dev_val"]
    if kl:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([r["arm"] for r in kl], [r["KL_in"] for r in kl]); ax.set_ylabel("KL_in (first position after token)"); ax.set_title("Input role: KL_in by arm (DEV-VAL)")
        fig.tight_layout(); fig.savefig(out / "kl_in_by_arm.png", dpi=130); plt.close(fig)
    # 5. editor sessions: DEV-EDIT check metric vs check number with stat/ridge levels
    sess = ROOT / "sessions"
    stat_lvl = next((r.get("emit_recall") for r in rows if r["arm"] == "stat" and r.get("emit_recall") is not None and r["part"] == "dev_edit"), None)
    ridge_lvl = next((r.get("emit_recall") for r in rows if r["arm"] == "ridge" and r.get("emit_recall") is not None and r["part"] == "dev_edit"), None)
    if sess.exists():
        fig, ax = plt.subplots(figsize=(9, 4))
        for sd in sorted(sess.iterdir()):
            pts = []
            for cd in sorted((sd / "checks").glob("*")) if (sd / "checks").exists() else []:
                p = load_json(cd / "probes.json")
                if p and p.get("emit_recall") is not None:
                    pts.append((int(cd.name.split("_")[-1]), p["emit_recall"]))
            if pts:
                xs, ys = zip(*pts); ax.plot(xs, ys, marker="o", label=sd.name)
        if stat_lvl is not None:
            ax.axhline(stat_lvl, color="green", ls="--", label=f"stat ({stat_lvl:.2f})")
        if ridge_lvl is not None:
            ax.axhline(ridge_lvl, color="red", ls=":", label=f"ridge ({ridge_lvl:.2f})")
        ax.set_xlabel("check number"); ax.set_ylabel("emit_recall (DEV-EDIT probe)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "editor_sessions_checks.png", dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report_assets")
    args = ap.parse_args()
    rows = collect()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    (out / "summary_table.md").write_text(table(rows) + "\n")
    (out / "summary_rows.json").write_text(json.dumps(rows, indent=1))
    plots(rows, out)
    print(table(rows))


if __name__ == "__main__":
    main()
