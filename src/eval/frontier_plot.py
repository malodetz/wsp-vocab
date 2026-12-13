"""P8' Step 2 (D55): the pass@1-vs-forwards frontier plot from runs/p8/frontier_<part>.json.

  python src/eval/frontier_plot.py [--part dev_edit] [--out report_assets/p8_frontier.png]
x = target forwards per solve (sum of spec_verify_ct over all problems / passes), y = pass@1; one curve per arm (A0, E*),
points labelled by the thinking budget B; dashed guides at the A1b-8192 point (the reference of D52 b) and at the A0 pass rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def plot(res: dict, out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    label = {"None": "no budget", "8192": "B=8192", "12288": "B=12288", "16384": "B=16384"}
    series = {}
    for arm, style, color in (("A0", "o-", "#444444"), ("E*", "s-", "#c0392b")):
        pts = [(p["forwards_per_solve"], p["pass@1"], b) for b, p in res["points"][arm].items() if p["forwards_per_solve"]]
        pts.sort()
        series[arm] = pts
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, color=color, label=res.get("E_star_label", "E*") if arm == "E*" else "A0 (original model)")
        for x, y, b in pts:
            ax.annotate(f"{label.get(b, b)}\n{y:.3f}, {x:,.0f}", (x, y), textcoords="offset points", xytext=(8, -4 if arm == "E*" else 8), fontsize=8, color=color)
    a0n = res["points"]["A0"].get("None"); a1b = res["points"]["A0"].get("8192")
    if a0n:
        ax.axhline(a0n["pass@1"], color="#444444", lw=0.8, ls=":", label="A0 pass@1 (no budget)")
    if a1b:
        ax.axvline(a1b["forwards_per_solve"], color="#888888", lw=0.8, ls=":", label="A1b-8192 forwards / solve")
    ax.set_xlabel("target forwards per solved problem (DSpark verify steps; lower is better)")
    ax.set_ylabel("pass@1 (DEV-EDIT, 150 problems, greedy)")
    ax.set_title(f"P8′ frontier on DEV-EDIT (150 problems, greedy, DSpark): edit vs original model\nunder a thinking budget B — D52 success: {res['d52'].get('success')}", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(min(x for pts in series.values() for x, _, _ in pts) - 150, max(x for pts in series.values() for x, _, _ in pts) + 350)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=150)
    return {arm: [(x, y, b) for x, y, b in pts] for arm, pts in series.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev_edit")
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = Path(args.json) if args.json else ROOT / "runs/p8" / f"frontier_{args.part}.json"
    res = json.loads(src.read_text())
    out = Path(args.out) if args.out else ROOT / "report_assets" / f"p8_frontier_{args.part}.png"
    s = plot(res, out)
    print(json.dumps({"out": str(out), "series": s}))


if __name__ == "__main__":
    main()
