"""P8' Step 4 (D57, REPORT §19): which submitted editor edit is "the best" (to evaluate on DEV-EDIT at B*).

  python src/eval/step4_best.py [--sessions ed-loop-1 ed-loop-2 ...]      (default: every sessions/ed-loop-* with a submitted patch)

For every session with sessions/<id>/patch: the screen scores of its checks (sessions/<id>/checks/screen_*/screen_score.json)
and whether the submitted patch is byte-identical (manifest.json + body_deltas.safetensors) to a screened candidate. Best = among
submitted patches with a screen score, the lowest screen forwards per solve at pass >= reference pass - 2; if none reaches that
pass bar, the highest pass; ties -> the lower forwards per solve. A submitted patch without any screen score is reported, not
chosen (the orchestrator may still evaluate it by hand). Prints JSON; writes runs/p8/editor/best_edit.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fp(p: Path):
    return tuple(hashlib.sha256((p / n).read_bytes()).hexdigest() if (p / n).is_file() else None for n in ("manifest.json", "body_deltas.safetensors"))


def best(session_ids: list[str]) -> dict:
    rows = []
    for s in session_ids:
        d = ROOT / "sessions" / s
        if not (d / "patch/manifest.json").exists():
            rows.append({"session": s, "submitted": False}); continue
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        f = fp(d / "patch")
        screens = []
        for c in sorted((d / "checks").glob("screen_*")):
            sf = c / "screen_score.json"
            if sf.exists():
                sc = json.loads(sf.read_text())
                if sc.get("ok") and (c / "patch/manifest.json").exists():
                    screens.append({"check": c.name, "same_as_submitted": fp(c / "patch") == f, "pass": sc["pass"], "forwards_per_solve": sc.get("forwards_per_solve"), "loop_share_loopers": sc.get("loop_share_loopers"), "tau_mean": sc.get("tau_mean"), "truncated": sc.get("truncated")})
        ref_pass = json.loads((ROOT / "runs/p8/editor_screen_ref.json").read_text())["pass"]
        mine = [x for x in screens if x["same_as_submitted"]]
        rows.append({"session": s, "submitted": True, "state": st.get("state"), "usd": st.get("usd"), "turns": st.get("turns"), "checks": st.get("checks"), "n_values": json.loads((d / "patch/manifest.json").read_text()).get("n_changed"),
                     "screen_of_submitted": mine, "all_screens": screens, "bar": ref_pass - 2})
    cands = [r for r in rows if r.get("submitted") and r["screen_of_submitted"]]
    pick = None
    if cands:
        ok = [r for r in cands if any(x["pass"] >= r["bar"] and x["forwards_per_solve"] for x in r["screen_of_submitted"])]
        pool = ok or cands
        key = (lambda r: min(x["forwards_per_solve"] for x in r["screen_of_submitted"] if x["forwards_per_solve"] and x["pass"] >= r["bar"])) if ok else (lambda r: -max(x["pass"] for x in r["screen_of_submitted"]))
        pick = min(pool, key=key)["session"]
    return {"sessions": rows, "best": pick, "rule": "D57: lowest screen forwards per solve at pass >= reference - 2 among submitted+screened patches; else the highest pass"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", action="append", default=[])
    a = ap.parse_args()
    ids = a.sessions or sorted(p.name for p in (ROOT / "sessions").glob("ed-loop-*") if p.is_dir())
    out = best(ids)
    print(json.dumps(out, indent=1))
    (ROOT / "runs/p8/editor").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs/p8/editor/best_edit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
