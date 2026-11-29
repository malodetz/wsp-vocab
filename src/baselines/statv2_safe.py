"""A17 (amendment v1.4): stat-v2-safe on TS-std-8.
   python src/baselines/statv2_safe.py --select-probes runs/statv2_select_probes --from patches/statv2_std8 --out patches/statv2safe_std8
Keeps tokens whose first-position top1_in on SELECT (per token) is >= 0.95; the others are disabled (masked on output, never
produced by the tokenizer patch). Rows/bias are unchanged from stat-v2. Freezes the list (manifest + runs/statv2safe_freeze.json)."""
import argparse, json, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-probes", default="runs/statv2_select_probes")
    ap.add_argument("--from", dest="src", default="patches/statv2_std8")
    ap.add_argument("--out", default="patches/statv2safe_std8")
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()
    p = json.loads((Path(args.select_probes) / "probes.json").read_text())
    assert p["part"] == "select", p["part"]
    keep, drop = [], []
    for nid, v in sorted(p["per_token"].items(), key=lambda kv: int(kv[0])):
        t1 = v.get("top1_in_first")
        rec = {"new_id": int(nid), "text": v["text"], "n_probes": v["n_probes"], "top1_in_first": t1, "KL_in_first_mean": v["KL_in_first_mean"], "calib_out_mean": v["calib_out_mean"], "emit_recall": v["emit_recall"]}
        (keep if (t1 is not None and t1 >= args.threshold) else drop).append(rec)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(args.src, out)
    from src.tok.patch import TokenPatch
    pt = TokenPatch.load(out / "tokens.json")
    pt.disabled = {r["new_id"] for r in drop}
    pt.save(out / "tokens.json")
    man = json.loads((out / "manifest.json").read_text())
    man["author"] = "orchestrator:stat-v2-safe (A17: stat-v2 rows, tokens with SELECT top1_in_first<0.95 disabled)"
    man["disabled_ids"] = sorted(pt.disabled)
    man["statv2safe"] = {"rule": f"keep per-token SELECT first-position top1_in >= {args.threshold}", "kept": keep, "disabled": drop, "select_probe_dir": args.select_probes, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    freeze = {"kept": keep, "disabled": drop, "delta_sha256": man["delta_sha256"], "tokens_sha256": pt.sha256(), "threshold": args.threshold}
    Path("runs/statv2safe_freeze.json").write_text(json.dumps(freeze, indent=1))
    print(json.dumps({"kept": [(r["text"], round(r["top1_in_first"], 3)) for r in keep], "disabled": [(r["text"], round(r["top1_in_first"], 3) if r["top1_in_first"] is not None else None) for r in drop], "delta_sha256": man["delta_sha256"]}))

if __name__ == "__main__":
    main()
