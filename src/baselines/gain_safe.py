"""A27 'gain-safe' (no LLM, no fitting). Stages: collect SELECT activations for the token set -> stat-v2 rows -> SELECT probes
(per-token cap) -> filter 1 (>= 20 probes and top1_in_first >= 0.95) -> potential saving of survivors on M0's SELECT answers.
   python src/baselines/gain_safe.py --set TS-gain-128 --stage rows   (collect + rows + SELECT probes + filter 1)
   python src/baselines/gain_safe.py --set TS-gain-128 --stage filter1
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "gain_safe"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="TS-gain-128"); ap.add_argument("--stage", default="all"); ap.add_argument("--per-token-cap", type=int, default=20)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    tokens = ROOT / "runs/e1_select" / a.set / "tokens.json"
    t0 = time.time()
    log = (OUT / f"{a.set}.log").open("a")
    def say(m): log.write(f"[{time.time()-t0:.0f}s] {m}\n"); log.flush()
    import subprocess
    if a.stage in ("all", "rows"):
        col = OUT / f"collect_{a.set}"
        if not (col / "occurrences.jsonl").exists():
            subprocess.run([str(ROOT / ".venv/bin/python"), "-u", str(ROOT / "src/baselines/collect_select.py"), "--tokens", str(tokens), "--out", str(col)], check=True)
        say("collect done")
        rows = OUT / f"rows_{a.set}"
        if not (rows / "manifest.json").exists():
            subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "src/baselines/stat.py"), "--collect", str(col), "--tokens", str(tokens), "--no-delta", "--out", str(rows)], check=True)
        say("rows done")
        pr = OUT / f"select_probes_{a.set}"
        if not (pr / "probes.json").exists():
            subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "src/probes/probes.py"), "--engine", f"patch:{rows}", "--part", "select", "--out", str(pr), "--per-token-cap", str(a.per_token_cap)], check=True)
        say("select probes done")
    # filter 1
    from tokenizers import Tokenizer
    from src.tok.patch import TokenPatch
    hf = Tokenizer.from_file(str(ROOT / "models/qwen35-4b-bf16/tokenizer.json"))
    pr = json.loads((OUT / f"select_probes_{a.set}/probes.json").read_text())
    keep, drop = [], []
    for nid, v in sorted(pr["per_token"].items(), key=lambda kv: int(kv[0])):
        n, t1 = v["n_probes"], v["top1_in_first"]
        rec = {"new_id": int(nid), "text": v["text"], "n_probes": n, "top1_in_first": t1, "KL_in_first_mean": v["KL_in_first_mean"], "calib_out_mean": v["calib_out_mean"], "emit_recall": v["emit_recall"]}
        (keep if (n >= 20 and t1 is not None and t1 >= 0.95) else drop).append(rec)
    # potential output saving of the survivors on M0's SELECT answers
    patch_all = TokenPatch.load(tokens)
    survivors = {r["new_id"] for r in keep}
    patch_k = TokenPatch({nid: list(patch_all.seq_of[nid]) for nid in survivors})
    answers = [json.loads(l)["text"] for l in (ROOT / "runs/m0_select/outputs.jsonl").read_text().splitlines() if l.strip()]
    old = sum(len(hf.encode(t, add_special_tokens=False).ids) for t in answers)
    new_k = sum(len(patch_k.replace(hf.encode(t, add_special_tokens=False).ids)) for t in answers)
    new_all = sum(len(patch_all.replace(hf.encode(t, add_special_tokens=False).ids)) for t in answers)
    res = {"set": a.set, "n_candidates": len(pr["per_token"]), "kept": keep, "disabled": drop, "n_kept": len(keep), "potential_saving_survivors_on_M0_SELECT": 1 - new_k / old, "potential_saving_all_on_M0_SELECT": 1 - new_all / old, "elapsed_s": round(time.time() - t0), "per_token_cap": a.per_token_cap, "select_probes": pr["n_probes"], "elapsed_probes_s": pr.get("elapsed_s")}
    (OUT / f"filter1_{a.set}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    say(f"filter1: kept {len(keep)} of {len(pr['per_token'])}; potential saving survivors {res['potential_saving_survivors_on_M0_SELECT']:.4f} (all {res['potential_saving_all_on_M0_SELECT']:.4f}); gate>=0.005: {res['potential_saving_survivors_on_M0_SELECT'] >= 0.005}")
    print(json.dumps({k: res[k] for k in ("n_kept", "n_candidates", "potential_saving_survivors_on_M0_SELECT", "elapsed_s", "elapsed_probes_s")}))

if __name__ == "__main__":
    main()
