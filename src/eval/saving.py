"""E1 — saving potential without weight edits (SPEC §10 E1), by actual re-tokenisation.

  python src/eval/saving.py --sets runs/e1_select/TS-std-8 ... --out runs/e1_saving

* From M0 answers on SELECT: share of code tokens vs prose (inside/outside ``` fences), length distribution.
* For each token set: potential input saving (chat-templated prompts of DEV-VAL and SELECT) and
  potential output saving (M0 answers of DEV-VAL and SELECT re-tokenised with the patch).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems  # noqa: E402
from src.model.base import MODEL_DIR  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def answers(part: str) -> list[str]:
    p = ROOT / "runs" / f"m0_{part}" / "outputs.jsonl"
    return [json.loads(l)["text"] for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def code_prose_split(texts: list[str], enc) -> dict:
    code_toks, prose_toks, lens, code_lens = 0, 0, [], []
    for t in texts:
        parts = t.split("```")
        # even indices: prose; odd indices: code blocks (fence line excluded below)
        for i, seg in enumerate(parts):
            if not seg:
                continue
            n = len(enc(seg))
            if i % 2 == 1:
                first_line, _, rest = seg.partition("\n")
                n_code = len(enc(rest)) if rest else n
                code_toks += n_code
                code_lens.append(n_code)
            else:
                prose_toks += n
        lens.append(len(enc(t)))
    total = code_toks + prose_toks
    return {
        "n_answers": len(texts), "tokens_total": total, "code_tokens": code_toks, "prose_tokens": prose_toks,
        "code_share": code_toks / max(total, 1),
        "len_mean": statistics.mean(lens) if lens else None, "len_median": statistics.median(lens) if lens else None,
        "len_p90": sorted(lens)[int(0.9 * (len(lens) - 1))] if lens else None, "len_max": max(lens) if lens else None,
        "code_len_median": statistics.median(code_lens) if code_lens else None,
        "answers_with_code": sum(1 for t in texts if "```" in t),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", default="runs/e1_saving")
    args = ap.parse_args()
    from mlx_lm import load

    _, tok = load(str(MODEL_DIR))
    hf = tok._tokenizer
    enc = lambda s: list(hf.encode(s, add_special_tokens=False))
    prompts = {p: [list(tok.apply_chat_template(lcb_messages(q), add_generation_prompt=True, enable_thinking=False)) for q in load_problems(p)] for p in ("select", "dev_val")}
    ans = {p: answers(p) for p in ("select", "dev_val")}
    ans_ids = {p: [enc(t) for t in ts] for p, ts in ans.items()}
    out = {"m0_select_answers": code_prose_split(ans["select"], enc) if ans["select"] else None,
           "m0_dev_val_answers": code_prose_split(ans["dev_val"], enc) if ans["dev_val"] else None}
    print("M0 SELECT answers:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in (out["m0_select_answers"] or {}).items()}))
    sets = {}
    for sp in args.sets:
        patch = TokenPatch.load(Path(sp) / "tokens.json")
        r = {"m": patch.m, "tokens": ["".join(hf.decode([t], skip_special_tokens=False) for t in patch.seq_of[i]) for i in sorted(patch.seq_of)]}
        for p in ("select", "dev_val"):
            old_in = sum(len(x) for x in prompts[p]); new_in = sum(len(patch.replace(x)) for x in prompts[p])
            r[f"{p}_saving_in_potential"] = 1 - new_in / old_in
            if ans_ids[p]:
                old_out = sum(len(x) for x in ans_ids[p]); new_out = sum(len(patch.replace(x)) for x in ans_ids[p])
                r[f"{p}_saving_out_potential"] = 1 - new_out / old_out
                # greedy vs optimal on answers (lost saving)
                opt = sum(len(patch.optimal_replace(x)) for x in ans_ids[p])
                r[f"{p}_saving_out_optimal"] = 1 - opt / old_out
        sets[Path(sp).name] = r
        print(Path(sp).name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "tokens"}))
    out["sets"] = sets
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("->", Path(args.out) / "metrics.json")


if __name__ == "__main__":
    main()
